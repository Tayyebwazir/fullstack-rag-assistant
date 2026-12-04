"""Redis-backed atomic per-user rate limiting and quota enforcement."""

from functools import lru_cache
import hashlib
import logging
import uuid

from fastapi import HTTPException
from redis import Redis

from app.config import (
    INGEST_RATE_LIMIT,
    INGEST_RATE_WINDOW_SECONDS,
    QUESTION_DAILY_QUOTA,
    QUESTION_DAILY_WINDOW_SECONDS,
    QUESTION_RATE_LIMIT,
    QUESTION_RATE_WINDOW_SECONDS,
    RATE_LIMIT_REDIS_CONNECT_TIMEOUT,
    RATE_LIMIT_REDIS_KEY_PREFIX,
    RATE_LIMIT_REDIS_SOCKET_TIMEOUT,
    RATE_LIMIT_REDIS_URL,
    UPLOAD_RATE_LIMIT,
    UPLOAD_RATE_WINDOW_SECONDS,
)

logger = logging.getLogger(__name__)


RATE_LIMIT_LUA_SCRIPT = """
local now_arg = ARGV[1]
local now
if now_arg == '' then
    local redis_time = redis.call('TIME')
    now = tonumber(redis_time[1]) + tonumber(redis_time[2]) / 1000000
else
    now = tonumber(now_arg)
end
local request_id = ARGV[2]

-- Prune expired timestamps and validate every bucket before charging any bucket.
for index, key in ipairs(KEYS) do
    local argument_index = 3 + ((index - 1) * 2)
    local limit = tonumber(ARGV[argument_index])
    local window = tonumber(ARGV[argument_index + 1])
    redis.call('ZREMRANGEBYSCORE', key, '-inf', now - window)
    local count = redis.call('ZCARD', key)
    if count >= limit then
        local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
        local retry_after = math.ceil(window - (now - tonumber(oldest[2])))
        if retry_after < 1 then retry_after = 1 end
        return {0, index, retry_after}
    end
end

-- All buckets passed. Charge all of them in the same Redis transaction.
for index, key in ipairs(KEYS) do
    local argument_index = 3 + ((index - 1) * 2)
    local window = tonumber(ARGV[argument_index + 1])
    redis.call('ZADD', key, now, request_id .. ':' .. index)
    redis.call('EXPIRE', key, window)
end
return {1}
"""

QUOTA_REFUND_LUA_SCRIPT = """
-- The unique request member can be removed only once. Keep the rate bucket.
return redis.call('ZREM', KEYS[1], ARGV[1])
"""


def _bucket_key(bucket: str, uid: str) -> str:
    """Builds a UID-scoped key without exposing the UID and keeps Lua keys in one cluster slot."""
    uid_hash = hashlib.sha256(uid.encode("utf-8")).hexdigest()
    return f"{{{uid_hash}}}:{RATE_LIMIT_REDIS_KEY_PREFIX}:{bucket}"


@lru_cache(maxsize=1)
def get_rate_limit_redis_client() -> Redis:
    """Creates the process-local Redis connection pool; counters remain shared in Redis."""
    options = {
        "socket_connect_timeout": RATE_LIMIT_REDIS_CONNECT_TIMEOUT,
        "socket_timeout": RATE_LIMIT_REDIS_SOCKET_TIMEOUT,
        "retry_on_timeout": False,
        "health_check_interval": 30,
    }
    if RATE_LIMIT_REDIS_URL.lower().startswith("rediss://"):
        # redis-py verifies TLS certificates and hostnames by default; set this explicitly.
        options["ssl_cert_reqs"] = "required"
        options["ssl_check_hostname"] = True
    return Redis.from_url(RATE_LIMIT_REDIS_URL, **options)


def _redis_unavailable(exc: Exception) -> HTTPException:
    logger.error("Rate-limit Redis operation failed (%s).", type(exc).__name__)
    return HTTPException(
        status_code=503,
        detail="Rate limiting is temporarily unavailable. Please try again shortly.",
    )


def _enforce_buckets_atomic(
    uid: str,
    checks: list[tuple[str, int, int, str]],
    now: float | None = None,
) -> str:
    """Atomically validates and records usage across rolling-window Redis buckets.

    `checks` contains `(bucket_name, limit, window_seconds, error_label)` entries.
    If any bucket is exhausted, none is charged and HTTP 429 includes Retry-After.
    Redis server time is used for production calls so worker clock skew cannot alter
    the shared rolling windows. `now` exists only for deterministic unit tests.
    """
    clean_uid = (uid or "").strip()
    if not clean_uid:
        raise HTTPException(status_code=401, detail="Authentication required: missing user UID.")

    keys = [_bucket_key(bucket, clean_uid) for bucket, _, _, _ in checks]
    arguments: list[str | int] = ["" if now is None else str(float(now)), uuid.uuid4().hex]
    for _, limit, window_seconds, _ in checks:
        arguments.extend((int(limit), int(window_seconds)))

    try:
        response = get_rate_limit_redis_client().eval(
            RATE_LIMIT_LUA_SCRIPT,
            len(keys),
            *keys,
            *arguments,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise _redis_unavailable(exc) from exc

    if int(response[0]) == 1:
        return arguments[1]

    failed_index = int(response[1]) - 1
    _, limit, window_seconds, label = checks[failed_index]
    retry_after = max(1, int(response[2]))
    raise HTTPException(
        status_code=429,
        detail=(
            f"Rate limit exceeded: Maximum {limit} {label} per {window_seconds}s. "
            f"Please try again in {retry_after}s."
        ),
        headers={"Retry-After": str(retry_after)},
    )


def check_ingest_rate_limit(uid: str, now: float | None = None) -> None:
    """Enforces per-user ingestion rate limit, raising HTTP 429 with Retry-After when exceeded."""
    _enforce_buckets_atomic(
        uid=uid,
        checks=[("ingest", INGEST_RATE_LIMIT, INGEST_RATE_WINDOW_SECONDS, "document ingestions")],
        now=now,
    )


def check_upload_rate_limit(uid: str, now: float | None = None) -> None:
    """Enforces per-user upload rate limit, raising HTTP 429 with Retry-After when exceeded."""
    _enforce_buckets_atomic(
        uid=uid,
        checks=[("upload", UPLOAD_RATE_LIMIT, UPLOAD_RATE_WINDOW_SECONDS, "document uploads")],
        now=now,
    )


def check_question_rate_limit(uid: str, now: float | None = None) -> str:
    """Charges both question buckets and returns the unique quota charge ID."""
    return _enforce_buckets_atomic(
        uid=uid,
        checks=[
            ("question_rate", QUESTION_RATE_LIMIT, QUESTION_RATE_WINDOW_SECONDS, "questions"),
            ("question_daily", QUESTION_DAILY_QUOTA, QUESTION_DAILY_WINDOW_SECONDS, "daily questions"),
        ],
        now=now,
    )


def refund_question_quota(uid: str, charge_id: str) -> bool:
    """Atomically refunds one accepted request's rolling quota, at most once."""
    clean_uid = (uid or "").strip()
    if not clean_uid or not charge_id:
        return False
    try:
        removed = get_rate_limit_redis_client().eval(
            QUOTA_REFUND_LUA_SCRIPT,
            1,
            _bucket_key("question_daily", clean_uid),
            f"{charge_id}:2",
        )
    except Exception as exc:
        raise _redis_unavailable(exc) from exc
    return bool(removed)


def clear_user_rate_limits(uid: str) -> None:
    """Removes all rate-limit records for a UID (primarily for tests)."""
    clean_uid = (uid or "").strip()
    if not clean_uid:
        return
    keys = [
        _bucket_key(bucket, clean_uid)
        for bucket in ("ingest", "upload", "question_rate", "question_daily")
    ]
    try:
        get_rate_limit_redis_client().delete(*keys)
    except Exception as exc:
        raise _redis_unavailable(exc) from exc
