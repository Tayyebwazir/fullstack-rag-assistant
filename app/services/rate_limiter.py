"""Atomic, thread-safe per-user rate limiting and quota enforcement."""

import json
import logging
import math
import os
from pathlib import Path
import tempfile
import threading
import time

from fastapi import HTTPException

from app.config import (
    BASE_DIR,
    INGEST_RATE_LIMIT,
    INGEST_RATE_WINDOW_SECONDS,
    QUESTION_DAILY_QUOTA,
    QUESTION_DAILY_WINDOW_SECONDS,
    QUESTION_RATE_LIMIT,
    QUESTION_RATE_WINDOW_SECONDS,
    UPLOAD_RATE_LIMIT,
    UPLOAD_RATE_WINDOW_SECONDS,
)

logger = logging.getLogger(__name__)

RATE_LIMIT_STORE: Path = BASE_DIR / "app" / "data" / "rate_limits.json"
_store_lock = threading.RLock()


def _bucket_key(bucket: str, uid: str) -> str:
    # Keep "ingest" at top-level `uid` for backward compatibility with existing rate_limits.json & tests.
    return uid if bucket == "ingest" else f"{bucket}:{uid}"


def _read_records() -> dict:
    if not RATE_LIMIT_STORE.exists():
        return {}
    try:
        with open(RATE_LIMIT_STORE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_records_atomic(records: dict) -> None:
    RATE_LIMIT_STORE.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=str(RATE_LIMIT_STORE.parent),
        prefix="rate_limits_",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(records, f)
        os.replace(tmp_path, RATE_LIMIT_STORE)
    except Exception as exc:
        logger.warning("Could not persist rate limits atomically: %s", exc)
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass


def _enforce_buckets_atomic(
    uid: str,
    checks: list[tuple[str, int, int, str]],
    now: float | None = None,
) -> None:
    """Atomically validates and records usage across one or more rolling-window buckets.

    `checks` is a list of `(bucket_name, limit, window_seconds, error_label)`.
    If any bucket is exhausted, no timestamps are recorded and HTTP 429 with `Retry-After` is raised.
    """
    clean_uid = (uid or "").strip()
    if not clean_uid:
        raise HTTPException(status_code=401, detail="Authentication required: missing user UID.")

    ts_now = time.time() if now is None else float(now)

    with _store_lock:
        records = _read_records()
        updated_buckets: dict[str, list[float]] = {}

        for bucket, limit, window_seconds, label in checks:
            key = _bucket_key(bucket, clean_uid)
            raw = records.get(key, [])
            valid = [float(t) for t in raw if isinstance(t, (int, float)) and (ts_now - float(t)) < window_seconds]

            if len(valid) >= limit:
                oldest = min(valid)
                retry_after = max(1, math.ceil(window_seconds - (ts_now - oldest)))
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded: Maximum {limit} {label} per {window_seconds}s. Please try again in {retry_after}s.",
                    headers={"Retry-After": str(retry_after)},
                )
            updated_buckets[key] = valid

        for key, valid in updated_buckets.items():
            valid.append(ts_now)
            records[key] = valid

        _write_records_atomic(records)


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


def check_question_rate_limit(uid: str, now: float | None = None) -> None:
    """Enforces shared per-user question rate limit and daily quota across /ask and /ask-stream."""
    _enforce_buckets_atomic(
        uid=uid,
        checks=[
            ("question_rate", QUESTION_RATE_LIMIT, QUESTION_RATE_WINDOW_SECONDS, "questions"),
            ("question_daily", QUESTION_DAILY_QUOTA, QUESTION_DAILY_WINDOW_SECONDS, "daily questions"),
        ],
        now=now,
    )


def clear_user_rate_limits(uid: str) -> None:
    """Removes all rate-limit/quota records for a specific user (primarily for tests)."""
    clean_uid = (uid or "").strip()
    if not clean_uid:
        return
    with _store_lock:
        records = _read_records()
        for bucket in ("ingest", "upload", "question_rate", "question_daily"):
            records.pop(_bucket_key(bucket, clean_uid), None)
        _write_records_atomic(records)
