"""Opt-in integration checks against a shared, real Redis instance.

Run with RATE_LIMIT_REDIS_TEST_URL set to a dedicated Redis database. The test
uses a unique key namespace and only deletes keys it created in that namespace.
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ThreadPoolExecutor
import os
import time
import uuid

import pytest
import redis


def _rate_limit_worker(barrier, result_queue, uid: str, calls: int) -> None:
    from fastapi import HTTPException

    from app.services.rate_limiter import _enforce_buckets_atomic

    checks = [
        ("question_daily", 1000, 86400, "daily questions"),
        ("question_rate", 23, 60, "questions"),
    ]
    barrier.wait(timeout=30)
    statuses = []
    for _ in range(calls):
        try:
            _enforce_buckets_atomic(uid, checks)
            statuses.append(200)
        except HTTPException as exc:
            statuses.append(exc.status_code)
    result_queue.put((os.getpid(), statuses))


@pytest.mark.redis_integration
def test_real_redis_atomic_limits_across_independent_processes(monkeypatch):
    redis_url = os.getenv("RATE_LIMIT_REDIS_TEST_URL", "").strip()
    if not redis_url:
        pytest.skip("Set RATE_LIMIT_REDIS_TEST_URL to run the real multiprocess Redis integration test")

    namespace = f"rate-limit-integration:{uuid.uuid4().hex}"
    uid = f"multiprocess-{uuid.uuid4().hex}"
    monkeypatch.setenv("RATE_LIMIT_REDIS_URL", redis_url)
    monkeypatch.setenv("RATE_LIMIT_REDIS_KEY_PREFIX", namespace)

    client = redis.Redis.from_url(
        redis_url,
        socket_connect_timeout=1.0,
        socket_timeout=1.0,
        retry_on_timeout=False,
        decode_responses=False,
    )
    workers = []
    try:
        try:
            client.ping()
        except redis.RedisError as exc:
            pytest.fail(f"RATE_LIMIT_REDIS_TEST_URL is configured but Redis is unavailable: {exc}")

        process_count = 6
        calls_per_process = 12
        context = multiprocessing.get_context("spawn")
        barrier = context.Barrier(process_count)
        result_queue = context.Queue()
        workers = [
            context.Process(
                target=_rate_limit_worker,
                args=(barrier, result_queue, uid, calls_per_process),
            )
            for _ in range(process_count)
        ]
        for worker in workers:
            worker.start()

        deadline = time.monotonic() + 60
        results = [
            result_queue.get(timeout=max(0.1, deadline - time.monotonic()))
            for _ in workers
        ]
        for worker in workers:
            worker.join(timeout=30)
            assert worker.exitcode == 0

        process_ids = {pid for pid, _ in results}
        statuses = [status for _, worker_statuses in results for status in worker_statuses]
        assert len(process_ids) == process_count
        assert len(statuses) == process_count * calls_per_process
        assert statuses.count(200) == 23
        assert statuses.count(429) == len(statuses) - 23
        assert all(status in (200, 429) for status in statuses)

        # The daily bucket is checked first and has ample capacity. Rejected
        # rate-limit attempts must not charge it.
        from app.services.rate_limiter import _bucket_key

        monkeypatch.setattr(
            "app.services.rate_limiter.RATE_LIMIT_REDIS_KEY_PREFIX", namespace,
        )
        daily_key = _bucket_key("question_daily", uid)
        rate_key = _bucket_key("question_rate", uid)
        assert client.zcard(daily_key) == 23
        assert client.zcard(rate_key) == 23
        assert 0 < client.ttl(daily_key) <= 86400
        assert 0 < client.ttl(rate_key) <= 60

        # Prove Redis removes an idle user's record after its window, rather
        # than only checking that an expiry was attached to the key.
        from app.services import rate_limiter

        monkeypatch.setattr(rate_limiter, "get_rate_limit_redis_client", lambda: client)
        idle_uid = f"idle-{uuid.uuid4().hex}"
        rate_limiter._enforce_buckets_atomic(
            idle_uid,
            [("idle_probe", 2, 1, "probes")],
        )
        idle_key = rate_limiter._bucket_key("idle_probe", idle_uid)
        assert client.exists(idle_key)
        assert 0 < client.ttl(idle_key) <= 1
        time.sleep(1.2)
        assert client.exists(idle_key) == 0

        quota_uid = f"refund-{uuid.uuid4().hex}"
        monkeypatch.setattr(rate_limiter, "QUESTION_RATE_LIMIT", 3)
        monkeypatch.setattr(rate_limiter, "QUESTION_DAILY_QUOTA", 1)
        charge_id = rate_limiter.check_question_rate_limit(quota_uid)
        quota_key = rate_limiter._bucket_key("question_daily", quota_uid)
        short_key = rate_limiter._bucket_key("question_rate", quota_uid)
        assert client.zcard(quota_key) == client.zcard(short_key) == 1
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as quota_error:
            rate_limiter.check_question_rate_limit(quota_uid)
        assert quota_error.value.status_code == 429
        assert 0 < int(quota_error.value.headers["Retry-After"]) <= 86400
        with ThreadPoolExecutor(max_workers=8) as pool:
            refunds = list(pool.map(lambda _: rate_limiter.refund_question_quota(quota_uid, charge_id), range(16)))
        assert refunds.count(True) == 1
        assert refunds.count(False) == 15
        assert rate_limiter.refund_question_quota(quota_uid, charge_id) is False
        assert client.zcard(quota_key) == 0
        assert client.zcard(short_key) == 1
        rate_limiter.check_question_rate_limit(quota_uid)
        assert client.zcard(quota_key) == 1
        assert client.zcard(short_key) == 2

        monkeypatch.setattr(rate_limiter, "QUESTION_DAILY_WINDOW_SECONDS", 1)
        expiry_uid = f"quota-expiry-{uuid.uuid4().hex}"
        rate_limiter.check_question_rate_limit(expiry_uid)
        expiry_key = rate_limiter._bucket_key("question_daily", expiry_uid)
        assert client.exists(expiry_key)
        time.sleep(1.2)
        assert client.exists(expiry_key) == 0
        rate_limiter.check_question_rate_limit(expiry_uid)
    finally:
        for worker in workers:
            if worker.pid is not None:
                if worker.is_alive():
                    worker.terminate()
                worker.join(timeout=5)
        keys = list(client.scan_iter(match=f"*:{namespace}:*"))
        if keys:
            client.delete(*keys)
        client.close()
