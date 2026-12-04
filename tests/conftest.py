"""Offline Redis test double for application tests; live Redis has a separate opt-in test."""

import math
import sys
import threading
import time
from pathlib import Path

import pytest

root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from app.services import rate_limiter


class _InMemoryRedis:
    """Models the rate-limiter eval contract without replacing its production storage."""

    def __init__(self):
        self.records = {}
        self.members = {}
        self._lock = threading.Lock()

    def eval(self, _script, key_count, *arguments):
        if _script == rate_limiter.QUOTA_REFUND_LUA_SCRIPT:
            key, member = arguments
            with self._lock:
                timestamp = self.members.get(key, {}).pop(member, None)
                if timestamp is None:
                    return 0
                if timestamp not in self.records.get(key, []):
                    return 0
                self.records[key].remove(timestamp)
                return 1
        keys = arguments[:key_count]
        now_arg = arguments[key_count]
        now = time.time() if now_arg == "" else float(now_arg)
        policy = arguments[key_count + 2:]
        request_id = arguments[key_count + 1]

        with self._lock:
            staged = []
            for index, key in enumerate(keys):
                limit = int(policy[index * 2])
                window = int(policy[index * 2 + 1])
                valid = [timestamp for timestamp in self.records.get(key, []) if now - timestamp < window]
                self.records[key] = valid
                staged.append((key, valid))
                if len(valid) >= limit:
                    retry_after = max(1, math.ceil(window - (now - min(valid))))
                    return [0, index + 1, retry_after]

            for key, valid in staged:
                valid.append(now)
                self.records[key] = valid
            for index, key in enumerate(keys):
                self.members.setdefault(key, {})[f"{request_id}:{index + 1}"] = now
            return [1]

    def delete(self, *keys):
        with self._lock:
            for key in keys:
                self.records.pop(key, None)


@pytest.fixture(autouse=True)
def offline_rate_limit_redis(monkeypatch):
    """Isolates ordinary tests from external Redis while preserving their limiter behavior."""
    test_redis = _InMemoryRedis()
    monkeypatch.setattr(rate_limiter, "get_rate_limit_redis_client", lambda: test_redis)
    monkeypatch.setattr(rate_limiter, "RATE_LIMIT_REDIS_KEY_PREFIX", "pytest:offline")
