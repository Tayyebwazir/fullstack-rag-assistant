"""
tests/test_rate_limiting_quota.py

Pytest suite for Feature 5: Rate Limiting and Per-User Quota.
Covers:
  - HTTP 429 + Retry-After header on /ask, /ask-stream, /documents/upload, /documents/ingest
  - Limits enforced BEFORE expensive processing or external API calls
  - Shared question rate limit & daily quota across /ask and /ask-stream (no bypass)
  - Automatic rolling-window reset
  - Strict per-user isolation by Firebase UID
  - Atomic concurrent request handling under ThreadPoolExecutor
  - Redis unavailable fails closed
"""

from concurrent.futures import ThreadPoolExecutor
import io
import math
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
import pytest

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.main import app
from app.services import rate_limiter
from app.services.auth import get_current_user

_real_get_rate_limit_redis_client = rate_limiter.get_rate_limit_redis_client


@pytest.fixture(autouse=True)
def isolated_rate_redis(tmp_path, monkeypatch):
    """Uses a thread-safe in-memory Redis test double; no JSON or live Redis needed."""
    test_redis = InMemoryRedis()
    monkeypatch.setattr(rate_limiter, "get_rate_limit_redis_client", lambda: test_redis)
    monkeypatch.setattr(rate_limiter, "RATE_LIMIT_REDIS_KEY_PREFIX", f"pytest:{tmp_path.name}")
    yield
    app.dependency_overrides.clear()


class InMemoryRedis:
    """Small eval test double for unit tests; the Lua script is covered by live integration."""

    def __init__(self):
        self.records = {}
        self.members = {}
        self.lock = threading.Lock()
        self.eval_calls = []

    def eval(self, script, key_count, *arguments):
        self.eval_calls.append((script, key_count, arguments))
        if script == rate_limiter.QUOTA_REFUND_LUA_SCRIPT:
            key, member = arguments
            with self.lock:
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
        request_id = arguments[key_count + 1]
        policy = arguments[key_count + 2:]

        with self.lock:
            valid_records = []
            for index, key in enumerate(keys):
                limit = int(policy[index * 2])
                window = int(policy[index * 2 + 1])
                valid = [
                    timestamp for timestamp in self.records.get(key, [])
                    if now - timestamp < window
                ]
                self.records[key] = valid
                valid_records.append((key, valid, window))
                if len(valid) >= limit:
                    retry_after = max(1, math.ceil(window - (now - min(valid))))
                    return [0, index + 1, retry_after]

            for index, (key, valid, _) in enumerate(valid_records):
                valid.append(now)
                self.records[key] = valid
                self.members.setdefault(key, {})[f"{request_id}:{index + 1}"] = now
            return [1]

    def delete(self, *keys):
        with self.lock:
            for key in keys:
                self.records.pop(key, None)


def _mock_auth_for(uid: str, tenant: str = "tenant-rl"):
    user = {"uid": uid, "email": f"{uid}@example.com"}
    record = {
        "uid": uid,
        "email": f"{uid}@example.com",
        "tenant_id": tenant,
        "permissions": ["READ", "WRITE", "INGEST"],
        "is_active": True,
    }
    return user, record, tenant


class TestRateLimiterCore:
    @pytest.mark.parametrize(
        "rate_limit,daily_limit,expected_retry",
        [(1, 100, 59), (100, 1, 86399)],
    )
    def test_retry_after_uses_exhausted_rolling_bucket(self, monkeypatch, rate_limit, daily_limit, expected_retry):
        monkeypatch.setattr(rate_limiter, "QUESTION_RATE_LIMIT", rate_limit)
        monkeypatch.setattr(rate_limiter, "QUESTION_DAILY_QUOTA", daily_limit)
        rate_limiter.check_question_rate_limit("uid_retry", now=1000.0)
        with pytest.raises(HTTPException) as exc_info:
            rate_limiter.check_question_rate_limit("uid_retry", now=1001.0)
        assert exc_info.value.status_code == 429
        assert exc_info.value.headers["Retry-After"] == str(expected_retry)

    def test_redis_client_uses_tls_verification_and_bounded_timeouts(self, monkeypatch):
        monkeypatch.setattr(rate_limiter, "RATE_LIMIT_REDIS_URL", "rediss://redis.example:6379/0")
        monkeypatch.setattr(rate_limiter, "RATE_LIMIT_REDIS_CONNECT_TIMEOUT", 0.75)
        monkeypatch.setattr(rate_limiter, "RATE_LIMIT_REDIS_SOCKET_TIMEOUT", 1.25)
        _real_get_rate_limit_redis_client.cache_clear()
        expected_client = object()
        try:
            with patch("app.services.rate_limiter.Redis.from_url", return_value=expected_client) as from_url:
                assert _real_get_rate_limit_redis_client() is expected_client
                assert _real_get_rate_limit_redis_client() is expected_client
            from_url.assert_called_once_with(
                "rediss://redis.example:6379/0",
                socket_connect_timeout=0.75,
                socket_timeout=1.25,
                retry_on_timeout=False,
                health_check_interval=30,
                ssl_cert_reqs="required",
                ssl_check_hostname=True,
            )
        finally:
            _real_get_rate_limit_redis_client.cache_clear()

    def test_automatic_reset_after_window_expires(self, monkeypatch):
        monkeypatch.setattr(rate_limiter, "QUESTION_RATE_LIMIT", 2)
        monkeypatch.setattr(rate_limiter, "QUESTION_RATE_WINDOW_SECONDS", 60)
        monkeypatch.setattr(rate_limiter, "QUESTION_DAILY_QUOTA", 100)

        t0 = 1000.0
        rate_limiter.check_question_rate_limit("u_reset", now=t0)
        rate_limiter.check_question_rate_limit("u_reset", now=t0 + 1)

        with pytest.raises(HTTPException) as exc_info:
            rate_limiter.check_question_rate_limit("u_reset", now=t0 + 10)
        assert exc_info.value.status_code == 429
        assert int(exc_info.value.headers["Retry-After"]) == 50

        # After 60s window expires, quota resets automatically
        rate_limiter.check_question_rate_limit("u_reset", now=t0 + 61)

    def test_daily_quota_exhaustion(self, monkeypatch):
        monkeypatch.setattr(rate_limiter, "QUESTION_RATE_LIMIT", 50)
        monkeypatch.setattr(rate_limiter, "QUESTION_RATE_WINDOW_SECONDS", 60)
        monkeypatch.setattr(rate_limiter, "QUESTION_DAILY_QUOTA", 3)
        monkeypatch.setattr(rate_limiter, "QUESTION_DAILY_WINDOW_SECONDS", 86400)

        t0 = 2000.0
        for i in range(3):
            rate_limiter.check_question_rate_limit("u_daily", now=t0 + i)

        with pytest.raises(HTTPException) as exc_info:
            rate_limiter.check_question_rate_limit("u_daily", now=t0 + 120)
        assert exc_info.value.status_code == 429
        assert "daily questions" in exc_info.value.detail
        assert int(exc_info.value.headers["Retry-After"]) > 0

    def test_rejected_daily_quota_request_does_not_charge_rate_bucket(self, monkeypatch):
        monkeypatch.setattr(rate_limiter, "QUESTION_RATE_LIMIT", 5)
        monkeypatch.setattr(rate_limiter, "QUESTION_RATE_WINDOW_SECONDS", 60)
        monkeypatch.setattr(rate_limiter, "QUESTION_DAILY_QUOTA", 1)
        monkeypatch.setattr(rate_limiter, "QUESTION_DAILY_WINDOW_SECONDS", 86400)

        rate_limiter.check_question_rate_limit("u_all_or_nothing", now=2500.0)
        with pytest.raises(HTTPException) as exc_info:
            rate_limiter.check_question_rate_limit("u_all_or_nothing", now=2501.0)

        assert exc_info.value.status_code == 429
        test_redis = rate_limiter.get_rate_limit_redis_client()
        rate_key = rate_limiter._bucket_key("question_rate", "u_all_or_nothing")
        daily_key = rate_limiter._bucket_key("question_daily", "u_all_or_nothing")
        assert test_redis.records[rate_key] == [2500.0]
        assert test_redis.records[daily_key] == [2500.0]

    def test_user_isolation_by_uid(self, monkeypatch):
        monkeypatch.setattr(rate_limiter, "QUESTION_RATE_LIMIT", 2)
        monkeypatch.setattr(rate_limiter, "QUESTION_DAILY_QUOTA", 100)

        rate_limiter.check_question_rate_limit("user_A", now=3000.0)
        rate_limiter.check_question_rate_limit("user_A", now=3000.0)

        with pytest.raises(HTTPException) as exc_info:
            rate_limiter.check_question_rate_limit("user_A", now=3000.0)
        assert exc_info.value.status_code == 429

        # User B is completely unaffected
        rate_limiter.check_question_rate_limit("user_B", now=3000.0)
        rate_limiter.check_question_rate_limit("user_B", now=3000.0)

    def test_concurrent_requests_atomic_enforcement(self, monkeypatch):
        monkeypatch.setattr(rate_limiter, "QUESTION_RATE_LIMIT", 5)
        monkeypatch.setattr(rate_limiter, "QUESTION_RATE_WINDOW_SECONDS", 60)
        monkeypatch.setattr(rate_limiter, "QUESTION_DAILY_QUOTA", 100)

        def _hit(_):
            try:
                rate_limiter.check_question_rate_limit("concurrent_user", now=4000.0)
                return 200
            except HTTPException as exc:
                return exc.status_code

        with ThreadPoolExecutor(max_workers=10) as pool:
            statuses = list(pool.map(_hit, range(20)))

        assert statuses.count(200) == 5
        assert statuses.count(429) == 15

    def test_buckets_are_checked_in_one_redis_lua_call(self):
        test_redis = rate_limiter.get_rate_limit_redis_client()

        rate_limiter.check_question_rate_limit("atomic_user", now=4000.0)

        assert len(test_redis.eval_calls) == 1
        script, key_count, arguments = test_redis.eval_calls[0]
        assert script == rate_limiter.RATE_LIMIT_LUA_SCRIPT
        assert key_count == 2
        assert len(arguments[:key_count]) == 2
        assert arguments[0] != arguments[1]

    def test_redis_operations_receive_only_the_relevant_users_bucket_keys(self):
        test_redis = rate_limiter.get_rate_limit_redis_client()
        rate_limiter.check_question_rate_limit("uid_scope_a", now=4100.0)
        rate_limiter.check_question_rate_limit("uid_scope_b", now=4100.0)

        first_script, first_count, first_args = test_redis.eval_calls[0]
        second_script, second_count, second_args = test_redis.eval_calls[1]
        first_keys = first_args[:first_count]
        second_keys = second_args[:second_count]
        assert first_script == second_script == rate_limiter.RATE_LIMIT_LUA_SCRIPT
        assert first_keys == (
            rate_limiter._bucket_key("question_rate", "uid_scope_a"),
            rate_limiter._bucket_key("question_daily", "uid_scope_a"),
        )
        assert second_keys == (
            rate_limiter._bucket_key("question_rate", "uid_scope_b"),
            rate_limiter._bucket_key("question_daily", "uid_scope_b"),
        )
        assert set(first_keys).isdisjoint(second_keys)
        assert all("uid_scope_" not in key for key in first_keys + second_keys)

    def test_redis_connection_failure_returns_http_503(self, monkeypatch):
        from redis.exceptions import ConnectionError as RedisConnectionError

        def unavailable():
            raise RedisConnectionError("test Redis unavailable")

        monkeypatch.setattr(rate_limiter, "get_rate_limit_redis_client", unavailable)
        with pytest.raises(HTTPException) as exc_info:
            rate_limiter.check_ingest_rate_limit("uid_redis_down")
        assert exc_info.value.status_code == 503

    def test_redis_oom_write_failure_returns_http_503(self, monkeypatch):
        from redis.exceptions import ResponseError

        def out_of_memory():
            raise ResponseError("OOM command not allowed when used memory > 'maxmemory'.")

        monkeypatch.setattr(rate_limiter, "get_rate_limit_redis_client", out_of_memory)
        with pytest.raises(HTTPException) as exc_info:
            rate_limiter.check_question_rate_limit("uid_redis_oom")
        assert exc_info.value.status_code == 503


class TestEndpointRateLimitIntegration:
    def test_stream_429_is_json_before_sse_and_exposes_retry_after(self, monkeypatch):
        from app.config import ALLOWED_ORIGINS

        monkeypatch.setattr(rate_limiter, "QUESTION_RATE_LIMIT", 1)
        user, record, tenant = _mock_auth_for("uid_stream_429")
        app.dependency_overrides[get_current_user] = lambda: user
        with (
            patch("app.routers.chat.resolve_authorized_user", return_value=(record, tenant, None)),
            patch("app.routers.chat.stream_answer_question", return_value=iter([{"type": "done"}])) as stream,
        ):
            with TestClient(app) as client:
                first = client.post("/ask-stream", json={"question": "hello"})
                rejected = client.post(
                    "/ask-stream",
                    json={"question": "hello"},
                    headers={"Origin": ALLOWED_ORIGINS[0]},
                )

        assert first.status_code == 200
        assert rejected.status_code == 429
        assert rejected.headers["content-type"].startswith("application/json")
        assert "Rate limit exceeded" in rejected.json()["detail"]
        assert 0 < int(rejected.headers["retry-after"]) <= 60
        assert rejected.headers["access-control-allow-origin"] == ALLOWED_ORIGINS[0]
        assert "retry-after" in rejected.headers["access-control-expose-headers"].lower()
        stream.assert_called_once()

    def test_question_server_failures_refund_only_quota_for_both_routes(self):
        user, record, tenant = _mock_auth_for("uid_refunds")
        app.dependency_overrides[get_current_user] = lambda: user
        with (
            patch("app.dependencies.resolve_authorized_user", return_value=(record, tenant, None)),
            patch("app.routers.chat.resolve_authorized_user", return_value=(record, tenant, None)),
            patch("app.routers.chat.answer_question", side_effect=RuntimeError("Gemini 500")),
            patch("app.routers.chat.stream_answer_question", side_effect=RuntimeError("Weaviate down")),
        ):
            with TestClient(app) as client:
                normal = client.post("/ask", json={"question": "hello"})
                streamed = client.post("/ask-stream", json={"question": "hello"})
        test_redis = rate_limiter.get_rate_limit_redis_client()
        assert normal.status_code == 500
        assert streamed.status_code == 200
        assert '"type": "error"' in streamed.text
        assert len(test_redis.records[rate_limiter._bucket_key("question_rate", user["uid"])]) == 2
        assert test_redis.records[rate_limiter._bucket_key("question_daily", user["uid"])] == []

    def test_successful_question_keeps_quota_charge(self):
        user, record, tenant = _mock_auth_for("uid_success")
        app.dependency_overrides[get_current_user] = lambda: user
        with (
            patch("app.dependencies.resolve_authorized_user", return_value=(record, tenant, None)),
            patch("app.routers.chat.resolve_authorized_user", return_value=(record, tenant, None)),
            patch("app.routers.chat.answer_question", return_value={"answer": "ok", "sources": []}),
        ):
            with TestClient(app) as client:
                response = client.post("/ask", json={"question": "hello"})
        assert response.status_code == 200
        test_redis = rate_limiter.get_rate_limit_redis_client()
        assert len(test_redis.records[rate_limiter._bucket_key("question_daily", user["uid"])]) == 1

    def test_failed_refund_returns_redis_503_for_nonstream_request(self):
        user, record, tenant = _mock_auth_for("uid_refund_redis_down")
        app.dependency_overrides[get_current_user] = lambda: user
        with (
            patch("app.dependencies.resolve_authorized_user", return_value=(record, tenant, None)),
            patch("app.routers.chat.answer_question", side_effect=RuntimeError("Gemini 500")),
            patch("app.routers.chat.refund_question_quota", side_effect=HTTPException(status_code=503, detail="Redis unavailable")),
        ):
            with TestClient(app) as client:
                response = client.post("/ask", json={"question": "hello"})
        assert response.status_code == 503

    def test_async_upload_offloads_sync_rate_limit_call(self):
        from fastapi import HTTPException

        user, record, tenant = _mock_auth_for("uid_upload_thread")
        app.dependency_overrides[get_current_user] = lambda: user
        observed_thread = {}

        def reject_from_rate_limiter(uid):
            observed_thread["id"] = threading.get_ident()
            raise HTTPException(status_code=429, detail="test limit", headers={"Retry-After": "1"})

        with patch("app.dependencies.resolve_authorized_user", return_value=(record, tenant, None)), \
             patch("app.routers.documents.check_upload_rate_limit", side_effect=reject_from_rate_limiter):
            with TestClient(app) as client:
                response = client.post(
                    "/documents/upload",
                    files={"file": ("test.pdf", io.BytesIO(b"unused"), "application/pdf")},
                )

        assert response.status_code == 429
        assert observed_thread["id"] != threading.get_ident()

    def test_redis_unavailable_returns_503_on_all_protected_endpoints(self, monkeypatch):
        from redis.exceptions import ConnectionError as RedisConnectionError

        def unavailable():
            raise RedisConnectionError("test Redis unavailable")

        monkeypatch.setattr(rate_limiter, "get_rate_limit_redis_client", unavailable)
        user, record, tenant = _mock_auth_for("uid_redis_unavailable")
        app.dependency_overrides[get_current_user] = lambda: user

        with (
            patch("app.dependencies.resolve_authorized_user", return_value=(record, tenant, None)),
            patch("app.routers.chat.resolve_authorized_user", return_value=(record, tenant, None)),
            patch("app.routers.chat.answer_question") as ask,
            patch("app.routers.chat.stream_answer_question") as ask_stream,
            patch("app.services.rag_service.get_gemini_client") as gemini,
            patch("app.services.rag_service.embed_query") as embed_query,
            patch("app.services.rag_service.rerank_chunks") as cohere_rerank,
            patch("app.routers.documents._validate_and_read_upload") as validate_upload,
            patch("app.routers.documents.create_document_record") as create_document,
            patch("app.routers.documents.get_authorized_document") as get_document,
            patch("app.routers.documents.embed_documents") as embed_documents,
        ):
            with TestClient(app) as client:
                responses = [
                    client.post("/ask", json={"question": "hello"}),
                    client.post("/ask-stream", json={"question": "hello"}),
                    client.post(
                        "/documents/upload",
                        files={"file": ("test.pdf", io.BytesIO(b"%PDF-1.4 test"), "application/pdf")},
                    ),
                    client.post("/documents/ingest", json={"doc_id": "document-id"}),
                ]

        assert [response.status_code for response in responses] == [503, 503, 503, 503]
        assert all("Retry-After" not in response.headers for response in responses)
        for downstream in (
            ask, ask_stream, gemini, embed_query, cohere_rerank,
            validate_upload, create_document, get_document, embed_documents,
        ):
            downstream.assert_not_called()

    def test_shared_question_limit_prevents_ask_and_ask_stream_bypass(self, monkeypatch):
        monkeypatch.setattr(rate_limiter, "QUESTION_RATE_LIMIT", 2)
        monkeypatch.setattr(rate_limiter, "QUESTION_DAILY_QUOTA", 100)

        user, record, tenant = _mock_auth_for("uid_shared_q")
        app.dependency_overrides[get_current_user] = lambda: user

        with patch("app.dependencies.resolve_authorized_user", return_value=(record, tenant, None)), \
             patch("app.routers.chat.resolve_authorized_user", return_value=(record, tenant, None)), \
             patch("app.routers.chat.answer_question", return_value={"answer": "ok", "sources": []}) as mock_ans, \
             patch("app.routers.chat.stream_answer_question", return_value=iter([{"type": "done"}])) as mock_stream:
            with TestClient(app) as client:
                # 1st via /ask -> 200
                r1 = client.post("/ask", json={"question": "hi"})
                assert r1.status_code == 200
                # 2nd via /ask-stream -> 200
                r2 = client.post("/ask-stream", json={"question": "hi"})
                assert r2.status_code == 200
                # 3rd via /ask -> 429 (cannot bypass!) and answer_question NOT called
                r3 = client.post("/ask", json={"question": "hi"})
                assert r3.status_code == 429
                assert "Retry-After" in r3.headers
                # 4th via /ask-stream -> 429 and stream_answer_question NOT called
                r4 = client.post("/ask-stream", json={"question": "hi"})
                assert r4.status_code == 429
                assert "Retry-After" in r4.headers

        assert mock_ans.call_count == 1
        assert mock_stream.call_count == 1

    def test_upload_rate_limit_enforced_before_file_read(self, monkeypatch):
        monkeypatch.setattr(rate_limiter, "UPLOAD_RATE_LIMIT", 1)
        monkeypatch.setattr(rate_limiter, "UPLOAD_RATE_WINDOW_SECONDS", 3600)

        user, record, tenant = _mock_auth_for("uid_upload")
        app.dependency_overrides[get_current_user] = lambda: user

        with patch("app.dependencies.resolve_authorized_user", return_value=(record, tenant, None)), \
             patch("app.routers.documents.create_document_record", return_value={"doc_id": "d1"}) as mock_create:
            with TestClient(app) as client:
                f1 = {"file": ("test.pdf", io.BytesIO(b"%PDF-1.4 test"), "application/pdf")}
                r1 = client.post("/documents/upload", files=f1)
                assert r1.status_code == 200

                f2 = {"file": ("test2.pdf", io.BytesIO(b"%PDF-1.4 test2"), "application/pdf")}
                r2 = client.post("/documents/upload", files=f2)
                assert r2.status_code == 429
                assert "Retry-After" in r2.headers

        assert mock_create.call_count == 1

    def test_ingest_rate_limit_enforced_before_processing(self, monkeypatch):
        monkeypatch.setattr(rate_limiter, "INGEST_RATE_LIMIT", 1)
        monkeypatch.setattr(rate_limiter, "INGEST_RATE_WINDOW_SECONDS", 3600)

        user, record, tenant = _mock_auth_for("uid_ingest")
        app.dependency_overrides[get_current_user] = lambda: user

        with patch("app.dependencies.resolve_authorized_user", return_value=(record, tenant, None)), \
             patch("app.routers.documents.get_authorized_document", return_value={"doc_id": "d1", "status": "completed", "chunk_count": 5, "file_path": __file__}) as mock_doc:
            with TestClient(app) as client:
                r1 = client.post("/documents/ingest", json={"doc_id": "d1"})
                assert r1.status_code == 200
                r2 = client.post("/ingest", json={"doc_id": "d1"})
                assert r2.status_code == 429
                assert "Retry-After" in r2.headers

        assert mock_doc.call_count == 1
