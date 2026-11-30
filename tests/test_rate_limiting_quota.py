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
"""

from concurrent.futures import ThreadPoolExecutor
import io
import sys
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


@pytest.fixture(autouse=True)
def isolated_rate_store(tmp_path, monkeypatch):
    """Uses an isolated temp rate_limits.json per test."""
    tmp_store = tmp_path / "rate_limits.json"
    monkeypatch.setattr(rate_limiter, "RATE_LIMIT_STORE", tmp_store)
    yield
    app.dependency_overrides.clear()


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


class TestEndpointRateLimitIntegration:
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

    def test_ingest_rate_limit_enforced_before_processing(self, monkeypatch, tmp_path):
        from app.services import job_store
        monkeypatch.setattr(job_store, "JOB_STORE_PATH", tmp_path / "jobs.json")
        monkeypatch.setattr(rate_limiter, "INGEST_RATE_LIMIT", 1)
        monkeypatch.setattr(rate_limiter, "INGEST_RATE_WINDOW_SECONDS", 3600)

        user, record, tenant = _mock_auth_for("uid_ingest")
        app.dependency_overrides[get_current_user] = lambda: user

        with patch("app.dependencies.resolve_authorized_user", return_value=(record, tenant, None)), \
             patch("app.routers.documents.get_authorized_document", return_value={"doc_id": "d1", "status": "completed", "chunk_count": 5, "file_path": __file__}) as mock_doc:
            with TestClient(app) as client:
                r1 = client.post("/documents/ingest", json={"doc_id": "d1"})
                assert r1.status_code == 202
                r2 = client.post("/ingest", json={"doc_id": "d1"})
                assert r2.status_code == 429
                assert "Retry-After" in r2.headers

        assert mock_doc.call_count == 1
