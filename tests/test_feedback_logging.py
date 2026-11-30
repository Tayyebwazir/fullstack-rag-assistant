"""
tests/test_feedback_logging.py

Pytest suite for Feature 7: Feedback and Logging.
Covers:
  - Unique answer_id returned by /ask and /ask-stream
  - Authenticated POST /feedback (201), duplicate prevention (409), 401 unauthenticated, 403 cross-tenant/cross-user
  - No tenant_id exposure in feedback responses
  - Shared structured logging for /ask and /ask-stream (original_query, rewritten_query, chunk_ids, ranks, latency_ms)
  - Privacy / secret redaction (Bearer tokens & API keys never logged)
  - Thumbs-down candidate collection for evaluation dataset curation
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import pytest

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.main import app
from app.services import feedback_log, rate_limiter
from app.services.auth import get_current_user


@pytest.fixture(autouse=True)
def isolated_feedback_and_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(feedback_log, "QUERY_LOG_PATH", tmp_path / "rag_query_logs.jsonl")
    monkeypatch.setattr(feedback_log, "FEEDBACK_STORE_PATH", tmp_path / "feedback_records.json")
    monkeypatch.setattr(rate_limiter, "RATE_LIMIT_STORE", tmp_path / "rate_limits.json")
    yield
    app.dependency_overrides.clear()


def _mock_auth(uid: str = "uid_fb", tenant: str = "tenant_fb"):
    user = {"uid": uid, "email": f"{uid}@example.com", "id_token": "secret-id-token"}
    record = {
        "uid": uid,
        "email": f"{uid}@example.com",
        "tenant_id": tenant,
        "permissions": ["READ", "WRITE"],
        "is_active": True,
    }
    return user, record, tenant


class TestSharedStructuredLogging:
    def test_ask_and_ask_stream_log_structured_fields_and_return_answer_id(self):
        user, record, tenant = _mock_auth("uid_log", "tenant_log")
        app.dependency_overrides[get_current_user] = lambda: user

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(text="Scaled Dot-Product Attention.")
        mock_client.models.generate_content_stream.return_value = [SimpleNamespace(text="Streamed answer.")]

        mock_chunks = [{
            "source": "Attention is all you need.pdf",
            "page": 4,
            "chunk_index": 2,
            "content": "Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V",
            "rerank_position": 1,
            "relevance_score": 0.99,
            "distance": 0.18,
            "score": 0.91,
        }]

        with patch("app.dependencies.resolve_authorized_user", return_value=(record, tenant, None)), \
             patch("app.routers.chat.resolve_authorized_user", return_value=(record, tenant, None)), \
             patch("app.services.rag_service.embed_query", return_value=[0.1] * 3072), \
             patch("app.services.rag_service.search_chunks", return_value=mock_chunks), \
             patch("app.services.rag_service.rerank_chunks", return_value=mock_chunks), \
             patch("app.services.rag_service.get_gemini_client", return_value=mock_client):
            with TestClient(app) as client:
                r1 = client.post("/ask", json={"question": "What is Scaled Dot-Product Attention?"})
                assert r1.status_code == 200
                aid1 = r1.json()["answer_id"]
                assert aid1

                r2 = client.post("/ask-stream", json={"question": "Explain Scaled Dot-Product Attention"})
                assert r2.status_code == 200
                assert "answer_id" in r2.text

        lines = [json.loads(line) for line in feedback_log.QUERY_LOG_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == 2
        assert {entry["endpoint"] for entry in lines} == {"/ask", "/ask-stream"}
        for entry in lines:
            assert entry["original_query"]
            assert entry["rewritten_query"]
            assert entry["latency_ms"] >= 0
            assert entry["retrieved_chunks"][0]["chunk_id"] == "Attention is all you need.pdf:p4:c2"
            assert entry["retrieved_chunks"][0]["rank"] == 1
            assert entry["retrieved_chunks"][0]["relevance_score"] == 0.99

    def test_sensitive_tokens_and_keys_redacted_in_logs(self):
        entry = feedback_log.log_rag_interaction(
            answer_id="ans-sec-1",
            endpoint="/ask",
            uid="uid_sec",
            tenant_id="tenant_sec",
            original_query="Bearer eyJhbGciOiJSUzI1NiJ9.secret.sig",
            rewritten_query="AIzaSyDummySecretKey123456789012345",
            selected_chunks=[],
            latency_ms=12.5,
            has_chunks=False,
        )
        raw_log = feedback_log.QUERY_LOG_PATH.read_text(encoding="utf-8")
        assert "eyJhbGciOiJSUzI1NiJ9" not in raw_log
        assert "AIzaSyDummySecretKey123456789012345" not in raw_log
        assert "[REDACTED]" in entry["original_query"]
        assert "[REDACTED]" in entry["rewritten_query"]


class TestFeedbackEndpointAndEvalCandidates:
    def test_feedback_submission_duplicate_prevention_and_no_tenant_exposure(self):
        user, record, tenant = _mock_auth("uid_fb1", "tenant_fb1")
        feedback_log.log_rag_interaction(
            answer_id="ans-123",
            endpoint="/ask",
            uid="uid_fb1",
            tenant_id="tenant_fb1",
            original_query="What is dropout?",
            rewritten_query="What is dropout?",
            selected_chunks=[{"source": "Attention is all you need.pdf", "page": 8, "chunk_index": 0}],
            latency_ms=100.0,
            has_chunks=True,
        )

        # Unauthenticated -> 401
        with TestClient(app) as client:
            assert client.post("/feedback", json={"answer_id": "ans-123", "rating": "down"}).status_code == 401

        app.dependency_overrides[get_current_user] = lambda: user
        with patch("app.dependencies.resolve_authorized_user", return_value=(record, tenant, None)):
            with TestClient(app) as client:
                r1 = client.post("/feedback", json={"answer_id": "ans-123", "rating": "down", "comment": "Missed value"})
                assert r1.status_code == 201
                body = r1.json()
                assert body["status"] == "success"
                assert body["rating"] == "down"
                assert body["is_eval_candidate"] is True
                assert "tenant_id" not in body

                # Duplicate feedback -> 409 Conflict
                r2 = client.post("/feedback", json={"answer_id": "ans-123", "rating": "up"})
                assert r2.status_code == 409

        candidates = feedback_log.export_thumbs_down_candidates()
        assert len(candidates) == 1
        assert candidates[0]["answer_id"] == "ans-123"
        assert candidates[0]["original_query"] == "What is dropout?"

    def test_cross_tenant_feedback_rejected_with_403(self):
        feedback_log.log_rag_interaction(
            answer_id="ans-owner",
            endpoint="/ask",
            uid="uid_owner",
            tenant_id="tenant_owner",
            original_query="Owner Q",
            rewritten_query="Owner Q",
            selected_chunks=[],
            latency_ms=50.0,
            has_chunks=False,
        )

        other_user, other_record, other_tenant = _mock_auth("uid_other", "tenant_other")
        app.dependency_overrides[get_current_user] = lambda: other_user
        with patch("app.dependencies.resolve_authorized_user", return_value=(other_record, other_tenant, None)):
            with TestClient(app) as client:
                res = client.post("/feedback", json={"answer_id": "ans-owner", "rating": "up"})
                assert res.status_code == 403
                assert "tenant_owner" not in res.text
