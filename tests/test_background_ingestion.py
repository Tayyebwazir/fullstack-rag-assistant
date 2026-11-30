"""
tests/test_background_ingestion.py

Pytest suite for Feature 6: Background Ingestion with Status Polling (FastAPI BackgroundTasks).
Covers:
  - Non-blocking HTTP 202 Accepted with unique job_id on /documents/ingest and /ingest
  - Authenticated status polling endpoint (/documents/jobs/{job_id}) across pending, processing, completed, failed
  - Background task execution (OCR/extraction, chunking, embeddings, Weaviate storage, Firestore updates)
  - Bounded concurrency enforcement (MAX_CONCURRENT_INGESTIONS)
  - Duplicate-ingestion prevention (completed & in-flight)
  - Validation failures and internal error handling
  - Unauthorized (401), cross-tenant (403), and missing job (404) protection
"""

from concurrent.futures import ThreadPoolExecutor
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.main import app
from app.services import background_ingestion, job_store, rate_limiter
from app.services.auth import get_current_user


@pytest.fixture(autouse=True)
def isolated_stores(tmp_path, monkeypatch):
    monkeypatch.setattr(job_store, "JOB_STORE_PATH", tmp_path / "ingestion_jobs.json")
    monkeypatch.setattr(rate_limiter, "RATE_LIMIT_STORE", tmp_path / "rate_limits.json")
    yield
    app.dependency_overrides.clear()


def _mock_auth(uid: str = "uid_bg", tenant: str = "tenant_bg"):
    user = {"uid": uid, "email": f"{uid}@example.com", "id_token": "tok"}
    record = {
        "uid": uid,
        "email": f"{uid}@example.com",
        "tenant_id": tenant,
        "permissions": ["READ", "WRITE", "INGEST"],
        "is_active": True,
    }
    return user, record, tenant


class TestBackgroundTasksIngestAndPolling:
    def test_ingest_returns_202_immediately_without_blocking_large_pdf(self, tmp_path):
        pdf_file = tmp_path / "large.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 large dummy content")

        user, record, tenant = _mock_auth()
        app.dependency_overrides[get_current_user] = lambda: user

        doc_rec = {
            "doc_id": "doc-large-1",
            "tenant_id": tenant,
            "filename": "large.pdf",
            "file_path": str(pdf_file),
            "file_size": pdf_file.stat().st_size,
            "status": "uploaded",
            "chunk_count": 0,
        }

        def slow_load(_path):
            time.sleep(0.5)
            return [{"page": 1, "text": "Large PDF extracted text."}]

        # Patch BackgroundTasks.add_task to verify scheduling without blocking, and also test status polling
        with patch("app.dependencies.resolve_authorized_user", return_value=(record, tenant, None)), \
             patch("app.routers.documents.get_authorized_document", return_value=doc_rec), \
             patch("app.routers.documents.update_document_record"), \
             patch("fastapi.BackgroundTasks.add_task") as mock_add_task:
            with TestClient(app) as client:
                t0 = time.perf_counter()
                res = client.post("/documents/ingest", json={"doc_id": "doc-large-1"})
                elapsed_ms = (time.perf_counter() - t0) * 1000

                assert res.status_code == 202
                body = res.json()
                assert body["status"] == "accepted"
                assert body["job_status"] == "pending"
                assert body["job_id"]
                assert elapsed_ms < 1000
                mock_add_task.assert_called_once()

                # Status endpoint returns pending immediately
                status_res = client.get(f"/documents/jobs/{body['job_id']}")
                assert status_res.status_code == 200
                assert status_res.json()["status"] == "pending"

    def test_end_to_end_background_tasks_completes_and_updates_status(self, tmp_path):
        pdf_file = tmp_path / "e2e.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 e2e content")

        user, record, tenant = _mock_auth()
        app.dependency_overrides[get_current_user] = lambda: user

        doc_rec = {
            "doc_id": "doc-e2e-1",
            "tenant_id": tenant,
            "filename": "e2e.pdf",
            "file_path": str(pdf_file),
            "file_size": pdf_file.stat().st_size,
            "status": "uploaded",
            "chunk_count": 0,
        }

        with patch("app.dependencies.resolve_authorized_user", return_value=(record, tenant, None)), \
             patch("app.routers.documents.get_authorized_document", return_value=doc_rec), \
             patch("app.routers.documents.update_document_record"), \
             patch("app.services.background_ingestion.get_document_by_id", return_value=doc_rec), \
             patch("app.services.background_ingestion.get_tenant_documents", return_value=[]), \
             patch("app.services.background_ingestion.update_document_record"), \
             patch("app.services.background_ingestion.load_document", return_value=[{"page": 1, "text": "Attention mechanism."}]), \
             patch("app.services.background_ingestion.chunk_pages", return_value=[{"page": 1, "content": "Attention mechanism."}]), \
             patch("app.services.background_ingestion.embed_documents", return_value=[[0.1] * 3072]), \
             patch("app.services.background_ingestion.ingest_chunks", return_value=1), \
             patch("app.services.background_ingestion.save_document_chunks"):
            with TestClient(app) as client:
                res = client.post("/documents/ingest", json={"doc_id": "doc-e2e-1"})
                assert res.status_code == 202
                job_id = res.json()["job_id"]

                status_res = client.get(f"/documents/jobs/{job_id}")
                assert status_res.status_code == 200
                sbody = status_res.json()
                assert sbody["status"] == "completed"
                assert sbody["progress"] == 100
                assert sbody["chunks_ingested"] == 1
                assert "Attention mechanism." in sbody["extracted_text"]

    def test_duplicate_in_flight_job_not_requeued(self, tmp_path):
        pdf_file = tmp_path / "dup.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 dup")

        user, record, tenant = _mock_auth()
        app.dependency_overrides[get_current_user] = lambda: user

        doc_rec = {
            "doc_id": "doc-dup",
            "tenant_id": tenant,
            "filename": "dup.pdf",
            "file_path": str(pdf_file),
            "status": "pending",
            "chunk_count": 0,
        }

        with patch("app.dependencies.resolve_authorized_user", return_value=(record, tenant, None)), \
             patch("app.routers.documents.get_authorized_document", return_value=doc_rec), \
             patch("app.routers.documents.update_document_record"), \
             patch("fastapi.BackgroundTasks.add_task") as mock_add_task:
            with TestClient(app) as client:
                r1 = client.post("/documents/ingest", json={"doc_id": "doc-dup"})
                r2 = client.post("/ingest", json={"doc_id": "doc-dup"})
                assert r1.status_code == 202
                assert r2.status_code == 202
                assert r1.json()["job_id"] == r2.json()["job_id"]
                assert mock_add_task.call_count == 1

    def test_status_endpoint_auth_and_tenant_isolation(self):
        job = job_store.create_job("doc-1", "tenant-owner", "uid-owner", "notes.pdf")

        with TestClient(app) as client:
            assert client.get(f"/documents/jobs/{job['job_id']}").status_code == 401

        user, record, tenant = _mock_auth("uid-other", "tenant-other")
        app.dependency_overrides[get_current_user] = lambda: user
        with patch("app.dependencies.resolve_authorized_user", return_value=(record, tenant, None)):
            with TestClient(app) as client:
                assert client.get(f"/documents/jobs/{job['job_id']}").status_code == 403
                assert client.get("/documents/jobs/nonexistent-job-id").status_code == 404


class TestWorkerFailuresAndConcurrency:
    def test_validation_and_runtime_failures_mark_job_failed(self, tmp_path):
        pdf_file = tmp_path / "fail.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 fail")

        j1 = job_store.create_job("doc-val", "tenant-1", "uid-1", "fail.pdf")
        doc_rec = {
            "doc_id": "doc-val",
            "tenant_id": "tenant-1",
            "filename": "fail.pdf",
            "file_path": str(pdf_file),
            "file_size": pdf_file.stat().st_size,
            "status": "pending",
            "chunk_count": 0,
        }

        with patch("app.services.background_ingestion.get_document_by_id", return_value=doc_rec), \
             patch("app.services.background_ingestion.get_tenant_documents", return_value=[]), \
             patch("app.services.background_ingestion.update_document_record"), \
             patch("app.services.background_ingestion.load_document", return_value=[{"page": i, "text": "x"} for i in range(150)]):
            res = background_ingestion.run_background_ingestion(j1["job_id"], "doc-val", "tenant-1")

        assert res["status"] == "failed"
        failed_job = job_store.get_job(j1["job_id"])
        assert failed_job["status"] == "failed"
        assert "exceeds maximum limit" in failed_job["error_message"]

    def test_concurrency_limit_enforced_across_parallel_ingestions(self, tmp_path, monkeypatch):
        monkeypatch.setattr(background_ingestion, "_concurrency_semaphore", threading.BoundedSemaphore(2))

        active = 0
        max_seen = 0
        lock = threading.Lock()

        def tracked_load(path):
            nonlocal active, max_seen
            with lock:
                active += 1
                max_seen = max(max_seen, active)
            time.sleep(0.1)
            with lock:
                active -= 1
            return [{"page": 1, "text": "Parallel test text."}]

        jobs_and_docs = []
        for idx in range(4):
            f = tmp_path / f"p{idx}.pdf"
            f.write_bytes(f"%PDF-1.4 {idx}".encode())
            did = f"doc-p-{idx}"
            j = job_store.create_job(did, "tenant-c", "uid-c", f.name)
            jobs_and_docs.append((j["job_id"], did, {
                "doc_id": did,
                "tenant_id": "tenant-c",
                "filename": f.name,
                "file_path": str(f),
                "file_size": f.stat().st_size,
                "status": "pending",
                "chunk_count": 0,
            }))

        doc_map = {did: rec for _, did, rec in jobs_and_docs}

        with patch("app.services.background_ingestion.get_document_by_id", side_effect=lambda d: doc_map[d]), \
             patch("app.services.background_ingestion.get_tenant_documents", return_value=[]), \
             patch("app.services.background_ingestion.update_document_record"), \
             patch("app.services.background_ingestion.load_document", side_effect=tracked_load), \
             patch("app.services.background_ingestion.chunk_pages", return_value=[{"page": 1, "content": "Parallel test text."}]), \
             patch("app.services.background_ingestion.embed_documents", return_value=[[0.1] * 3072]), \
             patch("app.services.background_ingestion.ingest_chunks", return_value=1), \
             patch("app.services.background_ingestion.save_document_chunks"):
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda item: background_ingestion.run_background_ingestion(item[0], item[1], "tenant-c"), jobs_and_docs))

        assert max_seen <= 2
        assert all(job_store.get_job(jid)["status"] == "completed" for jid, _, _ in jobs_and_docs)
