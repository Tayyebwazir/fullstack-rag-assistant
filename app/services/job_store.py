"""Thread-safe, atomic file-backed job persistence for background document ingestion."""

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import tempfile
import threading
import uuid

from app.config import BASE_DIR

logger = logging.getLogger(__name__)

JOB_STORE_PATH: Path = BASE_DIR / "app" / "data" / "ingestion_jobs.json"
_job_lock = threading.RLock()


def _read_jobs() -> dict[str, dict]:
    if not JOB_STORE_PATH.exists():
        return {}
    try:
        with open(JOB_STORE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_jobs_atomic(jobs: dict[str, dict]) -> None:
    JOB_STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=str(JOB_STORE_PATH.parent),
        prefix="ingestion_jobs_",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(jobs, f)
        os.replace(tmp_path, JOB_STORE_PATH)
    except Exception as exc:
        logger.warning("Could not persist ingestion jobs atomically: %s", exc)
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass


def create_job(
    doc_id: str,
    tenant_id: str,
    uid: str,
    filename: str = "",
    status: str = "pending",
    stage: str = "Queued for background processing",
    progress: int = 0,
    job_id: str | None = None,
) -> dict:
    """Creates and persists a new ingestion job record."""
    jid = job_id or str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    record = {
        "job_id": jid,
        "doc_id": doc_id,
        "tenant_id": tenant_id,
        "uid": uid,
        "filename": filename,
        "status": status,
        "stage": stage,
        "progress": progress,
        "chunks_ingested": 0,
        "error_message": None,
        "extracted_text": None,
        "skipped_duplicate": False,
        "created_at": now,
        "updated_at": now,
    }
    with _job_lock:
        jobs = _read_jobs()
        jobs[jid] = record
        _write_jobs_atomic(jobs)
    return dict(record)


def update_job(job_id: str, updates: dict) -> dict | None:
    """Atomically updates an existing job record."""
    with _job_lock:
        jobs = _read_jobs()
        record = jobs.get(job_id)
        if not record:
            return None
        record.update(updates)
        record["updated_at"] = datetime.now(timezone.utc).isoformat()
        jobs[job_id] = record
        _write_jobs_atomic(jobs)
        return dict(record)


def get_job(job_id: str) -> dict | None:
    """Retrieves a job record by job_id."""
    with _job_lock:
        jobs = _read_jobs()
        rec = jobs.get(job_id)
        return dict(rec) if rec else None


def get_active_job_for_doc(doc_id: str, tenant_id: str) -> dict | None:
    """Returns an in-flight ('pending' or 'processing') job for `(doc_id, tenant_id)` if one exists."""
    with _job_lock:
        jobs = _read_jobs()
        for rec in jobs.values():
            if (
                rec.get("doc_id") == doc_id
                and rec.get("tenant_id") == tenant_id
                and rec.get("status") in ("pending", "processing")
            ):
                return dict(rec)
        return None

