"""Shared structured query logging and authenticated user feedback storage."""

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import threading
import uuid

from fastapi import HTTPException

from app.config import BASE_DIR

logger = logging.getLogger(__name__)

QUERY_LOG_PATH: Path = BASE_DIR / "app" / "data" / "rag_query_logs.jsonl"
FEEDBACK_STORE_PATH: Path = BASE_DIR / "app" / "data" / "feedback_records.json"
_log_lock = threading.RLock()
_feedback_lock = threading.RLock()

_SECRET_PATTERN = re.compile(r"(Bearer\s+[A-Za-z0-9\-._~+/]+=*|AIza[0-9A-Za-z\-_]{20,}|cohere_[0-9A-Za-z]+)", re.IGNORECASE)


def _sanitize_text(text: str | None) -> str:
    if not text:
        return ""
    return _SECRET_PATTERN.sub("[REDACTED]", str(text))


def _read_feedback_store() -> dict[str, dict]:
    if not FEEDBACK_STORE_PATH.exists():
        return {}
    try:
        with open(FEEDBACK_STORE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_feedback_atomic(records: dict[str, dict]) -> None:
    FEEDBACK_STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=str(FEEDBACK_STORE_PATH.parent),
        prefix="feedback_",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(records, f)
        os.replace(tmp_path, FEEDBACK_STORE_PATH)
    except Exception as exc:
        logger.warning("Could not persist feedback atomically: %s", exc)
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass


def log_rag_interaction(
    answer_id: str,
    endpoint: str,
    uid: str | None,
    tenant_id: str,
    original_query: str,
    rewritten_query: str,
    selected_chunks: list[dict],
    latency_ms: float,
    has_chunks: bool,
) -> dict:
    """Writes a structured JSONL log entry for /ask and /ask-stream without credentials or tokens."""
    chunk_entries = []
    for rank, chunk in enumerate(selected_chunks or [], start=1):
        source = chunk.get("source", "unknown")
        page = chunk.get("page", 1)
        chunk_index = chunk.get("chunk_index", 0)
        chunk_entries.append({
            "chunk_id": f"{source}:p{page}:c{chunk_index}",
            "source": source,
            "page": page,
            "chunk_index": chunk_index,
            "rank": rank,
            "rerank_position": chunk.get("rerank_position"),
            "relevance_score": chunk.get("relevance_score"),
            "distance": chunk.get("distance"),
            "score": chunk.get("score"),
        })

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "answer_id": answer_id,
        "endpoint": endpoint,
        "uid": (uid or "").strip() or "anonymous",
        "tenant_id": tenant_id,
        "original_query": _sanitize_text(original_query),
        "rewritten_query": _sanitize_text(rewritten_query),
        "was_rewritten": rewritten_query != original_query,
        "retrieved_chunks": chunk_entries,
        "has_chunks": bool(has_chunks),
        "latency_ms": round(float(latency_ms), 2),
    }

    with _log_lock:
        QUERY_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(QUERY_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    return entry


def get_query_log_by_answer_id(answer_id: str) -> dict | None:
    """Looks up a logged RAG interaction by answer_id."""
    if not QUERY_LOG_PATH.exists():
        return None
    with _log_lock:
        try:
            with open(QUERY_LOG_PATH, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("answer_id") == answer_id:
                        return rec
        except Exception:
            return None
    return None


def submit_feedback(
    uid: str,
    tenant_id: str,
    answer_id: str,
    rating: str,
    comment: str | None = None,
) -> dict:
    """Persists thumbs-up/down feedback, enforcing tenant/user isolation and preventing duplicates."""
    clean_uid = (uid or "").strip()
    if not clean_uid:
        raise HTTPException(status_code=401, detail="Authentication required: missing user UID.")

    logged = get_query_log_by_answer_id(answer_id)
    if logged is not None:
        if logged.get("tenant_id") != tenant_id or (
            logged.get("uid") not in ("anonymous", clean_uid)
        ):
            raise HTTPException(
                status_code=403,
                detail="Access Denied: You are not authorized to submit feedback for this answer.",
            )

    dedup_key = f"{clean_uid}:{answer_id}"
    now = datetime.now(timezone.utc).isoformat()
    sanitized_comment = _sanitize_text(comment).strip() if comment else None

    with _feedback_lock:
        records = _read_feedback_store()
        if dedup_key in records:
            raise HTTPException(
                status_code=409,
                detail="Feedback has already been submitted for this answer.",
            )

        record = {
            "feedback_id": str(uuid.uuid4()),
            "answer_id": answer_id,
            "uid": clean_uid,
            "tenant_id": tenant_id,
            "rating": rating,
            "comment": sanitized_comment,
            "is_eval_candidate": rating == "down",
            "original_query": logged.get("original_query") if logged else None,
            "rewritten_query": logged.get("rewritten_query") if logged else None,
            "created_at": now,
        }
        records[dedup_key] = record
        _write_feedback_atomic(records)

    # Never expose tenant_id to users in response payloads
    return {
        "status": "success",
        "feedback_id": record["feedback_id"],
        "answer_id": answer_id,
        "rating": rating,
        "is_eval_candidate": record["is_eval_candidate"],
        "created_at": now,
    }


def export_thumbs_down_candidates() -> list[dict]:
    """Returns all thumbs-down feedback records enriched with query log context for evaluation."""
    with _feedback_lock:
        records = _read_feedback_store()
        candidates = []
        for rec in records.values():
            if rec.get("rating") != "down":
                continue
            logged = get_query_log_by_answer_id(rec["answer_id"])
            candidates.append({
                "feedback_id": rec["feedback_id"],
                "answer_id": rec["answer_id"],
                "original_query": rec.get("original_query") or (logged.get("original_query") if logged else None),
                "rewritten_query": rec.get("rewritten_query") or (logged.get("rewritten_query") if logged else None),
                "retrieved_chunks": logged.get("retrieved_chunks", []) if logged else [],
                "comment": rec.get("comment"),
                "created_at": rec.get("created_at"),
            })
        return candidates
