"""FastAPI BackgroundTasks worker for non-blocking OCR, chunking, embedding, and Weaviate storage."""

from datetime import datetime, timezone
import hashlib
import logging
from pathlib import Path
import threading

from app.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHUNK_STRATEGY,
    MAX_CHUNKS_PER_DOC,
    MAX_CONCURRENT_INGESTIONS,
    MAX_PDF_PAGES,
)
from app.services.chunker import chunk_pages
from app.services.document_loader import load_document
from app.services.embeddings import embed_documents
from app.services.firebase_db import (
    get_document_by_id,
    get_tenant_documents,
    save_document_chunks,
    update_document_record,
)
from app.services.job_store import update_job
from app.services.vector_store import ingest_chunks

logger = logging.getLogger(__name__)

_concurrency_semaphore = threading.BoundedSemaphore(max(1, MAX_CONCURRENT_INGESTIONS))
_doc_locks_guard = threading.Lock()
_doc_locks: dict[str, threading.Lock] = {}


def _get_doc_lock(doc_id: str) -> threading.Lock:
    with _doc_locks_guard:
        if doc_id not in _doc_locks:
            _doc_locks[doc_id] = threading.Lock()
        return _doc_locks[doc_id]


def _compute_file_hash(file_path: Path) -> str:
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            sha256.update(chunk)
    return sha256.hexdigest()


class IngestionValidationError(ValueError):
    """Validation failure during background ingestion (page/chunk limits, empty text, missing file)."""


def run_background_ingestion(
    job_id: str,
    doc_id: str,
    tenant_id: str,
    id_token: str | None = None,
) -> dict:
    """Runs document ingestion off the event loop with bounded concurrency and per-document locking."""
    with _concurrency_semaphore:
        doc_lock = _get_doc_lock(doc_id)
        with doc_lock:
            try:
                update_job(job_id, {"status": "processing", "stage": "Validating document", "progress": 10})

                doc = get_document_by_id(doc_id)
                if not doc or doc.get("tenant_id") != tenant_id:
                    raise IngestionValidationError(f"Document '{doc_id}' not found for tenant '{tenant_id}'.")

                file_path = Path(doc.get("file_path", ""))
                if not file_path.exists():
                    raise IngestionValidationError("Underlying document file not found on server.")

                file_hash = _compute_file_hash(file_path)

                # Duplicate Check A: Already completed on this doc_id
                if doc.get("status") == "completed" and doc.get("chunk_count", 0) > 0:
                    chunks_count = doc.get("chunk_count", 0)
                    update_job(job_id, {
                        "status": "completed",
                        "stage": "Completed (duplicate skipped)",
                        "progress": 100,
                        "chunks_ingested": chunks_count,
                        "skipped_duplicate": True,
                    })
                    return {"status": "completed", "chunks_ingested": chunks_count, "skipped_duplicate": True}

                # Duplicate Check B: Matching content hash or filename+size in tenant
                tenant_docs = get_tenant_documents(tenant_id)
                for existing_doc in tenant_docs:
                    if (
                        existing_doc.get("doc_id") != doc_id
                        and existing_doc.get("status") == "completed"
                        and existing_doc.get("chunk_count", 0) > 0
                        and (
                            existing_doc.get("content_hash") == file_hash
                            or (
                                existing_doc.get("filename") == doc.get("filename")
                                and existing_doc.get("file_size") == doc.get("file_size")
                            )
                        )
                    ):
                        existing_chunks = existing_doc.get("chunk_count", 0)
                        update_document_record(
                            doc_id,
                            {
                                "status": "completed",
                                "chunk_count": existing_chunks,
                                "content_hash": file_hash,
                                "error_message": None,
                                "updated_timestamp": datetime.now(timezone.utc).isoformat(),
                            },
                            id_token,
                        )
                        update_job(job_id, {
                            "status": "completed",
                            "stage": "Completed (duplicate skipped)",
                            "progress": 100,
                            "chunks_ingested": existing_chunks,
                            "skipped_duplicate": True,
                        })
                        return {"status": "completed", "chunks_ingested": existing_chunks, "skipped_duplicate": True}

                update_document_record(doc_id, {"status": "processing", "error_message": None}, id_token)

                # 1. OCR / Text Extraction
                update_job(job_id, {"status": "processing", "stage": "Extracting text & running OCR", "progress": 25})
                pages = load_document(file_path)
                if len(pages) > MAX_PDF_PAGES:
                    raise IngestionValidationError(
                        f"Document exceeds maximum limit of {MAX_PDF_PAGES} pages (uploaded: {len(pages)} pages)."
                    )

                # 2. Chunking
                update_job(job_id, {"status": "processing", "stage": "Chunking document", "progress": 45})
                chunks = chunk_pages(pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP, strategy=CHUNK_STRATEGY)
                if not chunks:
                    raise IngestionValidationError("No readable text found to chunk in the document.")
                if len(chunks) > MAX_CHUNKS_PER_DOC:
                    raise IngestionValidationError(
                        f"Document produced {len(chunks)} chunks, exceeding the safety limit of {MAX_CHUNKS_PER_DOC} chunks."
                    )

                # 3. Embedding Generation
                update_job(job_id, {"status": "processing", "stage": "Generating embeddings", "progress": 65})
                contents = [c["content"] for c in chunks]
                vectors = embed_documents(contents)

                # 4. Weaviate Storage
                update_job(job_id, {"status": "processing", "stage": "Storing vectors in Weaviate", "progress": 85})
                source_name = doc.get("filename", file_path.name)
                count = ingest_chunks(
                    chunks=chunks,
                    source=source_name,
                    vectors=vectors,
                    tenant_id=tenant_id,
                    doc_id=doc.get("doc_id", ""),
                )

                save_document_chunks(
                    doc_id=doc_id,
                    chunks=chunks,
                    tenant_id=tenant_id,
                    source=source_name,
                    id_token=id_token,
                )

                update_document_record(
                    doc_id,
                    {
                        "status": "completed",
                        "chunk_count": count,
                        "content_hash": file_hash,
                        "error_message": None,
                        "updated_timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                    id_token,
                )

                full_extracted_text = "\n\n".join(
                    f"[Page {p['page']}]\n{p['text']}" for p in pages if p.get("text", "").strip()
                )

                update_job(job_id, {
                    "status": "completed",
                    "stage": "Completed",
                    "progress": 100,
                    "chunks_ingested": count,
                    "extracted_text": full_extracted_text,
                    "error_message": None,
                })
                return {
                    "status": "completed",
                    "chunks_ingested": count,
                    "extracted_text": full_extracted_text,
                }
            except IngestionValidationError as exc:
                logger.warning("Ingestion validation failed for doc_id '%s' (job '%s'): %s", doc_id, job_id, exc)
                update_document_record(doc_id, {"status": "failed", "error_message": str(exc)}, id_token)
                update_job(job_id, {"status": "failed", "stage": "Failed", "progress": 100, "error_message": str(exc)})
                return {"status": "failed", "error": str(exc)}
            except Exception as exc:
                logger.error("Background ingestion failed for doc_id '%s' (job '%s'): %s", doc_id, job_id, exc, exc_info=True)
                update_document_record(doc_id, {"status": "failed", "error_message": "Internal ingestion error."}, id_token)
                update_job(job_id, {"status": "failed", "stage": "Failed", "progress": 100, "error_message": str(exc)})
                return {"status": "failed", "error": str(exc)}
