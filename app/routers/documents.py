"""Tenant-isolated document management, OCR extraction, and ingestion routes."""

import hashlib
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile

from app.config import (
    BASE_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_CHUNKS_PER_DOC,
    MAX_PDF_PAGES,
)
from app.services.rate_limiter import (
    RATE_LIMIT_STORE,
    check_ingest_rate_limit,
    check_upload_rate_limit,
)
from app.services.background_ingestion import run_background_ingestion
from app.services.job_store import (
    create_job,
    get_active_job_for_doc,
    get_job,
    update_job,
)
from app.dependencies import (
    get_authorized_document,
    require_tenant_permission,
    resolve_authorized_user,
)
from app.schemas import DocIdRequest
from app.services.auth import get_current_user
from app.services.chunker import chunk_pages
from app.services.document_loader import load_document
from app.services.embeddings import embed_documents
from app.services.firebase_db import (
    create_document_record,
    delete_document_record,
    get_tenant_documents,
    save_document_chunks,
    update_document_record,
)
from app.services.vector_store import (
    delete_tenant_document,
    delete_tenant_document_by_id,
    get_tenant_documents_summary,
    ingest_chunks,
)

router = APIRouter(prefix="/documents", tags=["Documents"])

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".doc", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
MAX_FILE_SIZE = 25 * 1024 * 1024  # 25 MB


async def _validate_and_read_upload(file: UploadFile, empty_detail: str) -> tuple[str, bytes]:
    """Validates uploaded file extension and size, returning `(ext, bytes)`."""
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Supported formats: PDF, DOCX, DOC.",
        )

    contents = await file.read()
    file_size = len(contents)
    if file_size == 0:
        raise HTTPException(status_code=400, detail=empty_detail)
    if file_size > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File size exceeds the 25MB limit.")
    return ext, contents


@router.get("/list")
def list_documents(
    tenant_id: str | None = None,
    auth: dict = Depends(require_tenant_permission("READ")),
):
    """Lists only the documents belonging to the authenticated user's authorized tenant."""
    authorized_tenant = auth["tenant_id"]
    if tenant_id and tenant_id != authorized_tenant:
        raise HTTPException(
            status_code=403,
            detail=f"Access Denied: You are not authorized to access tenant '{tenant_id}'.",
        )
    tenant_docs = get_tenant_documents(authorized_tenant)
    return {
        "status": "success",
        "tenant_id": authorized_tenant,
        "documents": tenant_docs,
    }

@router.get("/sources")
def get_sources(
    tenant_id: str | None = None,
    user: dict = Depends(get_current_user),
):
    """Returns document sources strictly isolated to the authenticated user's authorized tenant."""
    if not user or not user.get("uid"):
        raise HTTPException(
            status_code=401,
            detail="Authentication required: missing or invalid user UID.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_record, authorized_tenant, err_msg = resolve_authorized_user(user, "READ")
    if not user_record or not authorized_tenant:
        raise HTTPException(
            status_code=403,
            detail=err_msg or "Access Denied: No authorized tenant assigned.",
        )

    # Prevent cross-tenant data exposure
    if tenant_id and tenant_id != authorized_tenant:
        raise HTTPException(
            status_code=403,
            detail=f"Access Denied: You are not authorized to access tenant '{tenant_id}'.",
        )

    weaviate_summary = get_tenant_documents_summary(authorized_tenant)
    weaviate_sources = {item["source"] for item in weaviate_summary if item.get("source")}
    firestore_docs = get_tenant_documents(authorized_tenant)
    firestore_sources = {doc.get("filename") for doc in firestore_docs if doc.get("filename")}

    sources = sorted(list(weaviate_sources | firestore_sources))
    return {"sources": sources}

@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    auth: dict = Depends(require_tenant_permission("WRITE")),
):
    """Uploads a new PDF, DOCX, DOC, or image file for the authenticated user's authorized tenant."""
    user = auth["user"]
    user_record = auth["user_record"]
    authorized_tenant = auth["tenant_id"]
    uid = user.get("uid")

    # Enforce per-user upload rate limit before reading/saving file or hitting Firestore
    check_upload_rate_limit(uid)

    ext, contents = await _validate_and_read_upload(file, "Uploaded file is empty.")

    doc_id = str(uuid.uuid4())
    safe_filename = Path(file.filename).name.replace(" ", "_")
    tenant_upload_dir = BASE_DIR / "app" / "data" / "tenants" / authorized_tenant
    tenant_upload_dir.mkdir(parents=True, exist_ok=True)
    save_path = tenant_upload_dir / f"{doc_id}_{safe_filename}"

    with open(save_path, "wb") as f:
        f.write(contents)

    now_iso = datetime.now(timezone.utc).isoformat()
    content_hash = hashlib.sha256(contents).hexdigest()

    doc_record = {
        "doc_id": doc_id,
        "tenant_id": authorized_tenant,
        "owner_uid": uid,
        "owner_email": user_record.get("email") or user.get("email", ""),
        "filename": file.filename,
        "file_type": ext.replace(".", "").upper(),
        "file_path": str(save_path),
        "file_size": len(contents),
        "content_hash": content_hash,
        "upload_timestamp": now_iso,
        "updated_timestamp": now_iso,
        "version": 1,
        "status": "uploaded",
        "chunk_count": 0,
        "error_message": None,
    }

    created = create_document_record(doc_record, user.get("id_token"))
    return {
        "status": "success",
        "message": f"Document '{file.filename}' uploaded successfully for Tenant '{authorized_tenant}'.",
        "document": created,
    }


def _compute_file_hash(file_path: Path) -> str:
    """Computes SHA-256 content hash of the document file for duplicate detection."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            sha256.update(chunk)
    return sha256.hexdigest()


@router.post("/ingest", status_code=202)
def ingest_document(
    req: DocIdRequest,
    background_tasks: BackgroundTasks,
    auth: dict = Depends(require_tenant_permission("INGEST")),
):
    """Queues document OCR, chunking, embedding, and Weaviate storage in FastAPI BackgroundTasks and returns 202 Accepted."""
    user = auth["user"]
    uid = user.get("uid")
    authorized_tenant = auth["tenant_id"]

    # 1. Enforce rate limiting: 5 requests per user per hour -> 429
    check_ingest_rate_limit(uid)

    # 2. Prevent cross-tenant ingestion -> 403
    if req.tenant_id and req.tenant_id != authorized_tenant:
        raise HTTPException(
            status_code=403,
            detail=f"Access Denied: You are not authorized to ingest documents into tenant '{req.tenant_id}'.",
        )

    # 3. Verify document ownership within authorized tenant
    doc = get_authorized_document(req.doc_id, authorized_tenant)
    file_path = Path(doc.get("file_path", ""))
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Underlying document file not found on server.")

    filename = doc.get("filename", file_path.name)

    # 4. Duplicate-ingestion prevention: already completed
    if doc.get("status") == "completed" and doc.get("chunk_count", 0) > 0:
        job = create_job(
            doc_id=req.doc_id,
            tenant_id=authorized_tenant,
            uid=uid,
            filename=filename,
            status="completed",
            stage="Completed (duplicate skipped)",
            progress=100,
        )
        update_job(job["job_id"], {
            "chunks_ingested": doc.get("chunk_count", 0),
            "skipped_duplicate": True,
        })
        return {
            "status": "completed",
            "job_id": job["job_id"],
            "doc_id": req.doc_id,
            "job_status": "completed",
            "stage": "Completed (duplicate skipped)",
            "progress": 100,
            "chunks_ingested": doc.get("chunk_count", 0),
            "skipped_duplicate": True,
            "message": f"Document '{filename}' is already ingested with {doc.get('chunk_count')} chunks. Duplicate processing skipped.",
        }

    # 5. Prevent duplicate concurrent queueing for the same document
    active_job = get_active_job_for_doc(req.doc_id, authorized_tenant)
    if active_job:
        return {
            "status": "accepted",
            "job_id": active_job["job_id"],
            "doc_id": req.doc_id,
            "job_status": active_job["status"],
            "stage": active_job.get("stage", "Processing"),
            "progress": active_job.get("progress", 0),
            "message": f"Document '{filename}' is already queued or processing.",
        }

    # 6. Create persistent job & schedule FastAPI BackgroundTasks worker (runs off event loop)
    job = create_job(
        doc_id=req.doc_id,
        tenant_id=authorized_tenant,
        uid=uid,
        filename=filename,
        status="pending",
        stage="Queued for background processing",
        progress=0,
    )
    update_document_record(req.doc_id, {"status": "pending", "error_message": None}, user.get("id_token"))

    background_tasks.add_task(
        run_background_ingestion,
        job_id=job["job_id"],
        doc_id=req.doc_id,
        tenant_id=authorized_tenant,
        id_token=user.get("id_token"),
    )

    return {
        "status": "accepted",
        "job_id": job["job_id"],
        "doc_id": req.doc_id,
        "job_status": "pending",
        "stage": "Queued for background processing",
        "progress": 0,
        "message": f"Ingestion queued for '{filename}'. Poll /documents/jobs/{job['job_id']} for status.",
    }


@router.get("/jobs/{job_id}")
@router.get("/ingest/{job_id}/status")
def get_ingestion_job_status(
    job_id: str,
    auth: dict = Depends(require_tenant_permission("READ")),
):
    """Returns the current status and progress of a background ingestion job, strictly scoped to the tenant."""
    authorized_tenant = auth["tenant_id"]
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Ingestion job '{job_id}' not found.")
    if job.get("tenant_id") != authorized_tenant:
        raise HTTPException(
            status_code=403,
            detail=f"Access Denied: Job '{job_id}' belongs to another tenant.",
        )

    return {
        "job_id": job["job_id"],
        "doc_id": job["doc_id"],
        "filename": job.get("filename", ""),
        "status": job["status"],
        "stage": job.get("stage", ""),
        "progress": job.get("progress", 0),
        "chunks_ingested": job.get("chunks_ingested", 0),
        "error_message": job.get("error_message"),
        "extracted_text": job.get("extracted_text"),
        "skipped_duplicate": job.get("skipped_duplicate", False),
        "created_at": job.get("created_at"),
        "updated_at": job.get("updated_at"),
    }


@router.put("/update")
async def update_document(
    doc_id: str = Form(...),
    file: UploadFile = File(...),
    auth: dict = Depends(require_tenant_permission("UPDATE")),
):
    """Replaces an existing document with a new version, re-extracts, re-chunks,
    and updates vector embeddings in the authorized tenant's shard safely.
    """
    user = auth["user"]
    authorized_tenant = auth["tenant_id"]
    doc = get_authorized_document(doc_id, authorized_tenant)

    ext, contents = await _validate_and_read_upload(file, "Replacement file is empty.")

    new_version = doc.get("version", 1) + 1
    safe_filename = Path(file.filename).name.replace(" ", "_")
    tenant_upload_dir = BASE_DIR / "app" / "data" / "tenants" / authorized_tenant
    tenant_upload_dir.mkdir(parents=True, exist_ok=True)
    staged_path = tenant_upload_dir / f"{doc_id}_v{new_version}_{safe_filename}"

    with open(staged_path, "wb") as f:
        f.write(contents)

    try:
        pages = load_document(staged_path)
        chunks = chunk_pages(pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        chunk_contents = [c["content"] for c in chunks]
        vectors = embed_documents(chunk_contents)

        delete_tenant_document_by_id(doc_id, authorized_tenant)

        count = ingest_chunks(
            chunks=chunks,
            source=file.filename,
            vectors=vectors,
            tenant_id=authorized_tenant,
            doc_id=doc_id,
        )

        save_document_chunks(
            doc_id=doc_id,
            chunks=chunks,
            tenant_id=authorized_tenant,
            source=file.filename,
            id_token=user.get("id_token"),
        )

        old_path = Path(doc.get("file_path", ""))
        if old_path.exists() and old_path != staged_path:
            try:
                old_path.unlink()
            except Exception:
                pass

        now_iso = datetime.now(timezone.utc).isoformat()
        updated_doc = update_document_record(
            doc_id,
            {
                "filename": file.filename,
                "file_type": ext.replace(".", "").upper(),
                "file_path": str(staged_path),
                "file_size": len(contents),
                "version": new_version,
                "status": "completed",
                "chunk_count": count,
                "updated_timestamp": now_iso,
                "error_message": None,
            },
            user.get("id_token"),
        )

        return {
            "status": "success",
            "message": f"Document updated to version {new_version} and re-ingested with {count} chunks in Tenant '{authorized_tenant}'.",
            "document": updated_doc,
        }
    except Exception as exc:
        if staged_path.exists():
            try:
                staged_path.unlink()
            except Exception:
                pass
        logger.error("Document update failed for doc_id '%s': %s", doc_id, exc, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Document update failed due to an internal error. Original document remained safe.",
        ) from exc


@router.delete("/delete")
def delete_document(
    req: DocIdRequest,
    auth: dict = Depends(require_tenant_permission("DELETE")),
):
    """Permanently deletes a document belonging to the authenticated tenant."""
    user = auth["user"]
    authorized_tenant = auth["tenant_id"]
    doc = get_authorized_document(req.doc_id, authorized_tenant)

    delete_tenant_document_by_id(doc.get("doc_id", ""), authorized_tenant)
    delete_tenant_document(doc.get("filename", ""), authorized_tenant)

    file_path = Path(doc.get("file_path", ""))
    if file_path.exists():
        try:
            file_path.unlink()
        except Exception as e:
            print(f"[FileStorage] Deletion note: {e}")

    delete_document_record(req.doc_id, user.get("id_token"))

    return {
        "status": "success",
        "message": f"Permanently deleted document '{doc.get('filename')}' from Tenant '{authorized_tenant}'.",
        "doc_id": req.doc_id,
        "tenant_id": authorized_tenant,
    }


@router.get("/{doc_id}/extracted-text")
def get_extracted_text(
    doc_id: str,
    auth: dict = Depends(require_tenant_permission("READ")),
):
    """Returns the exact extracted text from an uploaded image, note, or PDF."""
    authorized_tenant = auth["tenant_id"]
    doc = get_authorized_document(doc_id, authorized_tenant)

    file_path = Path(doc.get("file_path", ""))
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Underlying document file not found on server.")

    pages = load_document(file_path)
    full_text = "\n\n".join(f"[Page {p['page']}]\n{p['text']}" for p in pages if p.get("text", "").strip())
    return {
        "status": "success",
        "doc_id": doc_id,
        "filename": doc.get("filename", file_path.name),
        "file_type": doc.get("file_type", ""),
        "total_pages": len(pages),
        "extracted_text": full_text,
    }
