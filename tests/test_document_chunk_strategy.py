import asyncio
from contextlib import ExitStack
from io import BytesIO
from unittest.mock import patch

import pytest
from starlette.datastructures import UploadFile

from app.routers import documents
from app.schemas import DocIdRequest


PAGES = [{"page": 1, "text": "Alpha one. Bravo two. Charlie three."}]
EXPECTED_CHUNKS = {
    "fixed": ["Alpha one. Bravo two. Ch", ". Charlie three."],
    "recursive": ["Alpha one. Bravo two.", "two. Charlie three."],
}
AUTH = {"user": {"uid": "user-1", "id_token": "token"}, "tenant_id": "tenant-1"}


@pytest.mark.parametrize("strategy", ["fixed", "recursive"])
@pytest.mark.parametrize("path", ["ingest", "update"])
def test_document_ingestion_paths_apply_configured_chunk_strategy(tmp_path, monkeypatch, strategy, path):
    monkeypatch.setattr(documents, "CHUNK_SIZE", 24)
    monkeypatch.setattr(documents, "CHUNK_OVERLAP", 4)
    monkeypatch.setattr(documents, "CHUNK_STRATEGY", strategy)
    monkeypatch.setattr(documents, "BASE_DIR", tmp_path)

    old_file = tmp_path / "original.pdf"
    old_file.write_bytes(b"original document")
    record = {
        "doc_id": "doc-1",
        "filename": "original.pdf",
        "file_path": str(old_file),
        "file_size": old_file.stat().st_size,
        "version": 1,
        "status": "uploaded",
        "chunk_count": 0,
    }
    ingested = {}

    def capture_ingestion(*, chunks, **kwargs):
        ingested["contents"] = [chunk["content"] for chunk in chunks]
        return len(chunks)

    shared_patches = [
        patch.object(documents, "load_document", return_value=PAGES),
        patch.object(documents, "embed_documents", return_value=[[0.1]]),
        patch.object(documents, "ingest_chunks", side_effect=capture_ingestion),
        patch.object(documents, "save_document_chunks"),
        patch.object(documents, "update_document_record", return_value={"status": "completed"}),
    ]

    if path == "ingest":
        shared_patches.extend([
            patch.object(documents, "check_ingest_rate_limit"),
            patch.object(documents, "get_authorized_document", return_value=record),
            patch.object(documents, "get_tenant_documents", return_value=[]),
        ])
    else:
        shared_patches.extend([
            patch.object(documents, "get_authorized_document", return_value=record),
            patch.object(documents, "delete_tenant_document_by_id"),
        ])

    with ExitStack() as stack:
        for mocker in shared_patches:
            stack.enter_context(mocker)
        if path == "ingest":
            documents.ingest_document(DocIdRequest(doc_id="doc-1"), auth=AUTH)
        else:
            replacement = UploadFile(filename="replacement.pdf", file=BytesIO(b"replacement"))
            asyncio.run(documents.update_document("doc-1", replacement, auth=AUTH))

    assert ingested["contents"] == EXPECTED_CHUNKS[strategy]
