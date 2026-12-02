"""Regression tests for Issue #7: Validated source citations in streaming & non-streaming RAG."""

import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.auth import get_current_user
from app.services.rag_service import (
    SYSTEM_PROMPT,
    answer_question,
    extract_validated_citations,
    stream_answer_question,
)


@pytest.fixture(autouse=True)
def clean_dependency_overrides():
    yield
    app.dependency_overrides.clear()


RETRIEVED_CHUNKS = [
    {"source": "Attention is all you need.pdf", "page": 4, "chunk_index": 0, "content": "Scaled dot-product attention uses softmax."},
    {"source": "Attention is all you need.pdf", "page": 5, "chunk_index": 1, "content": "Multi-head attention concatenates heads."},
    {"source": "Attention is all you need.pdf", "page": 6, "chunk_index": 2, "content": "Positional encoding uses sine and cosine."},
    {"source": "images.png", "page": 1, "chunk_index": 0, "content": "Inter-School Debate Competition at Sunrise Public School."},
]


def _mock_pipeline_result(chunks=None):
    selected = chunks if chunks is not None else RETRIEVED_CHUNKS
    return {
        "has_chunks": bool(selected),
        "chunks": selected,
        "reranked": selected,
        "selected_chunks": selected,
        "context": "mock context",
        "prompt": "mock prompt",
        "sources": selected,
    }


def test_system_prompt_requires_document_and_page_citations():
    """SYSTEM_PROMPT must instruct citing supporting document names and page numbers without inventing."""
    lowered = SYSTEM_PROMPT.lower()
    assert "document" in lowered
    assert "page" in lowered
    assert "[document:" in lowered
    assert "do not invent" in lowered


def test_extract_citations_returns_only_cited_chunks_not_all_retrieved():
    """When 4 chunks are retrieved but only 1 is cited, only that 1 validated chunk is returned."""
    answer = "Scaled dot-product attention uses softmax [Document: Attention is all you need.pdf | Page: 4]."
    citations = extract_validated_citations(answer, RETRIEVED_CHUNKS)
    assert len(citations) == 1
    assert citations[0]["source"] == "Attention is all you need.pdf"
    assert citations[0]["page"] == 4


def test_extract_citations_rejects_fabricated_doc_and_page():
    """Fabricated document names and unretrieved page numbers must be rejected."""
    answer = (
        "Claim A [Document: fabricated.pdf | Page: 1]. "
        "Claim B [Document: Attention is all you need.pdf | Page: 99]."
    )
    citations = extract_validated_citations(answer, RETRIEVED_CHUNKS)
    assert citations == []


def test_extract_citations_keeps_valid_and_drops_invalid_in_mixed_answer():
    """Valid citations are preserved while fabricated ones are filtered out."""
    answer = (
        "Valid claim [Document: images.png | Page: 1]. "
        "Fake claim [Document: Attention is all you need.pdf | Page: 99]."
    )
    citations = extract_validated_citations(answer, RETRIEVED_CHUNKS)
    assert len(citations) == 1
    assert citations[0]["source"] == "images.png"
    assert citations[0]["page"] == 1


def test_extract_citations_returns_empty_for_refusal():
    """Refusal / 'I don't know' responses must return no supporting sources."""
    answer = "I don't know based on the provided documents."
    assert extract_validated_citations(answer, RETRIEVED_CHUNKS) == []


def test_extract_citations_missing_citations_returns_empty():
    """Answers without explicit validated citations must return [] rather than falling back to top chunk."""
    answer = "Scaled dot-product attention divides by the square root of dk."
    citations = extract_validated_citations(answer, RETRIEVED_CHUNKS)
    assert citations == []


def test_extract_citations_ignores_incorrect_top_ranked_chunk():
    """When top-ranked chunk #0 is uncited/irrelevant and chunk #1 is cited, only chunk #1 is returned."""
    answer = "Multi-head attention concatenates heads [Document: Attention is all you need.pdf | Page: 5]."
    citations = extract_validated_citations(answer, RETRIEVED_CHUNKS)
    assert len(citations) == 1
    assert citations[0]["source"] == "Attention is all you need.pdf"
    assert citations[0]["page"] == 5


def test_missing_citations_consistent_across_streaming_and_non_streaming():
    """When LLM omits citations, both answer_question and stream_answer_question return sources=[] while keeping retrieved_chunks."""
    mock_resp = MagicMock(text="Answer without any citation markers.")
    stream_chunk = MagicMock(text="Answer without any citation markers.")
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_resp
    mock_client.models.generate_content_stream.return_value = [stream_chunk]

    with patch("app.services.rag_service.get_gemini_client", return_value=mock_client), \
         patch("app.services.rag_service.prepare_rag_pipeline", return_value=_mock_pipeline_result()):
        non_stream = answer_question("What is attention?", tenant_id="t1")
        stream_events = list(stream_answer_question("What is attention?", tenant_id="t1"))

    done = [e for e in stream_events if e["type"] == "done"][0]
    assert non_stream["sources"] == []
    assert done["sources"] == []
    assert len(non_stream["retrieved_chunks"]) == 4


def test_non_streaming_answer_question_distinguishes_sources_from_retrieved():
    """answer_question returns only validated cited sources while keeping retrieved_chunks distinct."""
    mock_resp = MagicMock()
    mock_resp.text = "Debate info [Document: images.png | Page: 1]. Fake [Document: ghost.pdf | Page: 2]."
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_resp

    with patch("app.services.rag_service.get_gemini_client", return_value=mock_client), \
         patch("app.services.rag_service.prepare_rag_pipeline", return_value=_mock_pipeline_result()):
        res = answer_question("When is the debate?", tenant_id="t1")

    assert len(res["sources"]) == 1
    assert res["sources"][0]["source"] == "images.png"
    assert res["sources"][0]["page"] == 1
    assert len(res["retrieved_chunks"]) == 4


def test_streaming_answer_question_emits_validated_sources_in_done_event():
    """stream_answer_question emits validated sources in the final 'done' event."""
    chunk1 = MagicMock(text="Attention uses softmax ")
    chunk2 = MagicMock(text="[Document: Attention is all you need.pdf | Page: 4] ")
    chunk3 = MagicMock(text="and fake [Document: fake.pdf | Page: 12].")

    mock_client = MagicMock()
    mock_client.models.generate_content_stream.return_value = [chunk1, chunk2, chunk3]

    with patch("app.services.rag_service.get_gemini_client", return_value=mock_client), \
         patch("app.services.rag_service.prepare_rag_pipeline", return_value=_mock_pipeline_result()):
        events = list(stream_answer_question("What is attention?", tenant_id="t1"))

    done_events = [e for e in events if e["type"] == "done"]
    assert len(done_events) == 1
    done = done_events[0]
    assert len(done["sources"]) == 1
    assert done["sources"][0]["source"] == "Attention is all you need.pdf"
    assert done["sources"][0]["page"] == 4


def test_ask_and_ask_stream_endpoints_return_validated_sources():
    """End-to-end /ask and /ask-stream HTTP routes return populated validated sources."""
    mock_user = {"uid": "u7", "email": "u7@example.com"}
    mock_record = {
        "uid": "u7",
        "email": "u7@example.com",
        "tenant_id": "t7",
        "permissions": ["READ"],
        "is_active": True,
    }
    app.dependency_overrides[get_current_user] = lambda: mock_user

    mock_resp = MagicMock(text="Multi-head [Document: Attention is all you need.pdf | Page: 5].")
    stream_chunk = MagicMock(text="Multi-head [Document: Attention is all you need.pdf | Page: 5].")
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_resp
    mock_client.models.generate_content_stream.return_value = [stream_chunk]

    with patch("app.dependencies.resolve_authorized_user", return_value=(mock_record, "t7", None)), \
         patch("app.routers.chat.resolve_authorized_user", return_value=(mock_record, "t7", None)), \
         patch("app.services.rag_service.get_gemini_client", return_value=mock_client), \
         patch("app.services.rag_service.prepare_rag_pipeline", return_value=_mock_pipeline_result()):
        with TestClient(app) as client:
            ask_res = client.post("/ask", json={"question": "How does multi-head work?"})
            assert ask_res.status_code == 200
            ask_data = ask_res.json()
            assert len(ask_data["sources"]) == 1
            assert ask_data["sources"][0]["page"] == 5

            stream_res = client.post("/ask-stream", json={"question": "How does multi-head work?"})
            assert stream_res.status_code == 200
            sse_events = [
                json.loads(line[6:])
                for line in stream_res.text.splitlines()
                if line.startswith("data: ")
            ]
            done = [e for e in sse_events if e["type"] == "done"][0]
            assert len(done["sources"]) == 1
            assert done["sources"][0]["source"] == "Attention is all you need.pdf"
            assert done["sources"][0]["page"] == 5
