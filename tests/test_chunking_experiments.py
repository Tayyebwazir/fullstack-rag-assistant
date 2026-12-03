"""
tests/test_chunking_experiments.py

Pytest suite for Feature 3: Chunking Experiments.
Covers:
  - Baseline 500-char fixed chunking preservation
  - Recursive sentence-aware splitting (paragraph, newline, sentence, word boundaries)
  - Overlap handling and validation errors
  - Chunk sizes 800, 1000, 1200 with consistent overlap
  - Isolated Weaviate test tenant creation & cleanup without touching production tenant data
  - Chunking comparison runner metrics & chunk count reporting
"""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.services.chunker import chunk_pages
from app.services.vector_store import get_tenant_documents_summary
from evaluate_rag_harder import CHUNKING_CONFIGS, _load_source_documents_for_chunking, main, run_chunking_comparison


class TestChunkerBaselineAndRecursive:
    def test_fixed_baseline_500_unchanged(self):
        text = "A" * 1100
        pages = [{"page": 1, "text": text}]
        chunks = chunk_pages(pages, chunk_size=500, overlap=100, strategy="fixed")
        assert len(chunks) == 3
        assert len(chunks[0]["content"]) == 500
        assert chunks[0]["page"] == 1

    def test_recursive_respects_sentence_boundaries(self):
        s1 = "First sentence explains scaled dot-product attention clearly."
        s2 = "Second sentence explains multi-head attention and concatenation."
        s3 = "Third sentence explains positional encoding with sine and cosine."
        pages = [{"page": 4, "text": f"{s1} {s2} {s3}"}]

        chunks = chunk_pages(pages, chunk_size=130, overlap=20, strategy="recursive")
        assert len(chunks) >= 2
        assert chunks[0]["content"].endswith(".")
        assert all(len(c["content"]) <= 130 for c in chunks)
        assert all(c["page"] == 4 for c in chunks)

    def test_recursive_handles_paragraphs_and_newlines(self):
        text = "Paragraph one is short.\n\nParagraph two is also concise.\n\nParagraph three concludes."
        pages = [{"page": 2, "text": text}]
        chunks = chunk_pages(pages, chunk_size=55, overlap=10, strategy="recursive")
        assert len(chunks) >= 2
        assert all(len(c["content"]) <= 55 for c in chunks)

    def test_recursive_merges_small_fragments_when_they_fit_without_crossing_pages(self):
        pages = [
            {"page": 1, "text": "A" * 60 + ". tiny."},
            {"page": 2, "text": "Page two stays separate."},
        ]

        chunks = chunk_pages(pages, chunk_size=30, overlap=5, strategy="recursive")

        assert [chunk["page"] for chunk in chunks] == [1, 1, 1, 2]
        assert all(len(chunk["content"]) <= 30 for chunk in chunks)
        for page in pages:
            page_chunks = [chunk["content"] for chunk in chunks if chunk["page"] == page["page"]]
            assert page_chunks[0] + "".join(content[5:] for content in page_chunks[1:]) == page["text"]
            assert all(current[:5] == previous[-5:] for previous, current in zip(page_chunks, page_chunks[1:]))

    @pytest.mark.parametrize(("chunk_size", "overlap"), [(28, 9), (12, 11), (28, 0)])
    def test_recursive_reconstructs_each_page_with_exact_overlap(self, chunk_size, overlap):
        pages = [
            {"page": 4, "text": "A.\n\nSecond sentence here.  Third sentence!\nLast line.\n\nEnd."},
            {"page": 7, "text": "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ\n\nNew page content."},
        ]

        chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=overlap, strategy="recursive")

        assert [chunk["page"] for chunk in chunks] == sorted(chunk["page"] for chunk in chunks)
        for page in pages:
            contents = [chunk["content"] for chunk in chunks if chunk["page"] == page["page"]]
            assert len(contents) > 1
            assert all(0 < len(content) <= chunk_size for content in contents)
            if overlap:
                for previous, current in zip(contents, contents[1:]):
                    assert len(current) > overlap
                    assert current[:overlap] == previous[-overlap:]
            assert contents[0] + "".join(content[overlap:] for content in contents[1:]) == page["text"]

    def test_recursive_sizes_800_1000_1200_reduce_chunk_count_vs_500(self):
        long_text = " ".join(f"Sentence number {i} discusses transformer architecture." for i in range(120))
        pages = [{"page": 1, "text": long_text}]

        c500 = chunk_pages(pages, chunk_size=500, overlap=100, strategy="fixed")
        c800 = chunk_pages(pages, chunk_size=800, overlap=100, strategy="recursive")
        c1000 = chunk_pages(pages, chunk_size=1000, overlap=100, strategy="recursive")
        c1200 = chunk_pages(pages, chunk_size=1200, overlap=100, strategy="recursive")

        assert len(c500) > len(c800) > len(c1000) >= len(c1200)
        assert all(len(c["content"]) <= 800 for c in c800)
        assert all(len(c["content"]) <= 1000 for c in c1000)
        assert all(len(c["content"]) <= 1200 for c in c1200)

    def test_invalid_strategy_and_bounds_raise_value_error(self):
        pages = [{"page": 1, "text": "hello world"}]
        with pytest.raises(ValueError, match="Unsupported chunking strategy"):
            chunk_pages(pages, chunk_size=500, overlap=100, strategy="unknown")
        with pytest.raises(ValueError):
            chunk_pages(pages, chunk_size=0, overlap=0, strategy="recursive")
        with pytest.raises(ValueError):
            chunk_pages(pages, chunk_size=500, overlap=500, strategy="recursive")


def test_chunking_corpus_loads_only_originals_required_by_dataset(tmp_path):
    first = tmp_path / "upload-one.pdf"
    second = tmp_path / "upload-two.png"
    first.touch()
    second.touch()
    records = [
        {"filename": "Paper.pdf", "file_path": str(first)},
        {"filename": "Image.png", "file_path": str(second)},
        {"filename": "Unrelated.pdf", "file_path": None},
    ]
    questions = [
        {"expected_doc": "Paper.pdf"}, {"expected_doc": "Image.png"},
        {"expected_doc": "Paper.pdf"}, {"out_of_scope": True},
    ]
    pages = [[{"page": 3, "text": "Original paper"}], [{"page": 1, "text": "Original image"}]]

    with (
        patch("evaluate_rag_harder.get_tenant_documents", return_value=records) as records_for_tenant,
        patch("evaluate_rag_harder.load_document", side_effect=pages) as load,
        patch("evaluate_rag_harder.get_weaviate_client") as weaviate_client,
    ):
        assert _load_source_documents_for_chunking("source-tenant", questions) == dict(
            zip(("Paper.pdf", "Image.png"), pages, strict=True)
        )

    records_for_tenant.assert_called_once_with("source-tenant")
    assert [call.args[0] for call in load.call_args_list] == [first, second]
    weaviate_client.assert_not_called()


@pytest.mark.parametrize("records", [
    [],
    [{"filename": "Paper.pdf", "file_path": "missing-upload.pdf"}],
])
def test_chunking_corpus_fails_when_an_original_is_unavailable(records):
    with (
        patch("evaluate_rag_harder.get_tenant_documents", return_value=records),
        patch("evaluate_rag_harder.load_document") as load,
        pytest.raises(FileNotFoundError, match=r"Paper\.pdf"),
    ):
        _load_source_documents_for_chunking("source-tenant", [{"expected_doc": "Paper.pdf"}])
    load.assert_not_called()


def test_chunking_corpus_rejects_ambiguous_upload_names():
    duplicate = {"filename": "Paper.pdf", "file_path": "one.pdf"}
    with (
        patch("evaluate_rag_harder.get_tenant_documents", return_value=[duplicate, duplicate]),
        patch("evaluate_rag_harder.load_document") as load,
        pytest.raises(ValueError, match=r"Multiple uploads named 'Paper\.pdf'"),
    ):
        _load_source_documents_for_chunking("source-tenant", [{"expected_doc": "Paper.pdf"}])
    load.assert_not_called()


def test_chunking_cli_does_not_ingest_into_source_tenant():
    with (
        patch("sys.argv", ["evaluate_rag_harder.py", "--compare-chunking", "--tenant", "source-tenant", "--test-tenant", "eval-tenant"]),
        patch("evaluate_rag_harder.resolve_tenant", return_value="source-tenant"),
        patch("evaluate_rag_harder.ensure_document_ingested") as ensure_document,
        patch("evaluate_rag_harder.run_chunking_comparison") as compare,
    ):
        main()

    ensure_document.assert_not_called()
    assert compare.call_args.kwargs["source_tenant_id"] == "source-tenant"
    assert compare.call_args.kwargs["test_tenant_id"] == "eval-tenant"


def test_tenant_document_summary_includes_chunks_beyond_first_thousand():
    client = MagicMock()
    collection = client.collections.get.return_value
    tenant = collection.with_tenant.return_value
    first_page = [SimpleNamespace(properties={"source": "first.pdf"})] * 1000
    tenant.query.fetch_objects.return_value.objects = first_page
    tenant.iterator.return_value = iter(
        first_page
        + [SimpleNamespace(properties={"source": "later.pdf"})]
    )

    with (
        patch("app.services.vector_store.get_weaviate_client", return_value=client),
        patch("app.services.vector_store.ensure_tenant", return_value="source-tenant"),
    ):
        summary = get_tenant_documents_summary("source-tenant")

    assert {entry["source"]: entry["chunk_count"] for entry in summary} == {
        "first.pdf": 1000, "later.pdf": 1,
    }
    tenant.iterator.assert_called_once_with(return_properties=["source"])
    tenant.query.fetch_objects.assert_not_called()


def test_experiment_ingestion_skips_deleting_preexisting_source_objects():
    from app.services import vector_store

    collection = MagicMock()
    with (
        patch.object(vector_store, "get_weaviate_client", return_value=MagicMock()),
        patch.object(vector_store, "ensure_collection", return_value=collection),
        patch.object(vector_store, "ensure_tenant", return_value="authorized-eval"),
        patch.object(vector_store, "Filter") as filter_factory,
    ):
        result = vector_store.ingest_chunks(
            chunks=[{"content": "evaluation text", "page": 1}],
            source="Paper.pdf",
            vectors=[[0.1]],
            tenant_id="authorized-eval",
            doc_id="chunk-exp-current-run-0-0",
            replace_existing_source=False,
        )

    assert result == 1
    filter_factory.by_property.assert_called_once_with("doc_id")
    collection.with_tenant.return_value.data.delete_many.assert_called_once()
    collection.with_tenant.return_value.data.insert.assert_called_once()


class TestChunkingComparisonIsolation:
    def test_chunking_configs_include_baseline_and_experimental_sizes(self):
        assert CHUNKING_CONFIGS == [
            ("fixed", 500, 100),
            ("recursive", 800, 100),
            ("recursive", 1000, 100),
            ("recursive", 1200, 100),
        ]

    def test_run_chunking_comparison_uses_isolated_tenants_and_cleans_up(self):
        fake_docs = {
            "Attention is all you need.pdf": [{"page": 4, "text": "Attention softmax d_k " * 40}],
        }
        eval_set = [{
            "id": 1,
            "type": "exact_term",
            "question": "What is Attention?",
            "expected_doc": "Attention is all you need.pdf",
            "expected_pages": [4],
            "required_keywords": ["softmax"],
            "out_of_scope": False,
        }]

        mock_col = MagicMock()
        mock_client = MagicMock()
        mock_client.collections.exists.return_value = True
        mock_client.collections.get.return_value = mock_col

        mock_eval_res = {
            "hit_at_1": 100.0,
            "hit_at_4": 100.0,
            "mrr": 1.0,
            "rejection_rate": 100.0,
            "complete_evidence_rate": None,
            "avg_latency_ms": 120.0,
            "failed_questions": [],
        }

        with patch("evaluate_rag_harder._load_source_documents_for_chunking", return_value=fake_docs) as load_originals, \
             patch("evaluate_rag_harder.chunk_pages", wraps=chunk_pages) as chunk_originals, \
             patch("evaluate_rag_harder.embed_documents", side_effect=lambda texts: [[0.1] * 10 for _ in texts]), \
             patch("evaluate_rag_harder.ingest_chunks", side_effect=lambda chunks, **kw: len(chunks)) as mock_ingest, \
             patch("evaluate_rag_harder.evaluate_single_configuration", return_value=mock_eval_res) as mock_eval, \
             patch("evaluate_rag_harder.get_weaviate_tenants", return_value=["prod-tenant-123", "arbitrary-empty-tenant"]), \
             patch("evaluate_rag_harder.get_tenant_documents_summary", return_value=[] ) as tenant_summary, \
             patch("app.services.vector_store.delete_tenant_document") as delete_by_source, \
             patch("evaluate_rag_harder.get_weaviate_client", return_value=mock_client):
            results = run_chunking_comparison(
                source_tenant_id="prod-tenant-123",
                eval_set=eval_set,
                use_rerank=False,
            )

        assert len(results) == 4
        load_originals.assert_called_once_with("prod-tenant-123", eval_set)
        assert len(chunk_originals.call_args_list) == 4
        assert all(call.args[0] == fake_docs["Attention is all you need.pdf"] for call in chunk_originals.call_args_list)
        # Never ingests into production tenant
        for call_obj in mock_ingest.call_args_list:
            assert call_obj.kwargs["tenant_id"] != "prod-tenant-123"
            assert call_obj.kwargs["tenant_id"].startswith("eval-chunk-")
            assert call_obj.kwargs["tenant_id"] != "arbitrary-empty-tenant"
            assert call_obj.kwargs["replace_existing_source"] is False
            assert call_obj.kwargs["doc_id"].startswith("chunk-exp-")
        # Evaluates against isolated test tenants, not production tenant
        for call_obj in mock_eval.call_args_list:
            assert call_obj.kwargs["tenant_id"] != "prod-tenant-123"
        # Cleans up each isolated test tenant
        assert mock_col.tenants.remove.call_count == 4
        tenant_summary.assert_not_called()
        delete_by_source.assert_not_called()
        assert all("chunk_count" in r and r["chunk_count"] > 0 for r in results)


def test_chunking_comparison_rejects_source_tenant_as_evaluation_tenant():
    with (
        patch("evaluate_rag_harder._load_source_documents_for_chunking", return_value={"Paper.pdf": [{"page": 1, "text": "text"}]}),
        patch("evaluate_rag_harder.get_weaviate_client") as client,
        pytest.raises(ValueError, match="must be different from the source tenant"),
    ):
        run_chunking_comparison("source-tenant", [], test_tenant_id="source-tenant")
    client.assert_not_called()


def test_chunking_comparison_rejects_nonempty_explicit_evaluation_tenant():
    mock_client = MagicMock()
    mock_client.collections.exists.return_value = True
    with (
        patch("evaluate_rag_harder._load_source_documents_for_chunking", return_value={"Paper.pdf": [{"page": 1, "text": "text"}]}),
        patch("evaluate_rag_harder.get_weaviate_tenants", return_value=["source-tenant", "authorized-eval"]),
        patch("evaluate_rag_harder.get_user_tenant_ids", return_value=set()),
        patch("evaluate_rag_harder.get_tenant_documents", return_value=[]),
        patch("evaluate_rag_harder.get_tenant_documents_summary", return_value=[{"source": "existing-user.pdf"}]),
        patch("evaluate_rag_harder.get_weaviate_client", return_value=mock_client),
        patch("evaluate_rag_harder.ingest_chunks") as ingest,
        pytest.raises(ValueError, match="must be empty"),
    ):
        run_chunking_comparison("source-tenant", [], test_tenant_id="authorized-eval")
    ingest.assert_not_called()
    mock_client.collections.get.return_value.tenants.create.assert_not_called()


def test_chunking_comparison_does_not_fallback_when_sandbox_is_full():
    mock_client = MagicMock()
    mock_client.collections.exists.return_value = True
    mock_collection = mock_client.collections.get.return_value
    mock_collection.tenants.create.side_effect = Exception("USAGE_LIMIT_EXCEEDED tenant limit reached")
    with (
        patch("evaluate_rag_harder._load_source_documents_for_chunking", return_value={"Paper.pdf": [{"page": 1, "text": "text"}]}),
        patch("evaluate_rag_harder.get_weaviate_tenants", return_value=["source-tenant", "arbitrary-empty-tenant"]),
        patch("evaluate_rag_harder.get_tenant_documents_summary", return_value=[]) as tenant_summary,
        patch("evaluate_rag_harder.get_weaviate_client", return_value=mock_client),
        patch("evaluate_rag_harder.ingest_chunks") as ingest,
        pytest.raises(RuntimeError, match="No safe evaluation tenant is available.*--test-tenant"),
    ):
        run_chunking_comparison("source-tenant", [])
    ingest.assert_not_called()
    tenant_summary.assert_not_called()
    mock_collection.tenants.remove.assert_not_called()


def test_new_dedicated_tenant_is_cleaned_up_after_evaluation_exception():
    mock_client = MagicMock()
    mock_client.collections.exists.return_value = True
    with (
        patch("evaluate_rag_harder._load_source_documents_for_chunking", return_value={"Paper.pdf": [{"page": 1, "text": "text"}]}),
        patch("evaluate_rag_harder.get_weaviate_tenants", return_value=["source-tenant", "arbitrary-empty-tenant"]),
        patch("evaluate_rag_harder.get_weaviate_client", return_value=mock_client),
        patch("evaluate_rag_harder.embed_documents", return_value=[[0.1]]),
        patch("evaluate_rag_harder.ingest_chunks", return_value=1) as ingest,
        patch("evaluate_rag_harder.evaluate_single_configuration", side_effect=RuntimeError("evaluation failed")),
        patch("app.services.vector_store.delete_tenant_document_by_id") as delete_by_id,
        patch("app.services.vector_store.delete_tenant_document") as delete_by_source,
        pytest.raises(RuntimeError, match="evaluation failed"),
    ):
        run_chunking_comparison("source-tenant", [], use_rerank=False)

    created_tenant = mock_client.collections.get.return_value.tenants.create.call_args.args[0][0].name
    assert created_tenant.startswith("eval-chunk-")
    mock_client.collections.get.return_value.tenants.remove.assert_called_once_with([created_tenant])
    assert ingest.call_args.kwargs["tenant_id"] == created_tenant
    delete_by_id.assert_called_once_with(ingest.call_args.kwargs["doc_id"], created_tenant)
    delete_by_source.assert_not_called()


def test_explicit_evaluation_tenant_cleanup_deletes_only_run_objects_after_error():
    mock_client = MagicMock()
    mock_client.collections.exists.return_value = True
    with (
        patch("evaluate_rag_harder._load_source_documents_for_chunking", return_value={"Paper.pdf": [{"page": 1, "text": "text"}]}),
        patch("evaluate_rag_harder.get_weaviate_tenants", return_value=["source-tenant", "authorized-eval"]),
        patch("evaluate_rag_harder.get_user_tenant_ids", return_value=set()),
        patch("evaluate_rag_harder.get_tenant_documents", return_value=[]),
        patch("evaluate_rag_harder.get_tenant_documents_summary", return_value=[]),
        patch("evaluate_rag_harder.get_weaviate_client", return_value=mock_client),
        patch("evaluate_rag_harder.embed_documents", return_value=[[0.1]]),
        patch("evaluate_rag_harder.ingest_chunks", return_value=1) as ingest,
        patch("evaluate_rag_harder.evaluate_single_configuration", side_effect=RuntimeError("evaluation failed")) as evaluate,
        patch("app.services.vector_store.delete_tenant_document_by_id") as delete_by_id,
        patch("app.services.vector_store.delete_tenant_document") as delete_by_source,
        pytest.raises(RuntimeError, match="evaluation failed"),
    ):
        run_chunking_comparison(
            "source-tenant", [], test_tenant_id="authorized-eval", use_rerank=False,
        )

    ingest_args = ingest.call_args.kwargs
    assert ingest_args["tenant_id"] == "authorized-eval"
    assert ingest_args["replace_existing_source"] is False
    assert ingest_args["doc_id"].startswith("chunk-exp-")
    delete_by_id.assert_called_once_with(ingest_args["doc_id"], "authorized-eval")
    delete_by_source.assert_not_called()
    mock_client.collections.get.return_value.tenants.remove.assert_not_called()
    assert evaluate.call_args.kwargs["doc_ids"] == [ingest_args["doc_id"]]


def test_explicit_real_user_tenant_is_rejected_without_ingestion_or_cleanup():
    mock_client = MagicMock()
    mock_client.collections.exists.return_value = True
    mock_result = {
        "hit_at_1": 0.0,
        "hit_at_4": 0.0,
        "mrr": 0.0,
        "rejection_rate": 100.0,
        "complete_evidence_rate": None,
        "avg_latency_ms": 1.0,
        "failed_questions": [],
    }
    with (
        patch("evaluate_rag_harder._load_source_documents_for_chunking", return_value={"Paper.pdf": [{"page": 1, "text": "text"}]}),
        patch("evaluate_rag_harder.get_weaviate_tenants", return_value=["source-tenant", "real-user-tenant"]),
        patch("evaluate_rag_harder.get_user_tenant_ids", return_value={"real-user-tenant"}, create=True),
        patch("evaluate_rag_harder.get_tenant_documents_summary", return_value=[]),
        patch("evaluate_rag_harder.get_tenant_documents", return_value=[]),
        patch("evaluate_rag_harder.get_weaviate_client", return_value=mock_client),
        patch("evaluate_rag_harder.embed_documents", return_value=[[0.1]]),
        patch("evaluate_rag_harder.ingest_chunks", return_value=1) as ingest,
        patch("evaluate_rag_harder.evaluate_single_configuration", return_value=mock_result) as evaluate,
        patch("app.services.vector_store.delete_tenant_document_by_id") as delete_by_id,
        pytest.raises(ValueError, match="belongs to a real user"),
    ):
        run_chunking_comparison("source-tenant", [], test_tenant_id="real-user-tenant")
    ingest.assert_not_called()
    evaluate.assert_not_called()
    delete_by_id.assert_not_called()


def test_explicit_tenant_with_uploaded_user_documents_is_rejected_before_weaviate_access():
    with (
        patch("evaluate_rag_harder._load_source_documents_for_chunking", return_value={"Paper.pdf": [{"page": 1, "text": "text"}]}),
        patch("evaluate_rag_harder.get_user_tenant_ids", return_value=set()),
        patch("evaluate_rag_harder.get_tenant_documents", return_value=[{"doc_id": "existing-user-doc"}]),
        patch("evaluate_rag_harder.get_weaviate_client") as client,
        pytest.raises(ValueError, match="has uploaded document records"),
    ):
        run_chunking_comparison("source-tenant", [], test_tenant_id="explicit-eval")
    client.assert_not_called()


def test_partial_ingestion_failure_cleans_only_experiment_doc_ids():
    mock_client = MagicMock()
    mock_client.collections.exists.return_value = True
    with (
        patch("evaluate_rag_harder._load_source_documents_for_chunking", return_value={
            "Paper.pdf": [{"page": 1, "text": "paper text"}],
            "Notes.pdf": [{"page": 2, "text": "notes text"}],
        }),
        patch("evaluate_rag_harder.get_weaviate_tenants", return_value=["source-tenant", "authorized-eval"]),
        patch("evaluate_rag_harder.get_user_tenant_ids", return_value=set(), create=True),
        patch("evaluate_rag_harder.get_tenant_documents", return_value=[]),
        patch("evaluate_rag_harder.get_tenant_documents_summary", return_value=[]),
        patch("evaluate_rag_harder.get_weaviate_client", return_value=mock_client),
        patch("evaluate_rag_harder.embed_documents", return_value=[[0.1]]),
        patch("evaluate_rag_harder.ingest_chunks", side_effect=[1, RuntimeError("partial insert failed")]) as ingest,
        patch("app.services.vector_store.delete_tenant_document_by_id") as delete_by_id,
        patch("app.services.vector_store.delete_tenant_document") as delete_by_source,
        pytest.raises(RuntimeError, match="partial insert failed"),
    ):
        run_chunking_comparison("source-tenant", [], test_tenant_id="authorized-eval", use_rerank=False)

    attempted_ids = [call.kwargs["doc_id"] for call in ingest.call_args_list]
    assert len(attempted_ids) == 2
    assert all(doc_id.startswith("chunk-exp-") for doc_id in attempted_ids)
    assert [call.args for call in delete_by_id.call_args_list] == [
        (attempted_ids[0], "authorized-eval"), (attempted_ids[1], "authorized-eval"),
    ]
    delete_by_source.assert_not_called()
    mock_client.collections.get.return_value.tenants.remove.assert_not_called()


def test_user_tenant_lookup_combines_local_and_firestore_assignments():
    from app.services import firebase_db

    local_users = {"local-user": {"tenant_id": "local-user-tenant"}}
    firestore_users = [
        SimpleNamespace(to_dict=lambda: {"tenant_id": "firestore-user-tenant"}),
        SimpleNamespace(to_dict=lambda: {"email": "no-tenant@example.com"}),
    ]
    firestore = MagicMock()
    firestore.collection.return_value.stream.return_value = firestore_users
    with (
        patch.object(firebase_db, "_load_local_users", return_value=local_users),
        patch.object(firebase_db, "FIREBASE_PROJECT_ID", "offline-test-project"),
        patch.object(firebase_db, "_get_firestore_client", return_value=firestore),
    ):
        assert firebase_db.get_user_tenant_ids() == {"local-user-tenant", "firestore-user-tenant"}


def test_user_tenant_lookup_fails_closed_when_firestore_cannot_be_checked():
    from app.services import firebase_db

    with (
        patch.object(firebase_db, "_load_local_users", return_value={}),
        patch.object(firebase_db, "FIREBASE_PROJECT_ID", "offline-test-project"),
        patch.object(firebase_db, "_get_firestore_client", return_value=None),
        pytest.raises(RuntimeError, match="Could not verify user tenant ownership"),
    ):
        firebase_db.get_user_tenant_ids()
