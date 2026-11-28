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
from unittest.mock import MagicMock, patch

import pytest

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.services.chunker import chunk_pages
from evaluate_rag_harder import CHUNKING_CONFIGS, run_chunking_comparison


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

        with patch("evaluate_rag_harder._load_source_documents_for_chunking", return_value=fake_docs), \
             patch("evaluate_rag_harder.embed_documents", side_effect=lambda texts: [[0.1] * 10 for _ in texts]), \
             patch("evaluate_rag_harder.ingest_chunks", side_effect=lambda chunks, **kw: len(chunks)) as mock_ingest, \
             patch("evaluate_rag_harder.evaluate_single_configuration", return_value=mock_eval_res) as mock_eval, \
             patch("evaluate_rag_harder.get_weaviate_client", return_value=mock_client):
            results = run_chunking_comparison(
                source_tenant_id="prod-tenant-123",
                eval_set=eval_set,
                use_rerank=False,
            )

        assert len(results) == 4
        # Never ingests into production tenant
        for call_obj in mock_ingest.call_args_list:
            assert call_obj.kwargs["tenant_id"] != "prod-tenant-123"
            assert call_obj.kwargs["tenant_id"].startswith("eval-chunk-")
        # Evaluates against isolated test tenants, not production tenant
        for call_obj in mock_eval.call_args_list:
            assert call_obj.kwargs["tenant_id"] != "prod-tenant-123"
        # Cleans up each isolated test tenant
        assert mock_col.tenants.remove.call_count == 4
        assert all("chunk_count" in r and r["chunk_count"] > 0 for r in results)
