"""
tests/test_chat_memory_rewriting.py

Pytest suite for Feature 4: Chat Memory and Query Rewriting.
Covers:
  - Configurable sliding window (default 6 messages)
  - Strict isolation by (user_id, tenant_id, conversation_id)
  - Standalone preservation and context-dependent query rewriting via Gemini
  - Safe fallback on missing history, disabled rewriting, or Gemini errors
  - Rewritten query propagation to embed_query, hybrid BM25 query_text, and Cohere rerank_chunks
  - /ask and /ask-stream end-to-end integration with memory & tenant isolation
"""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.config import CHAT_MEMORY_WINDOW
from app.main import app
from app.services.auth import get_current_user
from app.services.chat_memory import ChatMemoryStore, chat_memory_store, rewrite_query_with_history
from app.services.rag_service import prepare_rag_pipeline


@pytest.fixture(autouse=True)
def clean_state():
    chat_memory_store.clear_all()
    yield
    chat_memory_store.clear_all()
    app.dependency_overrides.clear()


class TestChatMemoryStore:
    def test_default_window_is_6_messages(self):
        assert CHAT_MEMORY_WINDOW == 6
        store = ChatMemoryStore()
        for i in range(5):  # 5 turns = 10 messages
            store.append_turn("u1", "t1", "c1", f"Q{i}", f"A{i}")
        hist = store.get_history("u1", "t1", "c1")
        assert len(hist) == 6
        assert [m["content"] for m in hist] == ["Q2", "A2", "Q3", "A3", "Q4", "A4"]

    def test_isolation_across_user_tenant_and_conversation(self):
        store = ChatMemoryStore(window_size=6)
        store.append_turn("user-1", "tenant-a", "conv-1", "User1 TenantA Conv1", "Ans1")
        store.append_turn("user-2", "tenant-a", "conv-1", "User2 TenantA Conv1", "Ans2")
        store.append_turn("user-1", "tenant-b", "conv-1", "User1 TenantB Conv1", "Ans3")
        store.append_turn("user-1", "tenant-a", "conv-2", "User1 TenantA Conv2", "Ans4")

        assert store.get_history("user-1", "tenant-a", "conv-1")[0]["content"] == "User1 TenantA Conv1"
        assert store.get_history("user-2", "tenant-a", "conv-1")[0]["content"] == "User2 TenantA Conv1"
        assert store.get_history("user-1", "tenant-b", "conv-1")[0]["content"] == "User1 TenantB Conv1"
        assert store.get_history("user-1", "tenant-a", "conv-2")[0]["content"] == "User1 TenantA Conv2"

    def test_missing_user_or_tenant_fails_closed(self):
        store = ChatMemoryStore(window_size=6)
        store.append_turn("", "tenant-a", "conv-1", "Q", "A")
        store.append_turn("user-1", "", "conv-1", "Q", "A")
        assert store.get_history("", "tenant-a", "conv-1") == []
        assert store.get_history("user-1", "", "conv-1") == []

    def test_missing_or_blank_conversation_id_does_not_fallback_to_default(self):
        store = ChatMemoryStore(window_size=6)
        store.append_turn("user-1", "tenant-a", None, "Secret Q1", "Secret A1")
        store.append_turn("user-1", "tenant-a", "", "Secret Q2", "Secret A2")
        store.append_turn("user-1", "tenant-a", "   ", "Secret Q3", "Secret A3")
        assert store.get_history("user-1", "tenant-a", None) == []
        assert store.get_history("user-1", "tenant-a", "") == []
        assert store.get_history("user-1", "tenant-a", "default") == []


class TestQueryRewriting:
    def test_missing_history_skips_gemini_and_returns_original(self):
        with patch("app.services.chat_memory.get_gemini_client") as mock_client:
            res = rewrite_query_with_history("What is Scaled Dot-Product Attention?", history=[])
        assert res == "What is Scaled Dot-Product Attention?"
        mock_client.assert_not_called()

    def test_disabled_rewriting_returns_original(self):
        hist = [{"role": "user", "content": "Tell me about the Transformer."}]
        with patch("app.services.chat_memory.get_gemini_client") as mock_client:
            res = rewrite_query_with_history("What hardware did it use?", history=hist, enabled=False)
        assert res == "What hardware did it use?"
        mock_client.assert_not_called()

    def test_followup_rewritten_into_standalone_question(self):
        hist = [
            {"role": "user", "content": "What hardware did the base Transformer model use?"},
            {"role": "assistant", "content": "It was trained on 8 NVIDIA P100 GPUs for 100,000 steps."},
        ]
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(
            text="What optimizer and warmup steps schedule did the base Transformer model use?"
        )
        with patch("app.services.chat_memory.get_gemini_client", return_value=mock_client):
            res = rewrite_query_with_history("What optimizer and warmup steps did it use?", history=hist, enabled=True)
        assert res == "What optimizer and warmup steps schedule did the base Transformer model use?"
        mock_client.models.generate_content.assert_called_once()

    def test_rewriting_failure_falls_back_safely(self):
        hist = [{"role": "user", "content": "Previous question"}]
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = RuntimeError("API timeout")
        with patch("app.services.chat_memory.get_gemini_client", return_value=mock_client):
            res = rewrite_query_with_history("What about its BLEU score?", history=hist, enabled=True)
        assert res == "What about its BLEU score?"

    def test_rewritten_query_used_for_embedding_bm25_and_reranking(self):
        hist = [{"role": "user", "content": "Explain Multi-Head Attention."}]
        mock_chunks = [{
            "source": "Attention is all you need.pdf",
            "page": 4,
            "chunk_index": 1,
            "content": "MultiHead(Q, K, V) = Concat(head_1, ..., head_h)W",
        }]
        with patch("app.services.rag_service.rewrite_query_with_history", return_value="How many heads does Multi-Head Attention use in the base Transformer?"), \
             patch("app.services.rag_service.embed_query", return_value=[0.1] * 3072) as mock_embed, \
             patch("app.services.rag_service.search_chunks", return_value=mock_chunks) as mock_search, \
             patch("app.services.rag_service.rerank_chunks", return_value=mock_chunks) as mock_rerank:
            res = prepare_rag_pipeline(
                question="How many heads does it use?",
                tenant_id="tenant-a",
                use_rerank=True,
                search_mode="hybrid",
                alpha=0.50,
                chat_history=hist,
                enable_query_rewrite=True,
            )

        expected_q = "How many heads does Multi-Head Attention use in the base Transformer?"
        mock_embed.assert_called_once_with(expected_q)
        assert mock_search.call_args.kwargs["query_text"] == expected_q
        assert mock_rerank.call_args.kwargs["question"] == expected_q
        assert res["effective_query"] == expected_q
        assert res["rewritten"] is True


class TestChatRoutesMemoryIntegration:
    def test_ask_persists_memory_and_rewrites_followup(self):
        mock_user = {"uid": "user_mem", "email": "mem@example.com"}
        mock_record = {
            "uid": "user_mem",
            "email": "mem@example.com",
            "tenant_id": "tenant_mem",
            "permissions": ["READ", "WRITE"],
            "is_active": True,
        }
        app.dependency_overrides[get_current_user] = lambda: mock_user

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            SimpleNamespace(text="Scaled Dot-Product Attention divides by sqrt(d_k)."),
            SimpleNamespace(text="What is the scaling factor used in Scaled Dot-Product Attention?"),
            SimpleNamespace(text="The scaling factor is 1 / sqrt(d_k)."),
        ]
        mock_chunks = [{
            "source": "Attention is all you need.pdf",
            "page": 4,
            "chunk_index": 0,
            "content": "Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V",
        }]

        with patch("app.dependencies.resolve_authorized_user", return_value=(mock_record, "tenant_mem", None)), \
             patch("app.routers.chat.resolve_authorized_user", return_value=(mock_record, "tenant_mem", None)), \
             patch("app.services.rag_service.embed_query", return_value=[0.1] * 3072) as mock_embed, \
             patch("app.services.rag_service.search_chunks", return_value=mock_chunks), \
             patch("app.services.rag_service.rerank_chunks", return_value=mock_chunks), \
             patch("app.services.rag_service.get_gemini_client", return_value=mock_client), \
             patch("app.services.chat_memory.get_gemini_client", return_value=mock_client):
            with TestClient(app) as client:
                r1 = client.post("/ask", json={"question": "What is Scaled Dot-Product Attention?", "conversation_id": "c1"})
                assert r1.status_code == 200
                r2 = client.post("/ask", json={"question": "What is its scaling factor?", "conversation_id": "c1"})
                assert r2.status_code == 200

        assert mock_embed.call_args_list[1].args[0] == "What is the scaling factor used in Scaled Dot-Product Attention?"
        hist = chat_memory_store.get_history("user_mem", "tenant_mem", "c1")
        assert len(hist) == 4

    def test_ask_stream_persists_memory_and_rewrites_followup(self):
        mock_user = {"uid": "user_stream_mem", "email": "smem@example.com"}
        mock_record = {
            "uid": "user_stream_mem",
            "email": "smem@example.com",
            "tenant_id": "tenant_smem",
            "permissions": ["READ", "WRITE"],
            "is_active": True,
        }
        app.dependency_overrides[get_current_user] = lambda: mock_user

        mock_client = MagicMock()
        mock_client.models.generate_content_stream.side_effect = [
            [SimpleNamespace(text="Trained on 8 P100 GPUs.")],
            [SimpleNamespace(text="It trained for 100,000 steps.")],
        ]
        mock_client.models.generate_content.return_value = SimpleNamespace(
            text="How many steps was the base Transformer model trained for?"
        )
        mock_chunks = [{
            "source": "Attention is all you need.pdf",
            "page": 7,
            "chunk_index": 0,
            "content": "We trained on 8 P100 GPUs for 100,000 steps.",
        }]

        with patch("app.dependencies.resolve_authorized_user", return_value=(mock_record, "tenant_smem", None)), \
             patch("app.routers.chat.resolve_authorized_user", return_value=(mock_record, "tenant_smem", None)), \
             patch("app.services.rag_service.embed_query", return_value=[0.1] * 3072) as mock_embed, \
             patch("app.services.rag_service.search_chunks", return_value=mock_chunks), \
             patch("app.services.rag_service.rerank_chunks", return_value=mock_chunks), \
             patch("app.services.rag_service.get_gemini_client", return_value=mock_client), \
             patch("app.services.chat_memory.get_gemini_client", return_value=mock_client):
            with TestClient(app) as client:
                r1 = client.post("/ask-stream", json={"question": "What hardware did the base Transformer use?", "conversation_id": "s1"})
                assert r1.status_code == 200
                r2 = client.post("/ask-stream", json={"question": "For how many steps?", "conversation_id": "s1"})
                assert r2.status_code == 200

        assert mock_embed.call_args_list[1].args[0] == "How many steps was the base Transformer model trained for?"
        hist = chat_memory_store.get_history("user_stream_mem", "tenant_smem", "s1")
        assert len(hist) == 4

    def test_switching_conversations_does_not_mix_history_or_rewriting(self):
        """Switching between conv-A and conv-B must keep history and rewrite prompts strictly isolated."""
        mock_user = {"uid": "user_switch", "email": "switch@example.com"}
        mock_record = {
            "uid": "user_switch",
            "email": "switch@example.com",
            "tenant_id": "tenant_switch",
            "permissions": ["READ", "WRITE"],
            "is_active": True,
        }
        app.dependency_overrides[get_current_user] = lambda: mock_user

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(text="Answer")
        mock_chunks = [{
            "source": "Attention is all you need.pdf",
            "page": 4,
            "chunk_index": 0,
            "content": "Attention content",
        }]

        with patch("app.dependencies.resolve_authorized_user", return_value=(mock_record, "tenant_switch", None)), \
             patch("app.routers.chat.resolve_authorized_user", return_value=(mock_record, "tenant_switch", None)), \
             patch("app.services.rag_service.embed_query", return_value=[0.1] * 3072), \
             patch("app.services.rag_service.search_chunks", return_value=mock_chunks), \
             patch("app.services.rag_service.rerank_chunks", return_value=mock_chunks), \
             patch("app.services.rag_service.get_gemini_client", return_value=mock_client), \
             patch("app.services.rag_service.rewrite_query_with_history", side_effect=lambda q, h, **kw: q) as mock_rewrite:
            with TestClient(app) as client:
                # 1. Start conv-A
                assert client.post("/ask", json={"question": "Topic Alpha question", "conversation_id": "conv-A"}).status_code == 200
                # 2. Switch to conv-B
                assert client.post("/ask", json={"question": "Topic Beta question", "conversation_id": "conv-B"}).status_code == 200
                # 3. Switch back to conv-A follow-up
                assert client.post("/ask", json={"question": "Followup in A", "conversation_id": "conv-A"}).status_code == 200
                # 4. Request without conversation_id must NOT fall back to a shared 'default' bucket
                assert client.post("/ask", json={"question": "Stateless question"}).status_code == 200
                assert client.post("/ask", json={"question": "Stateless followup"}).status_code == 200

        # conv-B had no prior history -> rewrite not called; conv-A followup got ONLY conv-A history
        assert mock_rewrite.call_count == 1
        passed_history = mock_rewrite.call_args_list[0].args[1]
        assert len(passed_history) == 2
        assert passed_history[0]["content"] == "Topic Alpha question"
        assert all("Beta" not in m["content"] for m in passed_history)
        assert chat_memory_store.get_history("user_switch", "tenant_switch", "default") == []
