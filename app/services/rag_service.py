import time
import uuid

from app.config import (
    CHAT_MEMORY_WINDOW,
    DISTANCE_THRESHOLD,
    ENABLE_QUERY_REWRITING,
    GENERATION_MODEL,
    HYBRID_ALPHA,
    HYBRID_SCORE_THRESHOLD,
    RERANK_TOP_K,
    RETRIEVAL_TOP_K,
    SEARCH_MODE,
)
from app.services.chat_memory import chat_memory_store, rewrite_query_with_history
from app.services.embeddings import embed_query
from app.services.feedback_log import log_rag_interaction
from app.services.vector_store import search_chunks
from app.services.intent import is_conversational_or_greeting
from app.services.reranker import rerank_chunks
from app.services.gemini_client import get_gemini_client

SYSTEM_PROMPT = """You are a helpful student AI assistant.

Rules:
1. Answer questions ONLY using the provided context.
2. Do not use outside knowledge.
3. If the context does not contain the answer, say: "I don't know based on the provided documents."
4. Write a clean, direct answer without inline document names or page numbers (sources are already listed separately below).
5. Do not invent information or citations.
"""


def get_greeting_prompt(question: str) -> str:
    """Shared greeting prompt for both standard and streaming responses."""
    return f"""You are a helpful and polite document assistant.
Respond naturally, politely and concisely to the following greeting or general question:
"{question}"
Remind the user briefly that they can ask questions about their uploaded PDF documents."""


def prepare_rag_pipeline(
    question: str,
    tenant_id: str,
    source_filter: str | None = None,
    use_rerank: bool = True,
    top_k: int = RERANK_TOP_K,
    distance_threshold: float = DISTANCE_THRESHOLD,
    search_mode: str = SEARCH_MODE,
    alpha: float = HYBRID_ALPHA,
    hybrid_score_threshold: float = HYBRID_SCORE_THRESHOLD,
    chat_history: list[dict[str, str]] | None = None,
    enable_query_rewrite: bool = ENABLE_QUERY_REWRITING,
) -> dict:
    """Shared RAG pipeline executing optional query rewriting, embedding, retrieval (20 chunks),
    distance/hybrid filtering, optional Cohere reranking (top 4 chunks), context building, and prompt formatting.
    Used by /ask, /ask-stream, and evaluation workflows.
    """
    effective_query = (
        rewrite_query_with_history(question, chat_history, enabled=enable_query_rewrite)
        if chat_history
        else question
    )
    query_vector = embed_query(effective_query)
    if (search_mode or "vector").strip().lower() == "hybrid":
        chunks = search_chunks(
            query_vector=query_vector,
            tenant_id=tenant_id,
            source_filter=source_filter,
            limit=RETRIEVAL_TOP_K,
            distance_threshold=distance_threshold,
            query_text=effective_query,
            search_mode="hybrid",
            alpha=alpha,
            hybrid_score_threshold=hybrid_score_threshold,
        )
    else:
        chunks = search_chunks(
            query_vector=query_vector,
            tenant_id=tenant_id,
            source_filter=source_filter,
            limit=RETRIEVAL_TOP_K,
            distance_threshold=distance_threshold,
        )
    if not chunks:
        return {
            "has_chunks": False,
            "chunks": [],
            "reranked": [],
            "selected_chunks": [],
            "context": "",
            "prompt": "",
            "sources": [],
            "effective_query": effective_query,
            "rewritten": effective_query != question,
        }

    reranked = []
    if use_rerank:
        reranked = rerank_chunks(
            question=effective_query,
            chunks=chunks,
            top_k=top_k,
        )
    selected_chunks = reranked if reranked else chunks[:top_k]

    context_parts = [
        f"[Document: {chunk.get('source', 'Unknown')} | Page: {chunk.get('page', 'N/A')}]\n{chunk.get('content', '').strip()}"
        for chunk in selected_chunks
    ]
    context = "\n\n---\n\n".join(context_parts)
    prompt = f"""{SYSTEM_PROMPT}

Context:
{context}

Question:
{effective_query}
"""
    sources = [
        {
            "source": chunk["source"],
            "page": chunk["page"],
            "chunk_index": chunk["chunk_index"],
            "content": chunk["content"],
        }
        for chunk in selected_chunks
    ]

    return {
        "has_chunks": True,
        "chunks": chunks,
        "reranked": reranked,
        "selected_chunks": selected_chunks,
        "context": context,
        "prompt": prompt,
        "sources": sources,
        "effective_query": effective_query,
        "rewritten": effective_query != question,
    }


def _resolve_history(
    user_id: str | None,
    tenant_id: str,
    conversation_id: str | None,
    chat_history: list[dict[str, str]] | None,
) -> list[dict[str, str]]:
    if chat_history is not None:
        return chat_history[-CHAT_MEMORY_WINDOW:]
    if user_id:
        return chat_memory_store.get_history(user_id=user_id, tenant_id=tenant_id, conversation_id=conversation_id)
    return []


def answer_question(
    question: str,
    tenant_id: str,
    source_filter: str | None = None,
    user_id: str | None = None,
    conversation_id: str | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> dict:
    """Answers a question using the shared RAG pipeline, short-term memory, and shared Gemini client."""
    t0 = time.perf_counter()
    answer_id = str(uuid.uuid4())
    client = get_gemini_client()

    if is_conversational_or_greeting(question):
        greeting_prompt = get_greeting_prompt(question)
        resp = client.models.generate_content(
            model=GENERATION_MODEL,
            contents=greeting_prompt,
        )
        answer_text = resp.text or "Hello! How can I assist you with your documents today?"
        if user_id:
            chat_memory_store.append_turn(user_id, tenant_id, conversation_id, question, answer_text)
        log_rag_interaction(
            answer_id=answer_id,
            endpoint="/ask",
            uid=user_id,
            tenant_id=tenant_id,
            original_query=question,
            rewritten_query=question,
            selected_chunks=[],
            latency_ms=(time.perf_counter() - t0) * 1000,
            has_chunks=False,
        )
        return {
            "answer_id": answer_id,
            "answer": answer_text,
            "sources": [],
        }

    history = _resolve_history(user_id, tenant_id, conversation_id, chat_history)
    pipeline_result = prepare_rag_pipeline(
        question=question,
        tenant_id=tenant_id,
        source_filter=source_filter,
        chat_history=history,
    )
    if not pipeline_result["has_chunks"]:
        fallback_answer = "I could not find relevant information in the ingested document."
        if user_id:
            chat_memory_store.append_turn(user_id, tenant_id, conversation_id, question, fallback_answer)
        log_rag_interaction(
            answer_id=answer_id,
            endpoint="/ask",
            uid=user_id,
            tenant_id=tenant_id,
            original_query=question,
            rewritten_query=pipeline_result.get("effective_query", question),
            selected_chunks=[],
            latency_ms=(time.perf_counter() - t0) * 1000,
            has_chunks=False,
        )
        return {
            "answer_id": answer_id,
            "answer": fallback_answer,
            "sources": [],
        }

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=pipeline_result["prompt"],
    )
    answer_text = response.text or "No answer generated"
    if user_id:
        chat_memory_store.append_turn(user_id, tenant_id, conversation_id, question, answer_text)
    log_rag_interaction(
        answer_id=answer_id,
        endpoint="/ask",
        uid=user_id,
        tenant_id=tenant_id,
        original_query=question,
        rewritten_query=pipeline_result.get("effective_query", question),
        selected_chunks=pipeline_result["selected_chunks"],
        latency_ms=(time.perf_counter() - t0) * 1000,
        has_chunks=True,
    )
    return {
        "answer_id": answer_id,
        "answer": answer_text,
        "sources": pipeline_result["sources"],
    }


def stream_answer_question(
    question: str,
    tenant_id: str,
    source_filter: str | None = None,
    user_id: str | None = None,
    conversation_id: str | None = None,
    chat_history: list[dict[str, str]] | None = None,
):
    """Streams RAG responses (events) using the shared RAG pipeline and short-term memory."""
    t0 = time.perf_counter()
    answer_id = str(uuid.uuid4())
    client = get_gemini_client()

    if is_conversational_or_greeting(question):
        greeting_prompt = get_greeting_prompt(question)
        stream = client.models.generate_content_stream(
            model=GENERATION_MODEL,
            contents=greeting_prompt,
        )
        yield {"type": "metadata", "answer_id": answer_id, "chunks": [], "reranked": []}
        tokens = []
        for chunk in stream:
            if chunk.text:
                tokens.append(chunk.text)
                yield {"type": "token", "token": chunk.text}
        if user_id and tokens:
            chat_memory_store.append_turn(user_id, tenant_id, conversation_id, question, "".join(tokens))
        log_rag_interaction(
            answer_id=answer_id,
            endpoint="/ask-stream",
            uid=user_id,
            tenant_id=tenant_id,
            original_query=question,
            rewritten_query=question,
            selected_chunks=[],
            latency_ms=(time.perf_counter() - t0) * 1000,
            has_chunks=False,
        )
        yield {"type": "done", "answer_id": answer_id}
        return

    history = _resolve_history(user_id, tenant_id, conversation_id, chat_history)
    pipeline_result = prepare_rag_pipeline(
        question=question,
        tenant_id=tenant_id,
        source_filter=source_filter,
        chat_history=history,
    )

    yield {
        "type": "metadata",
        "answer_id": answer_id,
        "chunks": pipeline_result["chunks"],
        "reranked": pipeline_result["reranked"],
    }

    if not pipeline_result["has_chunks"]:
        fallback_answer = "I could not find relevant information in the ingested document."
        yield {
            "type": "token",
            "token": fallback_answer,
        }
        if user_id:
            chat_memory_store.append_turn(user_id, tenant_id, conversation_id, question, fallback_answer)
        log_rag_interaction(
            answer_id=answer_id,
            endpoint="/ask-stream",
            uid=user_id,
            tenant_id=tenant_id,
            original_query=question,
            rewritten_query=pipeline_result.get("effective_query", question),
            selected_chunks=[],
            latency_ms=(time.perf_counter() - t0) * 1000,
            has_chunks=False,
        )
        yield {"type": "done", "answer_id": answer_id}
        return

    stream = client.models.generate_content_stream(
        model=GENERATION_MODEL,
        contents=pipeline_result["prompt"],
    )
    tokens = []
    for chunk in stream:
        if chunk.text:
            tokens.append(chunk.text)
            yield {"type": "token", "token": chunk.text}

    if user_id and tokens:
        chat_memory_store.append_turn(user_id, tenant_id, conversation_id, question, "".join(tokens))
    log_rag_interaction(
        answer_id=answer_id,
        endpoint="/ask-stream",
        uid=user_id,
        tenant_id=tenant_id,
        original_query=question,
        rewritten_query=pipeline_result.get("effective_query", question),
        selected_chunks=pipeline_result["selected_chunks"],
        latency_ms=(time.perf_counter() - t0) * 1000,
        has_chunks=True,
    )
    yield {"type": "done", "answer_id": answer_id}
