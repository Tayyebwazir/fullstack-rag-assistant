"""Short-term sliding-window chat memory and context-aware query rewriting."""

from collections import deque
import logging
import threading

from app.config import CHAT_MEMORY_WINDOW, ENABLE_QUERY_REWRITING, GENERATION_MODEL
from app.services.gemini_client import get_gemini_client

logger = logging.getLogger(__name__)

_REWRITE_PROMPT_TEMPLATE = """You are a query-rewriting assistant for a document question-answering system.

Given the recent conversation history and the user's latest question:
1. If the latest question is already standalone and self-contained (can be understood without the conversation history), return it EXACTLY as written.
2. If the latest question depends on the conversation history (uses pronouns like "it", "they", "its", "that", "those", "this", or omits the subject/topic from earlier turns), rewrite it into a clear, concise, standalone question that includes the missing context.
3. Do NOT answer the question. Output ONLY the standalone question text, with no quotes, prefix, or explanation.

Recent Conversation History:
{history_text}

Latest Question:
{question}

Standalone Question:"""


class ChatMemoryStore:
    """Thread-safe in-memory sliding window store isolated by (user_id, tenant_id, conversation_id)."""

    def __init__(self, window_size: int = CHAT_MEMORY_WINDOW):
        self._window_size = max(1, int(window_size))
        self._lock = threading.Lock()
        self._store: dict[tuple[str, str, str], deque[dict[str, str]]] = {}

    @staticmethod
    def _make_key(user_id: str | None, tenant_id: str | None, conversation_id: str | None) -> tuple[str, str, str] | None:
        uid = (user_id or "").strip()
        tid = (tenant_id or "").strip()
        cid = (conversation_id or "").strip()
        if not uid or not tid or not cid:
            return None
        return (uid, tid, cid)

    def get_history(
        self,
        user_id: str | None,
        tenant_id: str | None,
        conversation_id: str | None = None,
        window_size: int | None = None,
    ) -> list[dict[str, str]]:
        """Returns up to `window_size` most recent messages for the isolated conversation key."""
        key = self._make_key(user_id, tenant_id, conversation_id)
        if key is None:
            return []
        limit = max(1, int(window_size)) if window_size is not None else self._window_size
        with self._lock:
            buf = self._store.get(key)
            if not buf:
                return []
            return list(buf)[-limit:]

    def append_turn(
        self,
        user_id: str | None,
        tenant_id: str | None,
        conversation_id: str | None,
        user_message: str,
        assistant_message: str,
    ) -> None:
        """Appends a user+assistant turn, evicting older messages beyond the sliding window."""
        key = self._make_key(user_id, tenant_id, conversation_id)
        if key is None:
            return
        with self._lock:
            buf = self._store.get(key)
            if buf is None:
                buf = deque(maxlen=self._window_size)
                self._store[key] = buf
            buf.append({"role": "user", "content": user_message})
            buf.append({"role": "assistant", "content": assistant_message})

    def clear_history(
        self,
        user_id: str | None,
        tenant_id: str | None,
        conversation_id: str | None = None,
    ) -> None:
        """Clears history for a specific (user_id, tenant_id, conversation_id)."""
        key = self._make_key(user_id, tenant_id, conversation_id)
        if key is None:
            return
        with self._lock:
            self._store.pop(key, None)

    def clear_all(self) -> None:
        """Clears all stored conversations (primarily for test isolation)."""
        with self._lock:
            self._store.clear()


chat_memory_store = ChatMemoryStore()


def _format_history(history: list[dict[str, str]], window_size: int = CHAT_MEMORY_WINDOW) -> str:
    """Formats recent chat messages into a compact prompt string."""
    recent = history[-max(1, window_size):]
    lines = []
    for msg in recent:
        role = (msg.get("role") or "user").strip().capitalize()
        content = (msg.get("content") or "").strip()
        if content:
            # Keep each historical message concise to avoid prompt bloat
            lines.append(f"{role}: {content[:500]}")
    return "\n".join(lines)


def rewrite_query_with_history(
    question: str,
    history: list[dict[str, str]] | None,
    enabled: bool = ENABLE_QUERY_REWRITING,
    window_size: int = CHAT_MEMORY_WINDOW,
) -> str:
    """Rewrites a context-dependent follow-up question into a standalone query using Gemini.

    Preserves standalone questions and safely falls back to the original question if
    history is empty, rewriting is disabled, or the LLM call fails.
    """
    original = (question or "").strip()
    if not original or not enabled or not history:
        return question

    history_text = _format_history(history, window_size=window_size)
    if not history_text:
        return question

    prompt = _REWRITE_PROMPT_TEMPLATE.format(history_text=history_text, question=original)
    try:
        client = get_gemini_client()
        resp = client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt,
        )
        rewritten = (getattr(resp, "text", None) or "").strip()
        # Strip accidental surrounding quotes
        if len(rewritten) >= 2 and rewritten[0] == rewritten[-1] and rewritten[0] in ('"', "'"):
            rewritten = rewritten[1:-1].strip()
        # Guard against empty or runaway responses
        if not rewritten or len(rewritten) > max(600, len(original) * 4):
            return question
        return rewritten
    except Exception as exc:
        logger.warning("Query rewriting failed; falling back to original question: %s", exc)
        return question
