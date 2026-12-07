"""Short-term sliding-window chat memory and context-aware query rewriting."""

from functools import lru_cache
import hashlib
import json
import logging
from redis import Redis

from app.config import CHAT_MEMORY_REDIS_URL, CHAT_MEMORY_TTL_SECONDS, CHAT_MEMORY_WINDOW, ENABLE_QUERY_REWRITING, GENERATION_MODEL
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


CHAT_MEMORY_APPEND_LUA = """
redis.call('RPUSH', KEYS[1], ARGV[1], ARGV[2])
redis.call('LTRIM', KEYS[1], -tonumber(ARGV[3]), -1)
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[4]))
return 1
"""

@lru_cache(maxsize=1)
def get_chat_memory_redis_client() -> Redis:
    options = {'socket_connect_timeout': 1.0, 'socket_timeout': 1.0, 'retry_on_timeout': False}
    if CHAT_MEMORY_REDIS_URL.lower().startswith('rediss://'):
        options.update(ssl_cert_reqs='required', ssl_check_hostname=True)
    return Redis.from_url(CHAT_MEMORY_REDIS_URL, **options)

class ChatMemoryStore:
    """Redis sliding window isolated by verified (UID, tenant, conversation)."""

    def __init__(self, window_size: int = CHAT_MEMORY_WINDOW):
        self._window_size = max(1, int(window_size))
        self._touched_keys: set[str] = set()

    @staticmethod
    def _make_key(user_id: str | None, tenant_id: str | None, conversation_id: str | None) -> tuple[str, str, str] | None:
        uid = (user_id or "").strip()
        tid = (tenant_id or "").strip()
        cid = (conversation_id or "").strip()
        if not uid or not tid or not cid:
            return None
        return (uid, tid, cid)

    @staticmethod
    def _redis_key(key):
        digest = hashlib.sha256(json.dumps(key, separators=(',', ':')).encode()).hexdigest()
        return f'chat-memory:{digest}'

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
        redis_key = self._redis_key(key)
        self._touched_keys.add(redis_key)
        return [json.loads(item) for item in get_chat_memory_redis_client().lrange(redis_key, -limit, -1)]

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
        redis_key = self._redis_key(key)
        self._touched_keys.add(redis_key)
        get_chat_memory_redis_client().eval(
            CHAT_MEMORY_APPEND_LUA, 1, redis_key,
            json.dumps({"role": "user", "content": user_message}),
            json.dumps({"role": "assistant", "content": assistant_message}),
            self._window_size, max(1, CHAT_MEMORY_TTL_SECONDS),
        )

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
        redis_key = self._redis_key(key)
        self._touched_keys.discard(redis_key)
        get_chat_memory_redis_client().delete(redis_key)

    def clear_all(self) -> None:
        """Clears all stored conversations (primarily for test isolation)."""
        if self._touched_keys:
            get_chat_memory_redis_client().delete(*self._touched_keys)
            self._touched_keys.clear()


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
