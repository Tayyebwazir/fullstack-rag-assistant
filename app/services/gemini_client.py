"""Reusable Google Gemini client singleton per application process."""

import logging
from functools import lru_cache
from google import genai
from google.genai import types
from app.config import GEMINI_API_KEY, QUERY_REWRITE_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)

_gemini_client: genai.Client | None = None


def get_gemini_client() -> genai.Client:
    """Returns the process-wide reusable Gemini client instance."""
    global _gemini_client
    if _gemini_client is None:
        if not GEMINI_API_KEY:
            logger.error("GEMINI_API_KEY is not configured in environment variables.")
            raise RuntimeError("Set GEMINI_API_KEY in .env")
        _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return _gemini_client


@lru_cache(maxsize=1)
def get_query_rewrite_gemini_client() -> genai.Client:
    """Returns a Gemini client whose HTTP request timeout bounds rewrite calls."""
    if not GEMINI_API_KEY:
        logger.error("GEMINI_API_KEY is not configured in environment variables.")
        raise RuntimeError("Set GEMINI_API_KEY in .env")
    timeout_ms = max(100, int(QUERY_REWRITE_TIMEOUT_SECONDS * 1000))
    return genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )
