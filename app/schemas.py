"""Shared Pydantic request schemas for the Multi-Tenant RAG Assistant API."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing_extensions import Annotated
from app.config import CHAT_HISTORY_MAX_CONTENT_LENGTH, CHAT_HISTORY_MAX_MESSAGES


class ChatHistoryMessage(BaseModel):
    """Strict untrusted client-provided conversation context message."""

    model_config = ConfigDict(strict=True, extra="forbid")
    role: Literal["user", "assistant"]
    content: Annotated[str, StringConstraints(strict=True, min_length=1, max_length=CHAT_HISTORY_MAX_CONTENT_LENGTH)]

class QuestionRequest(BaseModel):
    """Payload for asking a question against a tenant's ingested documents."""

    question: str = Field(min_length=1, max_length=4000)
    source_filter: str | None = Field(default=None, description="Optional document filter")
    tenant_id: str | None = Field(default=None, description="Optional target tenant ID to verify access")
    conversation_id: str | None = Field(default=None, max_length=128, description="Optional conversation ID for short-term chat memory")
    chat_history: list[ChatHistoryMessage] | None = Field(
        default=None, max_length=CHAT_HISTORY_MAX_MESSAGES,
        description="Optional untrusted recent conversation context",
    )


class DocIdRequest(BaseModel):
    """Payload identifying a single document by UUID."""

    doc_id: str
    tenant_id: str | None = Field(default=None, description="Optional target tenant ID to verify access")
