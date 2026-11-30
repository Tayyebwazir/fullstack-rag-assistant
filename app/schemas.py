"""Shared Pydantic request schemas for the Multi-Tenant RAG Assistant API."""

from typing import Literal
from pydantic import BaseModel, Field

class QuestionRequest(BaseModel):
    """Payload for asking a question against a tenant's ingested documents."""

    question: str = Field(min_length=1, max_length=4000)
    source_filter: str | None = Field(default=None, description="Optional document filter")
    tenant_id: str | None = Field(default=None, description="Optional target tenant ID to verify access")
    conversation_id: str | None = Field(default=None, max_length=128, description="Optional conversation ID for short-term chat memory")
    chat_history: list[dict[str, str]] | None = Field(default=None, description="Optional recent conversation messages")


class DocIdRequest(BaseModel):
    """Payload identifying a single document by UUID."""

    doc_id: str
    tenant_id: str | None = Field(default=None, description="Optional target tenant ID to verify access")


class FeedbackRequest(BaseModel):
    """Payload for submitting user feedback on a generated RAG answer."""

    answer_id: str = Field(min_length=1, max_length=128)
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=1000)
