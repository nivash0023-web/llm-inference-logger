"""
Pydantic v2 schemas — strict validation at the API boundary.
Keeps models lean; only expose what the frontend actually needs.
"""

from pydantic import BaseModel, Field, field_validator
from typing import Optional, List, Literal
from datetime import datetime


# ── Conversations ────────────────────────────────────────────────────────────

class ConversationCreate(BaseModel):
    model: str = "claude-sonnet-4-20250514"
    provider: str = "anthropic"
    title: Optional[str] = None


class ConversationSummary(BaseModel):
    id: str
    title: Optional[str]
    model: str
    provider: str
    status: str
    created_at: datetime
    updated_at: datetime
    message_count: int
    total_tokens: int
    total_cost_usd: float

    class Config:
        from_attributes = True


class ConversationDetail(ConversationSummary):
    messages: List["MessageOut"] = []

    class Config:
        from_attributes = True


# ── Messages ─────────────────────────────────────────────────────────────────

class MessageIn(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str

    @field_validator("content")
    @classmethod
    def not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("content cannot be blank")
        return v


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    token_count: int
    created_at: datetime

    class Config:
        from_attributes = True


class ChatRequest(BaseModel):
    conversation_id: Optional[str] = None   # None = start new conversation
    message: str
    model: str = "claude-sonnet-4-20250514"
    provider: str = "anthropic"
    stream: bool = False

    @field_validator("message")
    @classmethod
    def not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("message cannot be blank")
        return v.strip()


class ChatResponse(BaseModel):
    conversation_id: str
    message: MessageOut
    inference_log_id: str
    usage: dict


# ── Inference Logs ────────────────────────────────────────────────────────────

class InferenceLogIn(BaseModel):
    """
    Payload sent by the SDK to the ingestion endpoint.
    All fields are optional except the required identifiers so the SDK
    can fire-and-forget without blocking on validation errors.
    """
    conversation_id: str
    message_id: Optional[str] = None
    provider: str
    model: str
    request_ts: datetime
    response_ts: Optional[datetime] = None
    latency_ms: Optional[float] = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    status: Literal["success", "error", "timeout"] = "success"
    error_message: Optional[str] = None
    http_status_code: Optional[int] = None
    is_streaming: bool = False
    time_to_first_token_ms: Optional[float] = None
    input_preview: Optional[str] = None
    output_preview: Optional[str] = None
    pii_detected: bool = False


class InferenceLogOut(BaseModel):
    id: str
    conversation_id: str
    provider: str
    model: str
    request_ts: datetime
    response_ts: Optional[datetime]
    latency_ms: Optional[float]
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float
    status: str
    error_message: Optional[str]
    is_streaming: bool
    time_to_first_token_ms: Optional[float]
    input_preview: Optional[str]
    output_preview: Optional[str]
    pii_detected: bool
    created_at: datetime

    class Config:
        from_attributes = True


# ── Dashboard / Analytics ─────────────────────────────────────────────────────

class DashboardStats(BaseModel):
    total_conversations: int
    active_conversations: int
    total_messages: int
    total_tokens: int
    total_cost_usd: float
    avg_latency_ms: float
    error_rate_pct: float
    requests_last_24h: int
    # time-series for charts
    hourly_requests: List[dict]        # [{hour, count, errors}]
    latency_percentiles: dict          # {p50, p90, p99}
    provider_breakdown: List[dict]     # [{provider, requests, tokens, cost}]
    top_models: List[dict]             # [{model, requests}]
