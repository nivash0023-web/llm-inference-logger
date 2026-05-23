"""
Database models for LLM Inference Logger.
Schema design decisions:
- Separate tables for conversations, messages, and inference_logs
  so you can query chat history independently from telemetry
- inference_logs stores raw + extracted metadata for flexibility
- UUIDs as primary keys for distributed-safe inserts
- created_at indexed on all tables for time-series queries
"""

from sqlalchemy import (
    Column, String, Float, Integer, Boolean,
    Text, DateTime, ForeignKey, Index
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from datetime import datetime
import uuid

Base = declarative_base()


def _uuid():
    return str(uuid.uuid4())


class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(String(36), primary_key=True, default=_uuid)
    title = Column(String(255), nullable=True)          # auto-generated from first message
    model = Column(String(100), nullable=False)
    provider = Column(String(50), nullable=False)
    status = Column(String(20), default="active")       # active | cancelled | archived
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    message_count = Column(Integer, default=0)
    total_tokens = Column(Integer, default=0)
    total_cost_usd = Column(Float, default=0.0)

    messages = relationship("Message", back_populates="conversation",
                            cascade="all, delete-orphan", order_by="Message.created_at")
    inference_logs = relationship("InferenceLog", back_populates="conversation",
                                  cascade="all, delete-orphan")

    __table_args__ = (
        Index("ix_conversations_created_at", "created_at"),
        Index("ix_conversations_status", "status"),
    )


class Message(Base):
    __tablename__ = "messages"

    id = Column(String(36), primary_key=True, default=_uuid)
    conversation_id = Column(String(36), ForeignKey("conversations.id", ondelete="CASCADE"),
                              nullable=False)
    role = Column(String(20), nullable=False)           # user | assistant | system
    content = Column(Text, nullable=False)
    content_preview = Column(String(200), nullable=True)  # first 200 chars, for listing
    token_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)

    conversation = relationship("Conversation", back_populates="messages")
    inference_log = relationship("InferenceLog", back_populates="message",
                                  uselist=False)

    __table_args__ = (
        Index("ix_messages_conversation_id", "conversation_id"),
        Index("ix_messages_created_at", "created_at"),
    )


class InferenceLog(Base):
    """
    One row per LLM API call. Captures telemetry independently from chat history
    so dashboards don't need to join through messages.
    """
    __tablename__ = "inference_logs"

    id = Column(String(36), primary_key=True, default=_uuid)
    conversation_id = Column(String(36), ForeignKey("conversations.id", ondelete="CASCADE"),
                              nullable=False)
    message_id = Column(String(36), ForeignKey("messages.id", ondelete="SET NULL"),
                         nullable=True)

    # Provider / model
    provider = Column(String(50), nullable=False)       # anthropic | openai | google
    model = Column(String(100), nullable=False)

    # Timing
    request_ts = Column(DateTime, nullable=False)       # when we sent the request
    response_ts = Column(DateTime, nullable=True)       # when we received it
    latency_ms = Column(Float, nullable=True)           # computed: response - request in ms

    # Tokens
    input_tokens = Column(Integer, default=0)
    output_tokens = Column(Integer, default=0)
    total_tokens = Column(Integer, default=0)

    # Cost (USD) — computed from known pricing tables
    cost_usd = Column(Float, default=0.0)

    # Status
    status = Column(String(20), default="success")      # success | error | timeout
    error_message = Column(Text, nullable=True)
    http_status_code = Column(Integer, nullable=True)

    # Streaming
    is_streaming = Column(Boolean, default=False)
    time_to_first_token_ms = Column(Float, nullable=True)

    # Payload snapshots (truncated, not full content)
    input_preview = Column(String(500), nullable=True)
    output_preview = Column(String(500), nullable=True)

    # PII redacted flag
    pii_detected = Column(Boolean, default=False)

    created_at = Column(DateTime, default=datetime.utcnow)

    conversation = relationship("Conversation", back_populates="inference_logs")
    message = relationship("Message", back_populates="inference_log")

    __table_args__ = (
        Index("ix_inference_logs_conversation_id", "conversation_id"),
        Index("ix_inference_logs_request_ts", "request_ts"),
        Index("ix_inference_logs_provider", "provider"),
        Index("ix_inference_logs_status", "status"),
    )
