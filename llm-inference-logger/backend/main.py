"""
LLM Inference Logger — FastAPI backend.

Routes:
  POST /api/chat                  — send message, get response, log everything
  GET  /api/conversations         — list all conversations
  GET  /api/conversations/{id}    — full conversation with messages
  PATCH /api/conversations/{id}   — cancel / update title
  GET  /api/logs                  — paginated inference logs
  GET  /api/dashboard             — aggregated stats for dashboard
  POST /api/ingest                — SDK pushes logs here (fire-and-forget)
  GET  /health                    — liveness probe
"""

import asyncio
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta
from typing import Optional, List

from fastapi import FastAPI, HTTPException, Depends, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from sqlalchemy import select, func, desc, and_, case
from sqlalchemy.ext.asyncio import AsyncSession

from database import init_db, get_db
from models import Conversation, Message, InferenceLog
from schemas import (
    ChatRequest, ChatResponse, ConversationCreate, ConversationSummary,
    ConversationDetail, MessageOut, InferenceLogIn, InferenceLogOut,
    DashboardStats,
)
from providers import get_provider
from pii import redact, preview
from pricing import compute_cost
import uuid


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield


app = FastAPI(
    title="LLM Inference Logger",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "ts": datetime.now(timezone.utc).isoformat()}


# ── Chat ──────────────────────────────────────────────────────────────────────

@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, db: AsyncSession = Depends(get_db)):
    # Resolve or create conversation
    if req.conversation_id:
        result = await db.execute(
            select(Conversation).where(Conversation.id == req.conversation_id)
        )
        conv = result.scalar_one_or_none()
        if not conv:
            raise HTTPException(404, "Conversation not found")
        if conv.status == "cancelled":
            raise HTTPException(400, "Conversation is cancelled")
    else:
        conv = Conversation(
            model=req.model,
            provider=req.provider,
            title=req.message[:60] + ("…" if len(req.message) > 60 else ""),
        )
        db.add(conv)
        await db.flush()

    # Load history (last 20 messages to cap context window)
    history_result = await db.execute(
        select(Message)
        .where(Message.conversation_id == conv.id)
        .order_by(Message.created_at)
        .limit(20)
    )
    history = history_result.scalars().all()

    # Save user message
    user_msg = Message(
        conversation_id=conv.id,
        role="user",
        content=req.message,
        content_preview=req.message[:200],
        token_count=len(req.message.split()),  # rough estimate pre-API
    )
    db.add(user_msg)
    await db.flush()

    # Build message list for LLM
    llm_messages = [{"role": m.role, "content": m.content} for m in history]
    llm_messages.append({"role": "user", "content": req.message})

    # Call LLM
    provider = get_provider(req.provider)
    result = await provider.chat(llm_messages, req.model, stream=req.stream)

    # Save assistant message
    _, input_pii = redact(req.message)
    _, output_pii = redact(result.content or "")
    pii_detected = input_pii or output_pii

    assistant_msg = Message(
        conversation_id=conv.id,
        role="assistant",
        content=result.content or result.error or "Error: no response",
        content_preview=(result.content or "")[:200],
        token_count=result.output_tokens,
    )
    db.add(assistant_msg)
    await db.flush()

    # Update conversation stats
    conv.message_count = (conv.message_count or 0) + 2
    conv.total_tokens = (conv.total_tokens or 0) + result.total_tokens
    conv.total_cost_usd = (conv.total_cost_usd or 0.0) + result.cost_usd
    conv.updated_at = datetime.now(timezone.utc)

    # Create inference log
    log = InferenceLog(
        conversation_id=conv.id,
        message_id=assistant_msg.id,
        provider=req.provider,
        model=req.model,
        request_ts=result.request_ts,
        response_ts=result.response_ts,
        latency_ms=result.latency_ms,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        total_tokens=result.total_tokens,
        cost_usd=result.cost_usd,
        status="error" if result.error else "success",
        error_message=result.error,
        http_status_code=result.http_status,
        is_streaming=req.stream,
        time_to_first_token_ms=result.time_to_first_token_ms,
        input_preview=preview(req.message, 500),
        output_preview=preview(result.content or "", 500),
        pii_detected=pii_detected,
    )
    db.add(log)
    await db.flush()

    return ChatResponse(
        conversation_id=conv.id,
        message=MessageOut(
            id=assistant_msg.id,
            role="assistant",
            content=assistant_msg.content,
            token_count=assistant_msg.token_count,
            created_at=assistant_msg.created_at,
        ),
        inference_log_id=log.id,
        usage={
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "total_tokens": result.total_tokens,
            "cost_usd": result.cost_usd,
            "latency_ms": round(result.latency_ms, 1),
        },
    )


# ── Conversations ─────────────────────────────────────────────────────────────

@app.get("/api/conversations", response_model=List[ConversationSummary])
async def list_conversations(
    status: Optional[str] = None,
    limit: int = Query(50, le=200),
    offset: int = 0,
    db: AsyncSession = Depends(get_db),
):
    q = select(Conversation).order_by(desc(Conversation.updated_at)).limit(limit).offset(offset)
    if status:
        q = q.where(Conversation.status == status)
    result = await db.execute(q)
    return result.scalars().all()


@app.get("/api/conversations/{conv_id}", response_model=ConversationDetail)
async def get_conversation(conv_id: str, db: AsyncSession = Depends(get_db)):
    from sqlalchemy.orm import selectinload
    result = await db.execute(
        select(Conversation)
        .options(selectinload(Conversation.messages))
        .where(Conversation.id == conv_id)
    )
    conv = result.scalar_one_or_none()
    if not conv:
        raise HTTPException(404, "Conversation not found")
    return conv


@app.patch("/api/conversations/{conv_id}")
async def update_conversation(
    conv_id: str,
    payload: dict,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Conversation).where(Conversation.id == conv_id))
    conv = result.scalar_one_or_none()
    if not conv:
        raise HTTPException(404, "Conversation not found")

    if "status" in payload:
        allowed = {"active", "cancelled", "archived"}
        if payload["status"] not in allowed:
            raise HTTPException(400, f"status must be one of {allowed}")
        conv.status = payload["status"]
    if "title" in payload:
        conv.title = payload["title"][:255]

    conv.updated_at = datetime.now(timezone.utc)
    return {"id": conv.id, "status": conv.status, "title": conv.title}


# ── Inference Logs ────────────────────────────────────────────────────────────

@app.get("/api/logs", response_model=List[InferenceLogOut])
async def list_logs(
    conversation_id: Optional[str] = None,
    provider: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = Query(100, le=500),
    offset: int = 0,
    db: AsyncSession = Depends(get_db),
):
    q = select(InferenceLog).order_by(desc(InferenceLog.request_ts)).limit(limit).offset(offset)
    if conversation_id:
        q = q.where(InferenceLog.conversation_id == conversation_id)
    if provider:
        q = q.where(InferenceLog.provider == provider)
    if status:
        q = q.where(InferenceLog.status == status)
    result = await db.execute(q)
    return result.scalars().all()


# ── SDK Ingestion endpoint ────────────────────────────────────────────────────

@app.post("/api/ingest", status_code=202)
async def ingest_log(payload: InferenceLogIn, db: AsyncSession = Depends(get_db)):
    """
    Fire-and-forget endpoint for the SDK.
    Returns 202 Accepted immediately; validation errors return 422.
    """
    # Verify conversation exists
    result = await db.execute(
        select(Conversation).where(Conversation.id == payload.conversation_id)
    )
    if not result.scalar_one_or_none():
        # Create a shadow conversation so orphan logs aren't rejected
        conv = Conversation(
            id=payload.conversation_id,
            model=payload.model,
            provider=payload.provider,
            title="[SDK ingested]",
        )
        db.add(conv)
        await db.flush()

    log = InferenceLog(
        conversation_id=payload.conversation_id,
        message_id=payload.message_id,
        provider=payload.provider,
        model=payload.model,
        request_ts=payload.request_ts,
        response_ts=payload.response_ts,
        latency_ms=payload.latency_ms,
        input_tokens=payload.input_tokens,
        output_tokens=payload.output_tokens,
        total_tokens=payload.total_tokens,
        cost_usd=payload.cost_usd,
        status=payload.status,
        error_message=payload.error_message,
        http_status_code=payload.http_status_code,
        is_streaming=payload.is_streaming,
        time_to_first_token_ms=payload.time_to_first_token_ms,
        input_preview=payload.input_preview,
        output_preview=payload.output_preview,
        pii_detected=payload.pii_detected,
    )
    db.add(log)
    return {"accepted": True, "log_id": log.id}


# ── Dashboard ─────────────────────────────────────────────────────────────────

@app.get("/api/dashboard", response_model=DashboardStats)
async def dashboard(db: AsyncSession = Depends(get_db)):
    # Basic counts
    total_convs = (await db.execute(func.count(Conversation.id).select())).scalar() or 0
    active_convs = (await db.execute(
        select(func.count(Conversation.id)).where(Conversation.status == "active")
    )).scalar() or 0
    total_msgs = (await db.execute(func.count(Message.id).select())).scalar() or 0

    # Token / cost aggregates
    agg = (await db.execute(
        select(
            func.sum(InferenceLog.total_tokens),
            func.sum(InferenceLog.cost_usd),
            func.avg(InferenceLog.latency_ms),
        )
    )).one()
    total_tokens = int(agg[0] or 0)
    total_cost = round(float(agg[1] or 0), 6)
    avg_latency = round(float(agg[2] or 0), 1)

    # Error rate
    total_logs = (await db.execute(func.count(InferenceLog.id).select())).scalar() or 0
    error_logs = (await db.execute(
        select(func.count(InferenceLog.id)).where(InferenceLog.status == "error")
    )).scalar() or 0
    error_rate = round((error_logs / total_logs * 100) if total_logs else 0, 2)

    # Requests last 24h
    cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
    req_24h = (await db.execute(
        select(func.count(InferenceLog.id)).where(InferenceLog.request_ts >= cutoff)
    )).scalar() or 0

    # Hourly requests (last 24h) — using SQLite strftime
    hourly_raw = (await db.execute(
        select(
            func.strftime("%Y-%m-%dT%H:00:00", InferenceLog.request_ts).label("hour"),
            func.count(InferenceLog.id).label("count"),
            func.sum(
                case((InferenceLog.status == "error", 1), else_=0)
            ).label("errors"),
        )
        .where(InferenceLog.request_ts >= cutoff)
        .group_by("hour")
        .order_by("hour")
    )).all()

    hourly_requests = [
        {"hour": row.hour, "count": row.count, "errors": row.errors or 0}
        for row in hourly_raw
    ]

    # Latency percentiles (approximate via sorting)
    latencies_raw = (await db.execute(
        select(InferenceLog.latency_ms)
        .where(InferenceLog.latency_ms.isnot(None))
        .order_by(InferenceLog.latency_ms)
    )).scalars().all()

    def percentile(arr, p):
        if not arr:
            return 0
        idx = int(len(arr) * p / 100)
        return round(arr[min(idx, len(arr) - 1)], 1)

    latency_percentiles = {
        "p50": percentile(latencies_raw, 50),
        "p90": percentile(latencies_raw, 90),
        "p99": percentile(latencies_raw, 99),
    }

    # Provider breakdown
    provider_raw = (await db.execute(
        select(
            InferenceLog.provider,
            func.count(InferenceLog.id).label("requests"),
            func.sum(InferenceLog.total_tokens).label("tokens"),
            func.sum(InferenceLog.cost_usd).label("cost"),
        ).group_by(InferenceLog.provider)
    )).all()

    provider_breakdown = [
        {
            "provider": r.provider,
            "requests": r.requests,
            "tokens": int(r.tokens or 0),
            "cost": round(float(r.cost or 0), 6),
        }
        for r in provider_raw
    ]

    # Top models
    model_raw = (await db.execute(
        select(
            InferenceLog.model,
            func.count(InferenceLog.id).label("requests"),
        ).group_by(InferenceLog.model)
        .order_by(desc("requests"))
        .limit(5)
    )).all()

    top_models = [{"model": r.model, "requests": r.requests} for r in model_raw]

    return DashboardStats(
        total_conversations=total_convs,
        active_conversations=active_convs,
        total_messages=total_msgs,
        total_tokens=total_tokens,
        total_cost_usd=total_cost,
        avg_latency_ms=avg_latency,
        error_rate_pct=error_rate,
        requests_last_24h=req_24h,
        hourly_requests=hourly_requests,
        latency_percentiles=latency_percentiles,
        provider_breakdown=provider_breakdown,
        top_models=top_models,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
