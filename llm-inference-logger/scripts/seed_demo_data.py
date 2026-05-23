"""
Seed the database with realistic demo data so the dashboard has something to show.
Run: python scripts/seed_demo_data.py
"""

import asyncio
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

import random
from datetime import datetime, timezone, timedelta

# Bootstrap the DB path for the script
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///./llm_logger.db")

from database import init_db, AsyncSessionLocal
from models import Conversation, Message, InferenceLog
import uuid


PROVIDERS = ["anthropic", "openai", "google"]
MODELS = {
    "anthropic": ["claude-sonnet-4-20250514", "claude-haiku-4-5-20251001"],
    "openai":    ["gpt-4o", "gpt-4.1"],
    "google":    ["gemini-2.0-flash", "gemini-1.5-pro"],
}
STATUSES = ["success"] * 18 + ["error"] * 2  # 10% error rate

SAMPLE_EXCHANGES = [
    ("What is the capital of France?", "The capital of France is Paris, which has been the country's capital since the 10th century."),
    ("Explain quantum entanglement briefly.", "Quantum entanglement is a phenomenon where two particles become correlated in such a way that measuring one instantly influences the state of the other, regardless of distance."),
    ("Write a Python hello world.", "```python\nprint('Hello, World!')\n```"),
    ("What's 2+2?", "2 + 2 equals 4."),
    ("Who wrote Hamlet?", "Hamlet was written by William Shakespeare, likely between 1599 and 1601."),
    ("Give me a joke.", "Why don't scientists trust atoms? Because they make up everything!"),
    ("Summarize machine learning in one line.", "Machine learning is the process of training algorithms on data so they can make predictions or decisions without being explicitly programmed."),
    ("What is API rate limiting?", "API rate limiting is a technique to control how many requests a client can make to an API within a given time window, protecting services from overload and abuse."),
]


async def seed():
    await init_db()
    async with AsyncSessionLocal() as db:
        now = datetime.now(timezone.utc)

        for i in range(30):
            provider = random.choice(PROVIDERS)
            model = random.choice(MODELS[provider])
            created = now - timedelta(
                hours=random.randint(0, 47),
                minutes=random.randint(0, 59),
            )

            exchange = random.choice(SAMPLE_EXCHANGES)
            conv = Conversation(
                id=str(uuid.uuid4()),
                title=exchange[0][:60],
                model=model,
                provider=provider,
                status=random.choices(["active","cancelled","archived"],[8,1,1])[0],
                created_at=created,
                updated_at=created + timedelta(seconds=random.randint(5, 300)),
                message_count=2,
            )
            db.add(conv)
            await db.flush()

            user_msg = Message(
                id=str(uuid.uuid4()),
                conversation_id=conv.id,
                role="user",
                content=exchange[0],
                content_preview=exchange[0][:200],
                token_count=len(exchange[0].split()),
                created_at=created,
            )
            db.add(user_msg)

            in_tok = random.randint(20, 400)
            out_tok = random.randint(30, 600)
            latency = random.uniform(180, 2800)
            cost = (in_tok * 3.0 + out_tok * 15.0) / 1_000_000
            status = random.choice(STATUSES)

            ai_msg = Message(
                id=str(uuid.uuid4()),
                conversation_id=conv.id,
                role="assistant",
                content=exchange[1] if status == "success" else "Error: service unavailable",
                content_preview=exchange[1][:200],
                token_count=out_tok,
                created_at=created + timedelta(milliseconds=latency),
            )
            db.add(ai_msg)

            log = InferenceLog(
                id=str(uuid.uuid4()),
                conversation_id=conv.id,
                message_id=ai_msg.id,
                provider=provider,
                model=model,
                request_ts=created,
                response_ts=created + timedelta(milliseconds=latency),
                latency_ms=round(latency, 1),
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=in_tok + out_tok,
                cost_usd=round(cost, 8),
                status=status,
                error_message="connection timeout" if status == "error" else None,
                http_status_code=200 if status == "success" else 500,
                is_streaming=False,
                input_preview=exchange[0][:200],
                output_preview=exchange[1][:200] if status == "success" else "",
                pii_detected=random.random() < 0.05,
                created_at=created,
            )
            db.add(log)

            conv.total_tokens = in_tok + out_tok
            conv.total_cost_usd = round(cost, 8)

        await db.commit()
        print("✓ Seeded 30 conversations with messages and inference logs.")
        print("  Start the backend and open http://localhost:3000 → Dashboard.")


if __name__ == "__main__":
    asyncio.run(seed())
