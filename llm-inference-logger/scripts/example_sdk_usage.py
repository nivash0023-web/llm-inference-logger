"""
SDK usage example — runs standalone, no backend needed for the LLM calls.
Logs are shipped to the ingestion endpoint in the background.

Run:
    export ANTHROPIC_API_KEY=sk-...
    python example_sdk_usage.py
"""

import asyncio
import sys
import os

# Make sure SDK is on the path when running from repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'sdk'))

from llm_logger_sdk import LLMLogger


async def demo_single_session():
    print("\n── Single-session demo ──────────────────────────────────────")
    logger = LLMLogger(
        ingestion_url="http://localhost:8000/api/ingest",
        provider="anthropic",
        model="claude-haiku-4-5-20251001",
        system_prompt="You are a concise assistant. Keep answers under 3 sentences.",
    )

    session = logger.new_session()
    print(f"Session ID: {session.conversation_id}\n")

    questions = [
        "What is the capital of France?",
        "And what is it known for historically?",
        "Give me one famous French dish.",
    ]

    for q in questions:
        print(f"User: {q}")
        result = await session.chat(q)
        if result.error:
            print(f"Error: {result.error}")
        else:
            print(f"AI  : {result.content}")
            print(f"      [{result.latency_ms:.0f}ms | {result.total_tokens} tok | ${result.cost_usd:.6f}]")
        print()


async def demo_multi_provider():
    print("\n── Multi-provider demo ──────────────────────────────────────")
    providers = [
        ("anthropic", "claude-haiku-4-5-20251001"),
    ]
    # Add more if you have the keys:
    # ("openai", "gpt-3.5-turbo"),
    # ("google", "gemini-1.5-flash"),

    prompt = "In one sentence: what is machine learning?"

    for provider, model in providers:
        logger = LLMLogger(
            ingestion_url="http://localhost:8000/api/ingest",
            provider=provider,
            model=model,
        )
        session = logger.new_session()
        result = await session.chat(prompt)
        status = "✓" if not result.error else "✗"
        print(f"{status} [{provider}/{model}]")
        if not result.error:
            print(f"  {result.content[:120]}")
            print(f"  {result.latency_ms:.0f}ms | {result.total_tokens} tok | ${result.cost_usd:.6f}")
        else:
            print(f"  Error: {result.error}")
        print()


async def demo_pii_detection():
    print("\n── PII detection demo ───────────────────────────────────────")
    logger = LLMLogger(
        ingestion_url="http://localhost:8000/api/ingest",
        provider="anthropic",
        model="claude-haiku-4-5-20251001",
        enable_pii_redaction=True,
    )
    session = logger.new_session()
    # This message contains a fake email — SDK should flag pii_detected=True in the log
    msg = "My email is test.user@example.com, can you help me reset my password?"
    print(f"User: {msg}")
    result = await session.chat(msg)
    print(f"AI  : {result.content[:200]}")
    print(f"PII detected in log: {result.pii_detected}")


async def main():
    await demo_single_session()
    await demo_pii_detection()
    # Uncomment to test multi-provider (requires additional API keys):
    # await demo_multi_provider()

    print("\nAll logs shipped to http://localhost:8000/api/ingest")
    print("View them at http://localhost:3000 → Logs tab")

    # Small delay so background tasks finish
    await asyncio.sleep(0.5)


if __name__ == "__main__":
    asyncio.run(main())
