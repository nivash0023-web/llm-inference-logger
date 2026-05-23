# llm-inference-logger

A chatbot that logs everything — latency, tokens, cost, PII flags — for every LLM call you make.
Built with FastAPI + SQLite + a plain HTML frontend. No React, no build step.

Supports Anthropic, OpenAI, and Google out of the box.

---

## setup

you need Python 3.11+ and at least one API key.

```bash
git clone https://github.com/yourname/llm-inference-logger
cd llm-inference-logger

cd backend
pip install -r requirements.txt

export ANTHROPIC_API_KEY=sk-ant-...
uvicorn main:app --reload --port 8000
```

then in another terminal:

```bash
cd frontend
python -m http.server 3000
```

go to http://localhost:3000

---

## docker (one command)

```bash
cp .env.example .env
# paste your ANTHROPIC_API_KEY inside .env

docker compose up --build
```

frontend → http://localhost:3000
api → http://localhost:8000
swagger docs → http://localhost:8000/docs

---

## after cloning — first time setup

1. copy the env file: `cp .env.example .env`
2. add your key to `.env` (get one at console.anthropic.com → API Keys)
3. run `docker compose up --build`

that's it. the `.env` file is gitignored so your key never gets committed.

---

## SDK usage

if you want logging in your own code without the full chatbot UI:

```python
import asyncio
from sdk.llm_logger_sdk import LLMLogger

async def main():
    logger = LLMLogger(
        ingestion_url="http://localhost:8000/api/ingest",
        provider="anthropic",
        model="claude-haiku-4-5-20251001",
    )
    session = logger.new_session()
    result = await session.chat("explain gradient descent in simple terms")
    print(result.content)
    print(f"{result.latency_ms:.0f}ms | {result.total_tokens} tokens | ${result.cost_usd:.6f}")

asyncio.run(main())
```

logs ship in the background — never blocks the response.

---

## seed demo data

if you want the dashboard to show something before sending real messages:

```bash
cd backend
python ../scripts/seed_demo_data.py
```

adds 30 fake conversations with realistic latency and token numbers.

---

## project structure

```
backend/
  main.py           — all the routes
  models.py         — 3 tables: conversations, messages, inference_logs
  providers.py      — Anthropic / OpenAI / Google, same interface
  pii.py            — redacts emails, phones, SSNs before storing previews
  pricing.py        — cost estimates from token counts

frontend/
  index.html        — chat + dashboard + logs, single file, no build step

sdk/
  llm_logger_sdk.py — standalone wrapper, copy it into any project

scripts/
  seed_demo_data.py
  example_sdk_usage.py

docker-compose.yml  — run the whole thing with one command
.env.example        — copy this to .env and add your key
```

---

## api endpoints

| method | path | what |
|--------|------|------|
| POST | `/api/chat` | send a message |
| GET | `/api/conversations` | list conversations |
| GET | `/api/conversations/{id}` | get full conversation with messages |
| PATCH | `/api/conversations/{id}` | cancel or rename |
| GET | `/api/logs` | raw inference logs |
| GET | `/api/dashboard` | aggregated stats |
| POST | `/api/ingest` | SDK pushes logs here |
| GET | `/health` | health check |

---

## known tradeoffs

**SQLite** — fine for dev, swap `DATABASE_URL` to `postgresql+asyncpg://...` for production. Schema doesn't change.

**fire-and-forget logging** — the SDK doesn't wait for the ingest endpoint to confirm. if the backend is down, that log is lost. good enough for a dev tool, not for billing.

**no auth** — anyone with the URL can read your logs. add JWT middleware before putting this anywhere public.

---

## things I'd add with more time

- streaming responses with time-to-first-token tracking
- a Redis buffer between the SDK and ingestion so logs survive restarts
- per-conversation budget alerts
- proper eval run storage (tie quality scores to specific model versions)
