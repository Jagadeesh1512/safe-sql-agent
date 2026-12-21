---
title: Safe SQL & Data Analyst Agent
emoji: 🛡️
colorFrom: teal
colorTo: slate
sdk: docker
app_port: 7860
pinned: false
---

# Safe SQL & Data Analyst Agent

A standalone FastAPI + `smolagents` web application that turns plain-English questions into audited, strictly read-only SQL queries, tabular previews, and interactive Plotly visualizations.

Ships pre-seeded with a deterministic **E-Commerce Orders** SQLite database (~3,590 rows across 4 relational tables: `customers`, `products`, `orders`, `returns`) and supports connecting any external SQLite or PostgreSQL database via `DATABASE_URL` or per-session `.db` file upload in the UI.

## Architecture & Two-Layer SQL Safety

1. **Layer 1 — `sqlglot` AST Guardrails (`app/db/guardrails.py`)**
   - Parses every query into an AST and rejects empty queries, unparseable SQL, and multi-statement batches (`;`-separated injections).
   - Restricts root expressions to `SELECT`, `UNION`/`INTERSECT`/`EXCEPT`, and read-only `WITH` CTEs.
   - Walks all AST nodes to reject `INSERT`, `UPDATE`, `DELETE`, `DROP`, `CREATE`, `ALTER`, `PRAGMA`, `ATTACH`, `DETACH`, `MERGE`, `FOR UPDATE`, `SELECT INTO`, transactions, dangerous functions (`load_extension`, `writefile`, `edit`, `fts3_tokenizer`, `readfile`, `pragma_*`, `randomblob`, `zeroblob`, `pg_read_file`, `pg_sleep`, `nextval`), and sensitive tables such as `owner_credentials`.
   - Clamps outer `LIMIT` to `MAX_ROWS` (`100` by default).

2. **Layer 2 — Read-Only Database Engine (`app/db/engine.py`)**
   - **SQLite:** Opens connections with URI `?mode=ro`, sets `PRAGMA query_only = ON`, and enforces a progress-handler execution timeout (`3.0s` default).
   - **PostgreSQL:** Sets `conn.read_only = True` with `SET LOCAL statement_timeout` and rolls back on exit.
   - **Sensitive Tables & PII Protection:** Excludes `owner_credentials` (and other restricted tables) from schema inspection and supports an optional **Hide PII columns (email/mobile)** toggle (`hide_pii=true`) that hides PII columns from schema and redacts returned PII values.

3. **Bounded Agent Loop (`app/agent/`)**
   - Uses `smolagents.ToolCallingAgent` (`max_steps=6`, never `CodeAgent`) with isolated per-request `@tool` closures (`get_database_schema`, `run_safe_sql`, `create_chart`) and a `TraceRecorder` so the UI displays authoritative executed SQL and returned rows.

## Local Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# Optional: pre-seed manually (also auto-seeds on app startup)
python -m scripts.seed_ecommerce_db

# Configure an LLM key (copy .env.example -> .env and set HF_TOKEN or a LiteLLM key)
copy .env.example .env

# Run the server
uvicorn app.main:app --reload --port 7860
```

Open `http://127.0.0.1:7860`.

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./data/ecommerce_demo.db` | SQLite (`sqlite:///...`) or PostgreSQL (`postgresql://...`) connection URL |
| `LLM_PROVIDER` | `huggingface` | `"huggingface"` (`InferenceClientModel`) or `"litellm"` (`LiteLLMModel`) |
| `LLM_MODEL` | `Qwen/Qwen2.5-72B-Instruct` | Model ID (e.g., `gemini/gemini-2.5-flash`, `groq/llama-3.3-70b-versatile`, `gpt-4o-mini`) |
| `HF_TOKEN` | — | Hugging Face Inference API token |
| `GEMINI_API_KEY` / `GROQ_API_KEY` / `OPENAI_API_KEY` | — | Provider key when `LLM_PROVIDER=litellm` |
| `MAX_ROWS` | `100` | Maximum returned rows enforced by AST `LIMIT` clamp |
| `QUERY_TIMEOUT_SECONDS` | `3.0` | SQL execution timeout in seconds |
| `UPLOAD_MAX_MB` | `50` | Maximum uploaded `.db` file size |
| `SESSION_TTL_MINUTES` | `60` | Rolling TTL for temporary uploaded `.db` sessions |

## API Endpoints

- `GET /` — Single-page analyst web UI
- `GET /health` — Service readiness and model configuration status
- `GET /schema?session_id=...&hide_pii=false` — Inspect active database tables, columns, and foreign keys
- `POST /guardrail-test` — Live safety guardrail probe (`{ "sql": "DROP TABLE orders;" }`) showing Layer 1/Layer 2 blocking without requiring an LLM key
- `POST /db/upload` — Upload a temporary read-only `.db` / `.sqlite` / `.sqlite3` file (returns `session_id`)
- `DELETE /db/session/{session_id}` — Delete an uploaded session early
- `POST /ask` — `{ "question": "...", "session_id": "..." }` -> plain-English answer, executed SQL, rows, and Plotly chart spec

## Testing

All tests run 100% offline with zero live LLM API calls:

```powershell
pytest -v
```
