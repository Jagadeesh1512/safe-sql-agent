# Safe SQL & Data Analyst Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone FastAPI + `smolagents` read-only SQL & Data Analyst web application in `D:\safe-sql-agent` pre-seeded with a Fleet & Telemetry SQLite database and supporting per-session `.db` uploads and `DATABASE_URL` connections.

**Architecture:** Two-layer SQL safety (`sqlglot` AST `SELECT`/`UNION`/`WITH`-only validation + `LIMIT 100` clamping paired with SQLite URI `?mode=ro` + `PRAGMA query_only = ON` + progress-handler timeout, or PostgreSQL `READ ONLY` transaction + `statement_timeout`), driving a per-request `smolagents.ToolCallingAgent` (`max_steps=6`) with isolated `@tool` closures and a `TraceRecorder` that supplies authoritative SQL, rows, and Plotly JSON chart specs to a single-page web UI.

**Tech Stack:** Python 3.12, FastAPI, Uvicorn, Pydantic Settings, `sqlglot`, `smolagents`, `litellm`, `huggingface_hub`, `psycopg[binary]`, `pytest`, `httpx`, Tailwind CSS + Plotly.js (CDN), Docker (port 7860 for Hugging Face Spaces).

**Spec:** `C:\Users\Lenovo\.gemini\antigravity\brain\d7a45e74-aa73-4124-b9ee-22ddb1326dba\safe-sql-agent-design.md`

## Global Constraints

- Standalone Git repository in `D:\safe-sql-agent`; never modify `d:\Club web`.
- Python `3.12.10` runtime locally; Docker image targets Hugging Face Spaces (`sdk: docker`, `app_port: 7860`, non-root user).
- Default LLM config: `LLM_PROVIDER="huggingface"` (`InferenceClientModel` + `HF_TOKEN`), `LLM_MODEL="Qwen/Qwen2.5-72B-Instruct"`; also supports `LLM_PROVIDER="litellm"` (`LiteLLMModel` for Gemini, Groq, OpenAI).
- Missing LLM credentials must NOT crash startup: `/health` reports `model_configured: false` and `/ask` returns HTTP `503` with setup instructions.
- Two-layer SQL guardrails: AST validation (`exp.Select` or `exp.Union` root, optional `exp.With`, forbidden node/function rejection, `MAX_ROWS = 100` outer clamp) + read-only engine execution (`?mode=ro`, `PRAGMA query_only = ON`, ~3s progress-handler timeout on SQLite; `READ ONLY` transaction + `5000ms` timeout on PostgreSQL).
- Never use `smolagents.CodeAgent`; always use `ToolCallingAgent` with `max_steps=6` and per-request isolated tools/state.
- Uploaded `.db` files: accept `.db`, `.sqlite`, `.sqlite3` up to `50 MB`, verify 16-byte `"SQLite format 3\x00"` header and at least 1 user table via `?mode=ro`, store in UUID-keyed temp dir with rolling 60-minute TTL.
- All `pytest` suites must run 100% offline with zero live LLM API calls.

## Review Focus

- **Trailing semicolons and SQL comments around valid `SELECT`s:** LLM-generated queries often end with `;` or contain `--` / `/* ... */` comments; `validate_and_rewrite_sql` must allow valid single statements with trailing `;`/comments while rejecting multi-statement batches (`SELECT 1; DROP TABLE x`) and comment-obfuscated writes (`/* ok */ DELETE FROM x`). (Pinned in Task 2)
- **Inner subquery `LIMIT` vs outer `LIMIT` clamping & `UNION` queries:** Queries like `SELECT * FROM (SELECT id FROM trips LIMIT 500)` or `SELECT id FROM a UNION SELECT id FROM b` must be clamped at the outer level to `100` rows without breaking inner SQL structure. (Pinned in Task 2)
- **Malformed, empty, 0-table, or path-traversal `.db` uploads:** Renamed text files, truncated headers, empty SQLite files with zero user tables, oversized files (`>50 MB`), or filenames containing `../` must return clean `400`/`413` errors without crashing or escaping the temp directory. (Pinned in Task 4 & Task 6)
- **`create_chart` called prematurely or with missing columns:** Calling `create_chart` before `run_safe_sql` or referencing columns absent from the last result must return a structured error string to the agent (never an unhandled `KeyError`). (Pinned in Task 5)
- **Missing credentials, malformed `/ask` inputs, and expired `session_id`:** `/ask` must return `503` when no model credentials exist, `404` when `session_id` is unknown/expired, and `422` on blank questions. (Pinned in Task 6)

---

### Task 1: Repository Scaffold, Config & Dependencies

**Files:**
- Create: `D:\safe-sql-agent\.gitignore`
- Create: `D:\safe-sql-agent\.env.example`
- Create: `D:\safe-sql-agent\requirements.txt`
- Create: `D:\safe-sql-agent\app\__init__.py`
- Create: `D:\safe-sql-agent\app\config.py`
- Test: `D:\safe-sql-agent\tests\test_config.py`

**Interfaces:**
- Produces:
  - `app.config.Settings` (fields: `database_url: str`, `llm_provider: str`, `llm_model: str`, `hf_token: str | None`, `gemini_api_key: str | None`, `groq_api_key: str | None`, `openai_api_key: str | None`, `upload_max_mb: int = 50`, `session_ttl_minutes: int = 60`, `query_timeout_seconds: float = 3.0`, `max_rows: int = 100`, `session_root_dir: str`)
  - `app.config.get_settings() -> Settings`

- [ ] **Step 1: Initialize Git repo, `.gitignore`, `requirements.txt`, `.env.example`, and `.venv`**

Create `.gitignore` (ignoring `.venv/`, `__pycache__/`, `.pytest_cache/`, `.env`, `data/*.db`, `tmp_sessions/`, `.superpowers/`), `requirements.txt` (`fastapi>=0.115.0`, `uvicorn[standard]>=0.32.0`, `python-multipart>=0.0.12`, `sqlglot>=25.0.0`, `smolagents>=1.9.0`, `litellm>=1.55.0`, `huggingface_hub>=0.27.0`, `psycopg[binary]>=3.2.0`, `pydantic-settings>=2.6.0`, `python-dotenv>=1.0.1`, `pytest>=8.3.0`, `httpx>=0.28.0`), and `.env.example`.
Initialize git (`git init -b main`) and create `.venv` (`python -m venv .venv` + `.venv\Scripts\pip install -r requirements.txt`).

- [ ] **Step 2: Write the failing test**

```python
# tests/test_config.py
from app.config import Settings, get_settings


def test_default_settings_values(monkeypatch):
    for key in [
        "DATABASE_URL",
        "LLM_PROVIDER",
        "LLM_MODEL",
        "HF_TOKEN",
        "GEMINI_API_KEY",
        "MAX_ROWS",
        "UPLOAD_MAX_MB",
        "SESSION_TTL_MINUTES",
    ]:
        monkeypatch.delenv(key, raising=False)
    get_settings.cache_clear()
    settings = Settings(_env_file=None)
    assert settings.database_url == "sqlite:///./data/fleet_telemetry.db"
    assert settings.llm_provider == "huggingface"
    assert settings.llm_model == "Qwen/Qwen2.5-72B-Instruct"
    assert settings.max_rows == 100
    assert settings.upload_max_mb == 50
    assert settings.session_ttl_minutes == 60
    assert settings.query_timeout_seconds == 3.0
```

- [ ] **Step 3: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app'`

- [ ] **Step 4: Implement `app/__init__.py` and `app/config.py`**

Implement `Settings(BaseSettings)` using `pydantic_settings.SettingsConfigDict(env_file=".env", extra="ignore")` and `@lru_cache def get_settings() -> Settings`.

- [ ] **Step 5: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_config.py -v`
Expected: PASS (1 passed)

- [ ] **Step 6: Commit**

```powershell
git add .gitignore .env.example requirements.txt app/__init__.py app/config.py tests/test_config.py
git commit -m "chore: initialize project scaffold and settings"
```

---

### Task 2: Layer 1 SQL AST Guardrails (`app/db/guardrails.py`)

**Files:**
- Create: `D:\safe-sql-agent\app\db\__init__.py`
- Create: `D:\safe-sql-agent\app\db\guardrails.py`
- Test: `D:\safe-sql-agent\tests\test_guardrails.py`

**Interfaces:**
- Consumes: none
- Produces:
  - `app.db.guardrails.SQLGuardrailError(ValueError)`
  - `app.db.guardrails.validate_and_rewrite_sql(sql: str, dialect: str = "sqlite", max_rows: int = 100) -> str`

- [ ] **Step 1: Write the failing tests (25+ cases including Review Focus items)**

In `tests/test_guardrails.py`, cover:
- Empty/whitespace SQL raises `SQLGuardrailError`.
- Unparseable/gibberish SQL raises `SQLGuardrailError`.
- Multi-statement injection (`SELECT 1; DROP TABLE vehicles`, `SELECT 1; SELECT 2`) raises `SQLGuardrailError`.
- Trailing semicolon & SQL comments (`SELECT id FROM vehicles;`, `-- lead\nSELECT id FROM vehicles /* tail */`) succeed and emit valid SQL with `LIMIT 100`.
- Comment-obfuscated write (`/* ok */ DELETE FROM vehicles`, `-- safe\nDROP TABLE trips`) raises `SQLGuardrailError`.
- Blocked statements parametrized: `INSERT`, `UPDATE`, `DELETE`, `DROP`, `CREATE`, `ALTER`, `REPLACE`, `PRAGMA`, `ATTACH`, `DETACH`, `MERGE`, `SET`, `USE`, `BEGIN`, `COMMIT`, `ROLLBACK`, `VACUUM`, `REINDEX`, `LOAD DATA`, `COPY`.
- Write inside CTE (`WITH dead AS (DELETE FROM vehicles RETURNING *) SELECT * FROM dead`) raises `SQLGuardrailError`.
- Forbidden SQLite functions (`load_extension`, `writefile`, `edit`, `fts3_tokenizer`, `readfile`) raise `SQLGuardrailError`.
- Valid `SELECT`, `WITH ... SELECT`, and `SELECT ... UNION ALL SELECT ...` succeed.
- `LIMIT` clamping: no `LIMIT` gets `LIMIT 100`; `LIMIT 10` stays `LIMIT 10`; `LIMIT 500` becomes `LIMIT 100`; subquery `SELECT * FROM (SELECT id FROM trips LIMIT 500)` clamps outer `LIMIT` to `100`; `UNION` query clamps outer `LIMIT` to `100` cleanly.
- PostgreSQL dialect normalization (`dialect="postgres"`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_guardrails.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.db'`

- [ ] **Step 3: Implement `app/db/__init__.py` and `app/db/guardrails.py`**

Key design for `validate_and_rewrite_sql(sql: str, dialect: str = "sqlite", max_rows: int = 100) -> str`:
1. Strip whitespace; reject empty input.
2. Parse via `sqlglot.parse(sql, read=dialect)`; filter out trailing `None` expressions produced by a trailing semicolon, and reject if `len(expressions) != 1`.
3. Verify `isinstance(root, (exp.Select, exp.Union))`. (Also allow `exp.Subquery` only if unwrapped, otherwise reject).
4. Walk all nodes via `root.walk()`:
   - Reject any forbidden AST expression classes (`Insert`, `Update`, `Delete`, `Drop`, `Create`, `Alter`, `Command`, `Pragma`, `Attach`, `Detach`, `Merge`, `Set`, `Use`, `Transaction`, `Commit`, `Rollback`, `LoadData`, `Copy`, `Cache`, `Grant`, `Revoke`).
   - Reject `exp.Anonymous` / `exp.Func` whose SQL function name (lowercased) is in `{"load_extension", "writefile", "edit", "fts3_tokenizer", "readfile"}`.
5. Clamp `LIMIT` on the top-level `root`:
   - Inspect `root.args.get("limit")`. If missing, set `root = root.limit(max_rows)`. If present, inspect `limit_expr.expression`; if it is an `exp.Literal` integer `<= max_rows` (and `>= 0`), keep it; otherwise replace with `max_rows` (or wrap in `SELECT * FROM (...) LIMIT max_rows` if limit expression is non-literal).
6. Return `root.sql(dialect=dialect)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_guardrails.py -v`
Expected: PASS (all cases green)

- [ ] **Step 5: Commit**

```powershell
git add app/db/__init__.py app/db/guardrails.py tests/test_guardrails.py
git commit -m "feat: add Layer 1 sqlglot AST guardrails and LIMIT clamping"
```

---

### Task 3: Layer 2 Read-Only Database Engine & Schema Inspector (`app/db/engine.py`)

**Files:**
- Create: `D:\safe-sql-agent\app\db\engine.py`
- Test: `D:\safe-sql-agent\tests\test_engine.py`

**Interfaces:**
- Consumes: `app.db.guardrails.validate_and_rewrite_sql`, `app.db.guardrails.SQLGuardrailError`
- Produces:
  - `app.db.engine.ColumnInfo(BaseModel)`: `name`, `type`, `nullable`, `primary_key`
  - `app.db.engine.ForeignKeyInfo(BaseModel)`: `from_column`, `to_table`, `to_column`
  - `app.db.engine.TableSchema(BaseModel)`: `name`, `row_count`, `columns`, `foreign_keys`
  - `app.db.engine.QueryResult(BaseModel)`: `sql`, `columns`, `rows`, `row_count`, `execution_ms`
  - `app.db.engine.DatabaseExecutionError(RuntimeError)`
  - `app.db.engine.DatabaseEngine` (Protocol/ABC with `dialect: str`, `get_schema() -> list[TableSchema]`, `execute_readonly(sql: str, max_rows: int = 100) -> QueryResult`)
  - `app.db.engine.SQLiteReadOnlyEngine(db_path: Path, query_timeout_seconds: float = 3.0)`
  - `app.db.engine.PostgresReadOnlyEngine(dsn: str, query_timeout_seconds: float = 5.0)`
  - `app.db.engine.create_engine_for_url(database_url: str, query_timeout_seconds: float = 3.0) -> DatabaseEngine`

- [ ] **Step 1: Write the failing tests**

In `tests/test_engine.py`, using temporary SQLite databases (including a Club Manager-shaped `members`/`payments` schema):
- `test_sqlite_schema_inspection`: verifies `TableSchema` returns tables, column names/types/nullable/PK, foreign keys, and accurate row counts.
- `test_sqlite_readonly_executes_valid_select`: returns `QueryResult` with `columns`, `rows` (list of dicts), `row_count`, `execution_ms`, and clamped `LIMIT 100`.
- `test_sqlite_mode_ro_blocks_raw_write`: verifies raw connection opened by `SQLiteReadOnlyEngine._connect()` physically raises `sqlite3.OperationalError` on `CREATE TABLE` / `INSERT` (`PRAGMA query_only = ON` + `?mode=ro`).
- `test_sqlite_timeout_aborts_runaway_cross_join`: creates a table with enough rows (`2000` rows self-cross-joined 3x with `COUNT(*)`) and `query_timeout_seconds=0.05`, asserts `DatabaseExecutionError` mentioning timeout.
- `test_create_engine_for_url_resolves_sqlite_and_rejects_unknown_scheme`: tests `sqlite:///...` and invalid scheme `mysql://...` raising `ValueError`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_engine.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.db.engine'`

- [ ] **Step 3: Implement `app/db/engine.py`**

Implement:
- `SQLiteReadOnlyEngine`: opens `sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True, timeout=5.0, check_same_thread=False)`, runs `PRAGMA query_only = ON;`, installs `conn.set_progress_handler(...)` checking `time.monotonic() - start > query_timeout_seconds` during `execute_readonly`, validates SQL via `validate_and_rewrite_sql(sql, dialect="sqlite", max_rows=max_rows)`, normalizes non-JSON cell types (e.g. `bytes` -> hex/preview string), and closes connection in `finally`.
- `PostgresReadOnlyEngine`: uses `psycopg.connect(dsn)` inside `with conn.cursor() as cur:` executing `BEGIN READ ONLY`, `SET LOCAL statement_timeout = '<ms>ms'`, and `validate_and_rewrite_sql(sql, dialect="postgres", max_rows=max_rows)`, rolling back in `finally` to guarantee zero writes; inspects `information_schema` for `get_schema()`.
- `create_engine_for_url`: supports `sqlite:///...` (resolving relative paths safely) and `postgresql://...` / `postgres://...`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_engine.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```powershell
git add app/db/engine.py tests/test_engine.py
git commit -m "feat: add Layer 2 read-only SQLite/Postgres engine and schema inspector"
```

---

### Task 4: Multi-Database Session Manager & Deterministic Fleet Seed DB

**Files:**
- Create: `D:\safe-sql-agent\app\db\sessions.py`
- Create: `D:\safe-sql-agent\scripts\__init__.py`
- Create: `D:\safe-sql-agent\scripts\seed_fleet_db.py`
- Test: `D:\safe-sql-agent\tests\test_sessions.py`
- Test: `D:\safe-sql-agent\tests\test_seed.py`

**Interfaces:**
- Consumes: `app.config.Settings`, `app.db.engine.DatabaseEngine`, `app.db.engine.SQLiteReadOnlyEngine`, `app.db.engine.create_engine_for_url`
- Produces:
  - `app.db.sessions.SessionValidationError(ValueError)`
  - `app.db.sessions.SessionNotFoundError(KeyError)`
  - `app.db.sessions.SessionUploadLimitError(ValueError)`
  - `app.db.sessions.SessionInfo(BaseModel)`: `session_id`, `filename`, `tables`, `expires_at`
  - `app.db.sessions.DatabaseSessionManager(settings: Settings)` with `get_engine(session_id: str | None) -> DatabaseEngine`, `create_session(filename: str, content: bytes) -> SessionInfo`, `delete_session(session_id: str) -> bool`, `cleanup_expired() -> int`
  - `scripts.seed_fleet_db.seed_fleet_database(db_path: Path, force: bool = False) -> Path`

- [ ] **Step 1: Write the failing tests for sessions and fleet seed**

In `tests/test_sessions.py` (including Review Focus cases):
- `test_default_session_returns_default_engine`
- `test_upload_valid_sqlite_creates_isolated_session_and_lists_tables`
- `test_upload_rejects_non_sqlite_header` (renamed `.txt` with `.db` extension raises `SessionValidationError`)
- `test_upload_rejects_bad_extension` (`.exe` / `.csv` raises `SessionValidationError`)
- `test_upload_rejects_empty_sqlite_zero_tables` (valid SQLite header with 0 user tables raises `SessionValidationError`)
- `test_upload_rejects_oversize_payload` (`upload_max_mb=1` with >1 MB bytes raises `SessionUploadLimitError`)
- `test_upload_sanitizes_path_traversal_filename` (`../../evil.db` stores safely inside temp root as `evil.db`)
- `test_expired_session_is_cleaned_up_and_raises_not_found`
- `test_delete_session_removes_file_and_session`

In `tests/test_seed.py`:
- `test_seed_fleet_database_creates_expected_tables_and_row_counts`: verifies `vehicles` (25), `trips` (~2,500), `fuel_logs` (~2,000), `maintenance_events` (~450), foreign key integrity, and deterministic output across two runs (`random.Random(42)`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_sessions.py tests/test_seed.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `app/db/sessions.py` and `scripts/seed_fleet_db.py`**

Implement:
- `DatabaseSessionManager`: thread-safe (`threading.Lock`) in-memory registry mapping `session_id` -> `_SessionRecord(path, filename, expires_at, engine)`. Validates extension in `{".db", ".sqlite", ".sqlite3"}`, size `<= upload_max_mb * 1024 * 1024`, first 16 bytes `== b"SQLite format 3\x00"`, writes atomically to `session_root_dir/<uuid>/<sanitized_name>`, opens with `SQLiteReadOnlyEngine`, checks `len(engine.get_schema()) >= 1`, cleans up expired sessions on access and via `cleanup_expired()`, and deletes temp dir on delete/expiry/validation failure.
- `seed_fleet_database(db_path: Path, force: bool = False) -> Path`: uses `random.Random(42)` to populate `vehicles` (25), `trips` (2500 over 180 days), `fuel_logs` (2000), `maintenance_events` (450) with realistic synthetic logistics data and `PRAGMA foreign_keys = ON`. Also runnable as `python -m scripts.seed_fleet_db`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_sessions.py tests/test_seed.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```powershell
git add app/db/sessions.py scripts/__init__.py scripts/seed_fleet_db.py tests/test_sessions.py tests/test_seed.py
git commit -m "feat: add multi-DB session manager and deterministic Fleet Telemetry seed"
```

---

### Task 5: LLM Provider Factory, Trace Recorder, Agent Tools & Runner (`app/agent/`)

**Files:**
- Create: `D:\safe-sql-agent\app\agent\__init__.py`
- Create: `D:\safe-sql-agent\app\agent\llm.py`
- Create: `D:\safe-sql-agent\app\agent\trace.py`
- Create: `D:\safe-sql-agent\app\agent\tools.py`
- Create: `D:\safe-sql-agent\app\agent\runner.py`
- Test: `D:\safe-sql-agent\tests\test_agent.py`

**Interfaces:**
- Consumes: `app.config.Settings`, `app.db.engine.DatabaseEngine`, `app.db.engine.QueryResult`, `app.db.guardrails.SQLGuardrailError`, `app.db.engine.DatabaseExecutionError`
- Produces:
  - `app.agent.llm.is_model_configured(settings: Settings) -> bool`
  - `app.agent.llm.build_model(settings: Settings)`
  - `app.agent.trace.TraceRecorder` (tracks `sql_executed`, `columns`, `rows`, `row_count`, `execution_ms`, `chart_spec`, `steps_used`)
  - `app.agent.tools.build_agent_tools(engine: DatabaseEngine, trace: TraceRecorder, max_rows: int = 100) -> list`
  - `app.agent.runner.AgentResponse(BaseModel)`: `answer`, `sql_executed`, `columns`, `rows`, `row_count`, `execution_ms`, `chart_spec`, `steps_used`, `duration_ms`
  - `app.agent.runner.run_analyst_agent(question: str, engine: DatabaseEngine, model: Any, max_steps: int = 6, max_rows: int = 100) -> AgentResponse`

- [ ] **Step 1: Write the failing tests**

In `tests/test_agent.py` (offline using a real temporary SQLite DB and a fake `smolagents`-compatible model or fake `ToolCallingAgent` hook):
- `test_is_model_configured_for_huggingface_and_litellm`: verifies `True`/`False` based on `HF_TOKEN`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`.
- `test_tools_get_database_schema_formats_tables_and_columns`: verifies real schema output from `get_database_schema()`.
- `test_tools_run_safe_sql_records_trace_and_blocks_writes`: verifies valid `SELECT` populates `trace`, while `DROP TABLE` returns an `"ERROR: ..."` string without modifying DB or raising unhandled exceptions.
- `test_tools_create_chart_validates_result_and_columns` (Review Focus): calling `create_chart` before `run_safe_sql` returns `"ERROR: ..."` (no `KeyError`); calling with unknown column returns `"ERROR: ..."`; calling with valid `bar`/`line`/`pie`/`scatter` saves valid Plotly `{"data": [...], "layout": {...}}` onto `trace.chart_spec`.
- `test_run_analyst_agent_uses_tool_calling_agent_and_returns_trace`: passes a deterministic stub model/agent verifying `AgentResponse` captures `answer`, `sql_executed`, `columns`, `rows`, `chart_spec`, `steps_used`, and `duration_ms`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_agent.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.agent'`

- [ ] **Step 3: Implement `app/agent/` modules**

Implement:
- `llm.py`: `is_model_configured(settings)` checks provider credentials (`huggingface` -> `hf_token`; `litellm` -> matching provider key based on `llm_model` prefix or any set key). `build_model(settings)` instantiates `smolagents.InferenceClientModel(model_id=settings.llm_model, token=settings.hf_token)` or `smolagents.LiteLLMModel(model_id=settings.llm_model, ...)`.
- `trace.py`: `TraceRecorder` dataclass with `record_query(result: QueryResult)` and `record_chart(spec: dict)`.
- `tools.py`: `build_agent_tools(engine, trace, max_rows)` creates 3 `@smolagents.tool` closures: `get_database_schema() -> str`, `run_safe_sql(sql: str) -> str`, `create_chart(chart_type: str, title: str, x_column: str, y_column: str, series_label: str = "") -> str`.
- `runner.py`: builds `ToolCallingAgent(tools=tools, model=model, max_steps=max_steps, instructions=...)`, runs `agent.run(question)`, extracts `steps_used` from `len(agent.memory.steps)` safely, and builds `AgentResponse`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_agent.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```powershell
git add app/agent/__init__.py app/agent/llm.py app/agent/trace.py app/agent/tools.py app/agent/runner.py tests/test_agent.py
git commit -m "feat: add smolagents ToolCallingAgent runner, tools, trace, and LLM factory"
```

---

### Task 6: FastAPI Application & Single-Page Web UI (`app/main.py`, `app/static/index.html`)

**Files:**
- Create: `D:\safe-sql-agent\app\main.py`
- Create: `D:\safe-sql-agent\app\static\index.html`
- Test: `D:\safe-sql-agent\tests\test_api.py`

**Interfaces:**
- Consumes: `app.config`, `app.db.sessions`, `app.agent.llm`, `app.agent.runner`, `scripts.seed_fleet_db`
- Produces:
  - `app.main.create_app(settings: Settings | None = None) -> FastAPI`
  - `app.main.app: FastAPI`
  - Routes:
    - `GET /` -> `index.html`
    - `GET /health` -> `{ status, model_configured, llm_provider, llm_model, default_database }`
    - `GET /schema?session_id=...` -> `{ session_id, dialect, tables }`
    - `POST /db/upload` -> `{ session_id, filename, tables, expires_at }`
    - `DELETE /db/session/{session_id}` -> `{ deleted: true, session_id }`
    - `POST /ask` -> `AgentResponse`

- [ ] **Step 1: Write the failing API tests**

In `tests/test_api.py` (using FastAPI `TestClient`, temp Fleet DB, and mocked `run_analyst_agent` / unconfigured model):
- `test_health_reports_unconfigured_model_when_no_token`: `/health` returns 200 with `model_configured: false`.
- `test_ask_returns_503_when_model_unconfigured`: `/ask` returns 503 with setup instructions.
- `test_ask_rejects_empty_question_422` and `test_ask_rejects_unknown_session_404`.
- `test_schema_returns_fleet_tables_and_columns`: `/schema` returns 200 with `vehicles`, `trips`, `fuel_logs`, `maintenance_events`.
- `test_upload_and_delete_sqlite_db_lifecycle`: uploads a real temporary `.db` (Club Manager-shaped schema), queries `/schema?session_id=...`, then `DELETE /db/session/{session_id}`, then `/schema?session_id=...` returns 404.
- `test_upload_rejects_fake_db_400` and `test_upload_rejects_oversize_413`.
- `test_ask_executes_agent_and_returns_structured_payload`: with `app.dependency_overrides` or monkeypatched `build_model` + `run_analyst_agent`, verifies 200 response with `answer`, `sql_executed`, `columns`, `rows`, `chart_spec`, `duration_ms`.
- `test_root_serves_html_dashboard`: `GET /` returns 200 `text/html` containing expected app title and upload/ask controls.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_api.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.main'`

- [ ] **Step 3: Implement `app/main.py` and `app/static/index.html`**

Implement:
- `app/main.py`: `create_app(settings=None)` with FastAPI lifespan that auto-seeds `data/fleet_telemetry.db` when `database_url` targets it and the file does not exist; runs blocking `/ask` agent work via `await anyio.to_thread.run_sync(...)`; handles `SessionValidationError` -> `400`, `SessionUploadLimitError` -> `413`, `SessionNotFoundError` -> `404`, unconfigured LLM -> `503`.
- `app/static/index.html`: clean, high-craft single-page analyst dashboard (Tailwind + Plotly via CDN, accessible HTML table fallback when chart is absent or Plotly CDN fails):
  - Header with active database pill (**Fleet Telemetry (Default)** or uploaded `.db` filename + Reset button) and **Upload SQLite `.db`** button.
  - Collapsible/side Schema Explorer displaying active tables, row counts, and columns.
  - Prompt composer with one-click Fleet sample prompts (or generic SQL prompts when a custom DB is uploaded).
  - Answer card with plain-English insight, interactive Plotly chart container, preview data table, execution badge (`duration_ms`, `row_count`, `steps_used`), and collapsible **"Executed Read-Only SQL"** block with Copy button.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_api.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```powershell
git add app/main.py app/static/index.html tests/test_api.py
git commit -m "feat: add FastAPI endpoints and single-page analyst dashboard"
```

---

### Task 7: Dockerfile, README (Hugging Face Spaces), and Full Verification

**Files:**
- Create: `D:\safe-sql-agent\Dockerfile`
- Create: `D:\safe-sql-agent\README.md`

- [ ] **Step 1: Create `Dockerfile` and `README.md`**

- `Dockerfile`: `python:3.12-slim`, creates non-root user `appuser` (`uid 1000`), installs `requirements.txt`, copies project, runs `python -m scripts.seed_fleet_db` during build (and runtime lifespan also guards), exposes `7860`, runs `uvicorn app.main:app --host 0.0.0.0 --port 7860`.
- `README.md`: includes Hugging Face Spaces YAML frontmatter (`title`, `emoji`, `colorFrom`, `colorTo`, `sdk: docker`, `app_port: 7860`, `pinned: false`), architecture overview, two-layer SQL security explanation, local quickstart, env vars (`HF_TOKEN`, `LLM_PROVIDER`, `LLM_MODEL`, `DATABASE_URL`), and `.db` upload instructions (including Club Manager `club.db` compatibility).

- [ ] **Step 2: Run full `pytest` suite and verify live local server + UI smoke test**

Run:
1. `.\.venv\Scripts\python.exe -m pytest -v` — verify every test across all 6 test files passes.
2. Start `uvicorn app.main:app --port 7860` briefly or inspect `/` and `/health` and `/schema` live via browser/client to confirm auto-seeding and UI rendering work end-to-end.

- [ ] **Step 3: Commit**

```powershell
git add Dockerfile README.md
git commit -m "docs: add Dockerfile for Hugging Face Spaces and project README"
```


---

## Addendum: E-Commerce Orders Default Dataset, Sensitive Table Blocking, PII Toggle & Guardrail Demo

### Delta Scope
1. **Default Database (`data/ecommerce_demo.db`):**
   - Replace `scripts/seed_fleet_db.py` / `data/fleet_telemetry.db` with `scripts/seed_ecommerce_db.py` / `data/ecommerce_demo.db` (default `DATABASE_URL=sqlite:///./data/ecommerce_demo.db`).
   - Tables (`random.Random(42)` deterministic across 6 months):
     - `customers` (200 rows): `id`, `full_name`, `email`, `city`, `state`, `signup_date`, `segment` (`'New'`, `'Regular'`, `'VIP'`)
     - `products` (40 rows): `id`, `sku`, `name`, `category` (`'Electronics'`, `'Apparel'`, `'Home'`, `'Fitness'`, `'Accessories'`), `unit_price`, `cost_price`, `stock_qty`
     - `orders` (3,000 rows): `id`, `customer_id`, `product_id`, `quantity`, `unit_price`, `discount_amount`, `total_amount`, `payment_mode` (`'UPI'`, `'Card'`, `'COD'`, `'NetBanking'`), `order_status` (`'Delivered'`, `'Shipped'`, `'Processing'`, `'Cancelled'`, `'Returned'`), `ordered_at`
     - `returns` (350 rows): `id`, `order_id`, `reason` (`'Defective'`, `'Wrong Size'`, `'Late Delivery'`, `'Changed Mind'`, `'Damaged'`), `refund_amount`, `refund_status` (`'Processed'`, `'Pending'`, `'Rejected'`), `returned_at`
2. **Sensitive Table Blocking (`owner_credentials` + configurable `blocked_tables`):**
   - `app/db/guardrails.py`: `validate_and_rewrite_sql(..., blocked_tables: Iterable[str] = DEFAULT_BLOCKED_TABLES)` blocks any `exp.Table` whose name (case-insensitive) matches `owner_credentials` (and default sensitive names: `owner_credentials`, `user_credentials`, `credentials`, `secrets`, `api_keys`) — including schema-qualified references like `main.owner_credentials` or subqueries/CTEs.
   - `app/db/engine.py`: `get_schema(..., hide_pii: bool = False)` excludes any table in `blocked_tables` from schema inspection so uploaded DBs like Club Manager's `club.db` never expose `owner_credentials`.
3. **Optional "Hide PII columns (email/mobile)" Toggle:**
   - `PII_COLUMN_NAMES = {"email", "mobile", "phone", "phone_number", "mobile_number"}` (plus suffix/exact match helper).
   - `GET /schema?session_id=...&hide_pii=true|false` omits PII columns from returned `TableSchema.columns` when `hide_pii=True`.
   - `POST /ask` accepts `hide_pii: bool = False`, passes `hide_pii` into `build_agent_tools` (`get_database_schema` omits PII columns and `run_safe_sql` redacts PII column values to `"***REDACTED***"` when `hide_pii=True`).
4. **Live "Test Safety Guardrail" Demo Endpoint & UI (`POST /guardrail-test`):**
   - Accepts `{ "sql": "DROP TABLE orders;", "session_id": "..." }` (defaults to `"DROP TABLE orders;"`), validates through Layer 1 (`validate_and_rewrite_sql`) without needing an LLM key, and returns `{ allowed: bool, blocked_layer: str | None, reason: str, sql: str, rewritten_sql: str | None }`.
   - UI includes a **"Test Safety Guardrail"** button (alongside a preset/editable SQL input or quick `DROP TABLE orders;` demo trigger) showing the live blocked response.
5. **Default Sample Prompts in UI:**
   - `Which product categories generate the highest revenue and highest return rate?`
   - `Show monthly revenue and order count over the last 6 months.`
   - `What are the top 10 cities by total order value?`
   - `Compare revenue and order count across payment modes (UPI, Card, COD, NetBanking).`

### Delta Tasks
- **Task 8:** Update `app/config.py`, `.env.example`, and create `scripts/seed_ecommerce_db.py` (removing `scripts/seed_fleet_db.py` / `tests/test_seed.py` fleet references) with deterministic tests in `tests/test_seed.py`.
- **Task 9:** Add `blocked_tables` enforcement in `app/db/guardrails.py` & `app/db/engine.py`, and `hide_pii` filtering/redaction in `app/db/engine.py` & `app/agent/tools.py` & `app/agent/runner.py`, tested in `tests/test_guardrails.py`, `tests/test_engine.py`, and `tests/test_agent.py`.
- **Task 10:** Update `app/main.py` (`_auto_seed_default_db_if_needed`, `hide_pii` query/body params, `POST /guardrail-test`) and `app/static/index.html` (E-Commerce branding, 4 sample prompts, `Hide PII columns (email/mobile)` toggle, and `Test Safety Guardrail` button + result card), tested in `tests/test_api.py`.
- **Task 11:** Update `Dockerfile` and `README.md` for `ecommerce_demo.db`, run full `pytest`, restart live server, and verify in browser.
