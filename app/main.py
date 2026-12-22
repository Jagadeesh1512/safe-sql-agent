from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import anyio
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agent.llm import build_model, is_model_configured
from app.agent.runner import AgentResponse, run_analyst_agent
from app.config import Settings, get_settings
from app.db.engine import DatabaseExecutionError, TableSchema, resolve_sqlite_path
from app.db.guardrails import SQLGuardrailError
from app.db.sessions import (
    DatabaseSessionManager,
    SessionInfo,
    SessionNotFoundError,
    SessionUploadLimitError,
    SessionValidationError,
)
from scripts.seed_ecommerce_db import seed_ecommerce_database

STATIC_DIR = Path(__file__).resolve().parent / "static"


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None
    hide_pii: bool = False


class GuardrailTestRequest(BaseModel):
    sql: str = Field(default="DROP TABLE orders;", min_length=1, max_length=2000)
    session_id: str | None = None
    hide_pii: bool = False


class GuardrailTestResponse(BaseModel):
    allowed: bool
    sql: str
    rewritten_sql: str | None = None
    blocked_layer: str | None = None
    reason: str
    row_count: int = 0


class SchemaResponse(BaseModel):
    session_id: str | None = None
    dialect: str
    hide_pii: bool = False
    tables: list[TableSchema]


class HealthResponse(BaseModel):
    status: str
    model_configured: bool
    llm_provider: str
    llm_model: str
    default_database: str


class DeleteSessionResponse(BaseModel):
    deleted: bool
    session_id: str


def _missing_credentials_message(settings: Settings) -> str:
    if settings.llm_provider == "huggingface":
        return (
            "LLM model is not configured. Set HF_TOKEN in your environment or "
            "Hugging Face Space Secrets (default model: "
            f"{settings.llm_model})."
        )
    return (
        "LLM model is not configured for LiteLLM. Set GEMINI_API_KEY, GROQ_API_KEY, "
        f"or OPENAI_API_KEY matching LLM_MODEL='{settings.llm_model}'."
    )


def _auto_seed_default_db_if_needed(settings: Settings) -> None:
    if not settings.database_url.startswith("sqlite:///"):
        return
    db_path = resolve_sqlite_path(settings.database_url)
    if db_path.name == "ecommerce_demo.db" and not db_path.exists():
        seed_ecommerce_database(db_path)


def create_app(settings: Settings | None = None) -> FastAPI:
    active_settings = settings or get_settings()
    session_manager = DatabaseSessionManager(active_settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _auto_seed_default_db_if_needed(active_settings)
        yield

    application = FastAPI(
        title="Safe SQL & Data Analyst Agent",
        version="1.0.0",
        description="Read-only natural-language SQL analyst with AST guardrails and Plotly charts.",
        lifespan=lifespan,
    )
    application.state.settings = active_settings
    application.state.session_manager = session_manager

    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    async def serve_dashboard() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_configured=is_model_configured(active_settings),
            llm_provider=active_settings.llm_provider,
            llm_model=active_settings.llm_model,
            default_database=active_settings.database_url.split(":///")[0]
            if ":///" in active_settings.database_url
            else "postgresql",
        )

    @application.get("/schema", response_model=SchemaResponse)
    async def get_schema(
        session_id: str | None = Query(default=None),
        hide_pii: bool = Query(default=False),
    ) -> SchemaResponse:
        try:
            engine = session_manager.get_engine(session_id)
            tables = await anyio.to_thread.run_sync(engine.get_schema, hide_pii)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (FileNotFoundError, DatabaseExecutionError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return SchemaResponse(
            session_id=session_id,
            dialect=engine.dialect,
            hide_pii=hide_pii,
            tables=tables,
        )

    @application.post("/guardrail-test", response_model=GuardrailTestResponse)
    async def test_safety_guardrail(payload: GuardrailTestRequest) -> GuardrailTestResponse:
        try:
            engine = session_manager.get_engine(payload.session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (FileNotFoundError, DatabaseExecutionError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        def _probe_sql() -> GuardrailTestResponse:
            try:
                res = engine.execute_readonly(
                    payload.sql,
                    max_rows=active_settings.max_rows,
                    hide_pii=payload.hide_pii,
                )
            except SQLGuardrailError as exc:
                return GuardrailTestResponse(
                    allowed=False,
                    sql=payload.sql,
                    blocked_layer="Layer 1 (sqlglot AST)",
                    reason=str(exc),
                )
            except DatabaseExecutionError as exc:
                return GuardrailTestResponse(
                    allowed=False,
                    sql=payload.sql,
                    blocked_layer="Layer 2 (Read-Only Engine)",
                    reason=str(exc),
                )

            return GuardrailTestResponse(
                allowed=True,
                sql=payload.sql,
                rewritten_sql=res.sql,
                reason=f"Allowed read-only query; returned {res.row_count} row(s).",
                row_count=res.row_count,
            )

        return await anyio.to_thread.run_sync(_probe_sql)

    @application.post("/db/upload", response_model=SessionInfo)
    async def upload_database(file: UploadFile = File(...)) -> SessionInfo:
        max_bytes = session_manager.max_upload_bytes
        chunks: list[bytes] = []
        total_read = 0
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploaded file exceeds the {active_settings.upload_max_mb} MB limit.",
                )
            chunks.append(chunk)
        content = b"".join(chunks)

        try:
            return await anyio.to_thread.run_sync(
                session_manager.create_session,
                file.filename or "uploaded.db",
                content,
            )
        except SessionUploadLimitError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except SessionValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.delete("/db/session/{session_id}", response_model=DeleteSessionResponse)
    async def delete_session(session_id: str) -> DeleteSessionResponse:
        deleted = session_manager.delete_session(session_id)
        return DeleteSessionResponse(deleted=deleted, session_id=session_id)

    @application.post("/ask", response_model=AgentResponse)
    async def ask_question(payload: AskRequest) -> AgentResponse:
        question = payload.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="Question must not be empty.")

        if not is_model_configured(active_settings):
            raise HTTPException(
                status_code=503,
                detail=_missing_credentials_message(active_settings),
            )

        try:
            engine = session_manager.get_engine(payload.session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (FileNotFoundError, DatabaseExecutionError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        def _execute_agent() -> AgentResponse:
            model = build_model(active_settings)
            return run_analyst_agent(
                question=question,
                engine=engine,
                model=model,
                max_steps=6,
                max_rows=active_settings.max_rows,
                hide_pii=payload.hide_pii,
            )

        try:
            return await anyio.to_thread.run_sync(_execute_agent)
        except Exception as exc:  # noqa: BLE001 - surface clean upstream LLM/agent errors
            msg = str(exc)
            if "ServiceUnavailableError" in msg or "UNAVAILABLE" in msg or '"code": 503' in msg:
                raise HTTPException(
                    status_code=503,
                    detail="Upstream LLM provider is temporarily overloaded (503). Please retry in a few seconds.",
                ) from exc
            raise HTTPException(
                status_code=502,
                detail=f"Analyst agent failed to complete request: {exc}",
            ) from exc

    return application


app = create_app()
