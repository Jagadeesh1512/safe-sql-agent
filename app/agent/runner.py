from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel
from smolagents import ToolCallingAgent
from smolagents.memory import ActionStep

from app.agent.tools import build_agent_tools
from app.agent.trace import TraceRecorder
from app.db.engine import DatabaseEngine

ANALYST_INSTRUCTIONS = """You are a careful read-only SQL & Data Analyst.
Follow these rules strictly:
1. Call `get_database_schema` first so you only reference real tables and columns.
2. Call `run_safe_sql` with a single read-only SELECT, WITH...SELECT, or UNION query. Never attempt INSERT, UPDATE, DELETE, DROP, ALTER, PRAGMA, or ATTACH.
3. If `run_safe_sql` returns a syntax or column error, inspect the message and self-correct with another `run_safe_sql` call. If a user asks you to modify or delete data, refuse clearly without bypassing guardrails.
4. Whenever the query returns 2 or more comparable rows suitable for visualization, call `create_chart` once using exact column names from the query result.
5. Never invent numbers, rows, or facts not present in `run_safe_sql` output. Summarize your findings concisely in plain English."""


class AgentResponse(BaseModel):
    answer: str
    sql_executed: str | None = None
    columns: list[str] = []
    rows: list[dict[str, Any]] = []
    row_count: int = 0
    execution_ms: float = 0.0
    chart_spec: dict[str, Any] | None = None
    steps_used: int = 0
    duration_ms: float = 0.0


def run_analyst_agent(
    question: str,
    engine: DatabaseEngine,
    model: Any,
    max_steps: int = 6,
    max_rows: int = 100,
    hide_pii: bool = False,
) -> AgentResponse:
    """Run an isolated per-request ToolCallingAgent against the active database engine."""
    start = time.monotonic()
    trace = TraceRecorder()
    tools = build_agent_tools(
        engine=engine,
        trace=trace,
        max_rows=max_rows,
        hide_pii=hide_pii,
    )
    agent = ToolCallingAgent(
        tools=tools,
        model=model,
        max_steps=max_steps,
        instructions=ANALYST_INSTRUCTIONS,
    )
    raw_answer = agent.run(question)
    duration_ms = round((time.monotonic() - start) * 1000.0, 2)
    raw_steps = getattr(getattr(agent, "memory", None), "steps", []) or []
    steps_used = sum(1 for step in raw_steps if isinstance(step, ActionStep))

    return AgentResponse(
        answer=str(raw_answer) if raw_answer is not None else "",
        sql_executed=trace.sql_executed,
        columns=trace.columns,
        rows=trace.rows,
        row_count=trace.row_count,
        execution_ms=trace.execution_ms,
        chart_spec=trace.chart_spec,
        steps_used=steps_used,
        duration_ms=duration_ms,
    )
