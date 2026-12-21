from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.db.engine import QueryResult


@dataclass
class TraceRecorder:
    """Per-request execution trace capturing authoritative SQL results and chart specs."""

    sql_executed: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    row_count: int = 0
    execution_ms: float = 0.0
    chart_spec: dict[str, Any] | None = None

    def record_query(self, result: QueryResult) -> None:
        self.sql_executed = result.sql
        self.columns = list(result.columns)
        self.rows = list(result.rows)
        self.row_count = result.row_count
        self.execution_ms = result.execution_ms
        # Clear any stale chart tied to an earlier query
        self.chart_spec = None

    def record_chart(self, spec: dict[str, Any]) -> None:
        self.chart_spec = spec
