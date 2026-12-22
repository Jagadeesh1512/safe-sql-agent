from __future__ import annotations

import json
from typing import Any

from smolagents import tool

from app.agent.trace import TraceRecorder
from app.db.engine import DatabaseEngine, DatabaseExecutionError
from app.db.guardrails import SQLGuardrailError

SUPPORTED_CHART_TYPES = frozenset({"bar", "line", "pie", "scatter"})


def build_agent_tools(
    engine: DatabaseEngine,
    trace: TraceRecorder,
    max_rows: int = 100,
    hide_pii: bool = False,
) -> list[Any]:
    """Create isolated per-request @tool closures bound to one DB engine and trace."""

    @tool
    def get_database_schema() -> str:
        """Inspect all tables, columns, primary keys, foreign keys, and row counts in the active database."""
        tables = engine.get_schema(hide_pii=hide_pii)
        if not tables:
            return "No user tables found in the active database."

        lines: list[str] = [f"Dialect: {engine.dialect}", f"Tables ({len(tables)}):"]
        for tbl in tables[:40]:
            col_desc = ", ".join(
                f"{col.name} ({col.type}{', PK' if col.primary_key else ''}{', NOT NULL' if not col.nullable else ''})"
                for col in tbl.columns[:50]
            )
            lines.append(f"- {tbl.name} (~{tbl.row_count} rows): {col_desc}")
            for fk in tbl.foreign_keys:
                lines.append(
                    f"    FK: {tbl.name}.{fk.from_column} -> {fk.to_table}.{fk.to_column}"
                )
        return "\n".join(lines)

    @tool
    def run_safe_sql(sql: str) -> str:
        """Validate and execute a read-only SELECT SQL query (max 100 rows) and return JSON rows.

        Args:
            sql: A single read-only SELECT, WITH...SELECT, or UNION query using valid table/column names.
        """
        try:
            result = engine.execute_readonly(sql, max_rows=max_rows, hide_pii=hide_pii)
        except SQLGuardrailError as exc:
            return f"ERROR: SQL guardrail rejected query: {exc}"
        except DatabaseExecutionError as exc:
            return f"ERROR: SQL execution failed: {exc}"

        trace.record_query(result)
        preview_rows = result.rows[:50]
        payload = {
            "executed_sql": result.sql,
            "columns": result.columns,
            "row_count": result.row_count,
            "execution_ms": result.execution_ms,
            "rows": preview_rows,
            "truncated_for_llm": result.row_count > len(preview_rows),
        }
        return json.dumps(payload, default=str)

    @tool
    def create_chart(
        chart_type: str,
        title: str,
        x_column: str,
        y_column: str,
        series_label: str = "",
    ) -> str:
        """Create an interactive Plotly chart from the most recent run_safe_sql query result.

        Args:
            chart_type: One of "bar", "line", "pie", or "scatter".
            title: Short descriptive chart title.
            x_column: Column name from the latest query result for the X axis (or pie labels).
            y_column: Numeric column name from the latest query result for the Y axis (or pie values).
            series_label: Optional legend label for the plotted series.
        """
        kind = (chart_type or "").strip().lower()
        if kind not in SUPPORTED_CHART_TYPES:
            return (
                f"ERROR: Unsupported chart_type '{chart_type}'. "
                f"Choose one of: {', '.join(sorted(SUPPORTED_CHART_TYPES))}."
            )

        if trace.sql_executed is None or not trace.rows:
            return "ERROR: Execute run_safe_sql with at least one returned row before calling create_chart."

        if x_column not in trace.columns:
            return (
                f"ERROR: x_column '{x_column}' not found in latest query columns {trace.columns}."
            )
        if y_column not in trace.columns:
            return (
                f"ERROR: y_column '{y_column}' not found in latest query columns {trace.columns}."
            )

        x_vals = [row.get(x_column) for row in trace.rows]
        y_vals = [row.get(y_column) for row in trace.rows]
        label = (series_label or "").strip() or y_column

        if kind == "pie":
            trace_obj: dict[str, Any] = {
                "type": "pie",
                "labels": x_vals,
                "values": y_vals,
                "hole": 0.35,
            }
            layout: dict[str, Any] = {
                "title": {"text": title},
                "margin": {"t": 48, "r": 24, "b": 36, "l": 24},
            }
        else:
            if kind == "bar":
                trace_obj = {"type": "bar", "x": x_vals, "y": y_vals, "name": label}
            elif kind == "line":
                trace_obj = {
                    "type": "scatter",
                    "mode": "lines+markers",
                    "x": x_vals,
                    "y": y_vals,
                    "name": label,
                }
            else:
                trace_obj = {
                    "type": "scatter",
                    "mode": "markers",
                    "x": x_vals,
                    "y": y_vals,
                    "name": label,
                }
            layout = {
                "title": {"text": title},
                "xaxis": {"title": {"text": x_column}, "automargin": True},
                "yaxis": {"title": {"text": y_column}, "automargin": True},
                "margin": {"t": 48, "r": 24, "b": 56, "l": 56},
            }

        trace.record_chart({"data": [trace_obj], "layout": layout})
        return f"Chart created ({kind}: '{title}' plotting {y_column} vs {x_column})."

    return [get_database_schema, run_safe_sql, create_chart]
