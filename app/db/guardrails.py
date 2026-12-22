from __future__ import annotations

from collections.abc import Iterable

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError


class SQLGuardrailError(ValueError):
    """Raised when a SQL query violates read-only AST guardrails."""


_FORBIDDEN_NODE_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Create",
    "Alter",
    "Command",
    "Pragma",
    "Attach",
    "Detach",
    "Merge",
    "Set",
    "Use",
    "Transaction",
    "Commit",
    "Rollback",
    "LoadData",
    "Copy",
    "Cache",
    "Grant",
    "Revoke",
    "Replace",
    "TruncateTable",
    "Lock",
    "Into",
)

_FORBIDDEN_NODE_TYPES: tuple[type[exp.Expression], ...] = tuple(
    node_cls
    for name in _FORBIDDEN_NODE_NAMES
    if (node_cls := getattr(exp, name, None)) is not None and isinstance(node_cls, type)
)

_ALLOWED_ROOT_TYPES: tuple[type[exp.Expression], ...] = tuple(
    node_cls
    for name in ("Select", "Union", "Intersect", "Except")
    if (node_cls := getattr(exp, name, None)) is not None and isinstance(node_cls, type)
)

_FORBIDDEN_FUNCTIONS = frozenset(
    {
        "load_extension",
        "writefile",
        "edit",
        "fts3_tokenizer",
        "readfile",
        "randomblob",
        "zeroblob",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_sleep",
        "lo_import",
        "lo_export",
        "set_config",
        "dblink",
        "nextval",
        "setval",
    }
)

DEFAULT_BLOCKED_TABLES = frozenset(
    {
        "owner_credentials",
        "user_credentials",
        "credentials",
        "secrets",
        "api_keys",
    }
)

PII_COLUMN_NAMES = frozenset(
    {
        "email",
        "email_address",
        "mobile",
        "mobile_number",
        "phone",
        "phone_number",
    }
)


def is_pii_column(col_name: str) -> bool:
    """Return True if a column name represents email/mobile PII."""
    normalized = (col_name or "").strip().lower()
    return normalized in PII_COLUMN_NAMES or normalized.endswith(
        ("_email", "_mobile", "_phone")
    )


def _extract_function_name(node: exp.Expression) -> str | None:
    if isinstance(node, exp.Anonymous):
        return (node.name or "").strip().lower()
    if isinstance(node, exp.Func):
        sql_name = getattr(node, "sql_name", None)
        if callable(sql_name):
            return str(sql_name()).strip().lower()
        return type(node).__name__.strip().lower()
    return None


def _clamp_limit(root: exp.Expression, max_rows: int) -> exp.Expression:
    limit_node = root.args.get("limit")
    if limit_node is None:
        return root.limit(max_rows)

    limit_expr = getattr(limit_node, "expression", None)
    if isinstance(limit_expr, exp.Literal) and not limit_expr.is_string:
        try:
            requested = int(limit_expr.this)
            if 0 <= requested <= max_rows:
                return root
        except (TypeError, ValueError):
            pass

    return root.limit(max_rows)


def validate_and_rewrite_sql(
    sql: str,
    dialect: str = "sqlite",
    max_rows: int = 100,
    blocked_tables: Iterable[str] | None = None,
    hide_pii: bool = False,
) -> str:
    """Validate SQL against read-only AST rules and enforce an outer LIMIT."""
    if not isinstance(sql, str) or not sql.strip():
        raise SQLGuardrailError("SQL query must be a non-empty string.")

    active_blocked_tables = (
        frozenset(t.strip().lower() for t in blocked_tables if t and t.strip())
        if blocked_tables is not None
        else DEFAULT_BLOCKED_TABLES
    )

    try:
        parsed_list = sqlglot.parse(sql, read=dialect)
    except SqlglotError as exc:
        raise SQLGuardrailError(f"Invalid SQL syntax: {exc}") from exc

    statements = [
        stmt
        for stmt in parsed_list
        if stmt is not None and not isinstance(stmt, exp.Semicolon)
    ]
    if len(statements) == 0:
        raise SQLGuardrailError("SQL query contains no executable statement.")
    if len(statements) > 1:
        raise SQLGuardrailError("Multiple SQL statements are not allowed.")

    root = statements[0]
    if not isinstance(root, _ALLOWED_ROOT_TYPES):
        raise SQLGuardrailError(
            f"Only SELECT/UNION queries are permitted; got {type(root).__name__}."
        )

    for node in root.walk():
        if isinstance(node, _FORBIDDEN_NODE_TYPES):
            raise SQLGuardrailError(
                f"Forbidden SQL operation detected: {type(node).__name__}."
            )
        if isinstance(node, exp.Table):
            table_name = (node.name or "").strip().lower()
            if table_name.startswith("pragma_"):
                raise SQLGuardrailError(
                    f"Forbidden SQLite PRAGMA table function detected: {table_name}."
                )
            if table_name in active_blocked_tables:
                raise SQLGuardrailError(
                    f"Access to restricted sensitive table '{table_name}' is blocked."
                )
        if hide_pii and isinstance(node, exp.Column):
            col_name = (node.name or "").strip()
            if col_name and is_pii_column(col_name):
                raise SQLGuardrailError(
                    f"Access to PII column '{col_name}' is blocked while Hide PII mode is enabled."
                )
        func_name = _extract_function_name(node)
        if func_name and (
            func_name.startswith("pragma_") or func_name in _FORBIDDEN_FUNCTIONS
        ):
            raise SQLGuardrailError(f"Forbidden SQL function detected: {func_name}.")

    bounded = _clamp_limit(root, max_rows=max_rows)
    return bounded.sql(dialect=dialect)
