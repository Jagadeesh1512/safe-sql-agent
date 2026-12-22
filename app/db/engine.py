from __future__ import annotations

import sqlite3
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.db.guardrails import (
    DEFAULT_BLOCKED_TABLES,
    PII_COLUMN_NAMES,
    is_pii_column,
    validate_and_rewrite_sql,
)


class DatabaseExecutionError(RuntimeError):
    """Raised when a read-only SQL query fails or times out during execution."""


class ColumnInfo(BaseModel):
    name: str
    type: str
    nullable: bool
    primary_key: bool


class ForeignKeyInfo(BaseModel):
    from_column: str
    to_table: str
    to_column: str


class TableSchema(BaseModel):
    name: str
    row_count: int
    columns: list[ColumnInfo]
    foreign_keys: list[ForeignKeyInfo] = []


class QueryResult(BaseModel):
    sql: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    execution_ms: float


def _quote_ident(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _sanitize_cell(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        preview = raw[:32].hex()
        suffix = "..." if len(raw) > 32 else ""
        return f"<bytes:{len(raw)} 0x{preview}{suffix}>"
    return value


class DatabaseEngine(ABC):
    """Abstract read-only database engine."""

    dialect: str

    @abstractmethod
    def get_schema(self, hide_pii: bool = False) -> list[TableSchema]:
        """Inspect and return table schemas for the active database."""

    @abstractmethod
    def execute_readonly(
        self,
        sql: str,
        max_rows: int = 100,
        hide_pii: bool = False,
    ) -> QueryResult:
        """Validate SQL and execute it strictly read-only."""


class SQLiteReadOnlyEngine(DatabaseEngine):
    """Read-only SQLite engine enforcing URI ?mode=ro, query_only, and timeout."""

    dialect = "sqlite"

    def __init__(self, db_path: Path, query_timeout_seconds: float = 3.0) -> None:
        self.db_path = Path(db_path)
        self.query_timeout_seconds = query_timeout_seconds

    def _connect(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise FileNotFoundError(f"SQLite database file not found: {self.db_path}")
        uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0, check_same_thread=False)
        try:
            conn.execute("PRAGMA query_only = ON;")
        except Exception:
            conn.close()
            raise
        return conn

    def get_schema(self, hide_pii: bool = False) -> list[TableSchema]:
        conn = self._connect()
        start = time.monotonic()

        def _progress_check() -> int:
            if (time.monotonic() - start) > self.query_timeout_seconds:
                return 1
            return 0

        conn.set_progress_handler(_progress_check, 1000)
        try:
            tables_cur = conn.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
                ORDER BY name
                """
            )
            table_names = [
                row[0]
                for row in tables_cur.fetchall()
                if row[0].strip().lower() not in DEFAULT_BLOCKED_TABLES
            ]
            schemas: list[TableSchema] = []

            for table_name in table_names:
                if (time.monotonic() - start) > self.query_timeout_seconds:
                    raise DatabaseExecutionError(
                        f"Schema inspection timed out after {self.query_timeout_seconds:.2f}s."
                    )
                q_table = _quote_ident(table_name)
                cols_cur = conn.execute(f"PRAGMA table_info({q_table});")
                columns = [
                    ColumnInfo(
                        name=row[1],
                        type=row[2] or "ANY",
                        nullable=not bool(row[3]),
                        primary_key=bool(row[5]),
                    )
                    for row in cols_cur.fetchall()
                    if not (hide_pii and is_pii_column(row[1]))
                ]

                fk_cur = conn.execute(f"PRAGMA foreign_key_list({q_table});")
                foreign_keys = [
                    ForeignKeyInfo(
                        from_column=row[3],
                        to_table=row[2],
                        to_column=row[4],
                    )
                    for row in fk_cur.fetchall()
                    if row[2].strip().lower() not in DEFAULT_BLOCKED_TABLES
                ]

                count_row = conn.execute(f"SELECT COUNT(*) FROM {q_table};").fetchone()
                row_count = int(count_row[0]) if count_row else 0

                schemas.append(
                    TableSchema(
                        name=table_name,
                        row_count=row_count,
                        columns=columns,
                        foreign_keys=foreign_keys,
                    )
                )

            return schemas
        except sqlite3.OperationalError as exc:
            msg = str(exc)
            if "interrupted" in msg.lower():
                raise DatabaseExecutionError(
                    f"Schema inspection timed out after {self.query_timeout_seconds:.2f}s."
                ) from exc
            raise DatabaseExecutionError(f"Failed to inspect SQLite schema: {msg}") from exc
        except sqlite3.Error as exc:
            raise DatabaseExecutionError(f"Failed to inspect SQLite schema: {exc}") from exc
        finally:
            conn.set_progress_handler(None, 0)
            conn.close()

    def execute_readonly(
        self,
        sql: str,
        max_rows: int = 100,
        hide_pii: bool = False,
    ) -> QueryResult:
        safe_sql = validate_and_rewrite_sql(
            sql,
            dialect=self.dialect,
            max_rows=max_rows,
            hide_pii=hide_pii,
        )
        conn = self._connect()
        start = time.monotonic()

        def _progress_check() -> int:
            if (time.monotonic() - start) > self.query_timeout_seconds:
                return 1
            return 0

        conn.set_progress_handler(_progress_check, 1000)
        try:
            cursor = conn.execute(safe_sql)
            columns = [desc[0] for desc in (cursor.description or [])]
            raw_rows = cursor.fetchmany(max_rows)
            pii_flags = [hide_pii and is_pii_column(col) for col in columns]
            rows = [
                {
                    col: ("***REDACTED***" if is_pii else _sanitize_cell(val))
                    for col, val, is_pii in zip(columns, row, pii_flags)
                }
                for row in raw_rows
            ]
            elapsed_ms = round((time.monotonic() - start) * 1000.0, 2)
            return QueryResult(
                sql=safe_sql,
                columns=columns,
                rows=rows,
                row_count=len(rows),
                execution_ms=elapsed_ms,
            )
        except sqlite3.OperationalError as exc:
            msg = str(exc)
            if "interrupted" in msg.lower():
                raise DatabaseExecutionError(
                    f"Query timed out after {self.query_timeout_seconds:.2f}s."
                ) from exc
            raise DatabaseExecutionError(f"SQLite execution error: {msg}") from exc
        except sqlite3.Error as exc:
            raise DatabaseExecutionError(f"SQLite execution error: {exc}") from exc
        finally:
            conn.set_progress_handler(None, 0)
            conn.close()


class PostgresReadOnlyEngine(DatabaseEngine):
    """Read-only PostgreSQL engine using READ ONLY transactions and statement_timeout."""

    dialect = "postgres"

    def __init__(self, dsn: str, query_timeout_seconds: float = 5.0) -> None:
        self.dsn = dsn
        self.query_timeout_seconds = query_timeout_seconds

    def get_schema(self, hide_pii: bool = False) -> list[TableSchema]:
        import psycopg

        timeout_ms = max(100, int(self.query_timeout_seconds * 1000))
        try:
            with psycopg.connect(self.dsn) as conn:
                conn.read_only = True
                try:
                    with conn.cursor() as cur:
                        cur.execute(f"SET LOCAL statement_timeout = '{timeout_ms}ms'")
                        cur.execute(
                            """
                            SELECT table_name
                            FROM information_schema.tables
                            WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
                            ORDER BY table_name
                            """
                        )
                        table_names = [
                            row[0]
                            for row in cur.fetchall()
                            if row[0].strip().lower() not in DEFAULT_BLOCKED_TABLES
                        ]

                        cur.execute(
                            """
                            SELECT kcu.table_name, kcu.column_name
                            FROM information_schema.table_constraints tc
                            JOIN information_schema.key_column_usage kcu
                              ON tc.constraint_name = kcu.constraint_name
                             AND tc.table_schema = kcu.table_schema
                             AND tc.table_name = kcu.table_name
                            WHERE tc.constraint_type = 'PRIMARY KEY'
                              AND tc.table_schema = 'public'
                            """
                        )
                        pk_pairs = {(row[0], row[1]) for row in cur.fetchall()}

                        cur.execute(
                            """
                            SELECT
                                kcu.table_name,
                                kcu.column_name,
                                ccu.table_name AS foreign_table_name,
                                ccu.column_name AS foreign_column_name
                            FROM information_schema.table_constraints AS tc
                            JOIN information_schema.key_column_usage AS kcu
                              ON tc.constraint_name = kcu.constraint_name
                             AND tc.table_schema = kcu.table_schema
                             AND tc.table_name = kcu.table_name
                            JOIN information_schema.constraint_column_usage AS ccu
                              ON ccu.constraint_name = tc.constraint_name
                             AND ccu.table_schema = tc.table_schema
                            WHERE tc.constraint_type = 'FOREIGN KEY'
                              AND tc.table_schema = 'public'
                            """
                        )
                        fk_by_table: dict[str, list[ForeignKeyInfo]] = {}
                        for tbl, col, ref_tbl, ref_col in cur.fetchall():
                            fk_by_table.setdefault(tbl, []).append(
                                ForeignKeyInfo(
                                    from_column=col,
                                    to_table=ref_tbl,
                                    to_column=ref_col,
                                )
                            )

                        schemas: list[TableSchema] = []
                        for table_name in table_names:
                            cur.execute(
                                """
                                SELECT column_name, data_type, is_nullable
                                FROM information_schema.columns
                                WHERE table_schema = 'public' AND table_name = %s
                                ORDER BY ordinal_position
                                """,
                                (table_name,),
                            )
                            columns = [
                                ColumnInfo(
                                    name=row[0],
                                    type=row[1],
                                    nullable=(row[2] == "YES"),
                                    primary_key=(table_name, row[0]) in pk_pairs,
                                )
                                for row in cur.fetchall()
                                if not (hide_pii and is_pii_column(row[0]))
                            ]
                            cur.execute(
                                "SELECT GREATEST(reltuples::bigint, 0) FROM pg_class "
                                "WHERE relname = %s AND relnamespace = 'public'::regnamespace AND relkind = 'r'",
                                (table_name,),
                            )
                            est_row = cur.fetchone()
                            row_count = int(est_row[0]) if est_row and est_row[0] is not None else 0
                            schemas.append(
                                TableSchema(
                                    name=table_name,
                                    row_count=row_count,
                                    columns=columns,
                                    foreign_keys=fk_by_table.get(table_name, []),
                                )
                            )
                        return schemas
                finally:
                    conn.rollback()
        except psycopg.Error as exc:
            raise DatabaseExecutionError(f"Failed to inspect PostgreSQL schema: {exc}") from exc

    def execute_readonly(
        self,
        sql: str,
        max_rows: int = 100,
        hide_pii: bool = False,
    ) -> QueryResult:
        import psycopg

        safe_sql = validate_and_rewrite_sql(
            sql,
            dialect=self.dialect,
            max_rows=max_rows,
            hide_pii=hide_pii,
        )
        timeout_ms = max(100, int(self.query_timeout_seconds * 1000))
        start = time.monotonic()
        with psycopg.connect(self.dsn) as conn:
            conn.read_only = True
            try:
                with conn.cursor() as cur:
                    cur.execute(f"SET LOCAL statement_timeout = '{timeout_ms}ms'")
                    cur.execute(safe_sql)
                    columns = [desc.name for desc in (cur.description or [])]
                    raw_rows = cur.fetchmany(max_rows)
                    pii_flags = [hide_pii and is_pii_column(col) for col in columns]
                    rows = [
                        {
                            col: ("***REDACTED***" if is_pii else _sanitize_cell(val))
                            for col, val, is_pii in zip(columns, row, pii_flags)
                        }
                        for row in raw_rows
                    ]
                    elapsed_ms = round((time.monotonic() - start) * 1000.0, 2)
                    return QueryResult(
                        sql=safe_sql,
                        columns=columns,
                        rows=rows,
                        row_count=len(rows),
                        execution_ms=elapsed_ms,
                    )
            except psycopg.Error as exc:
                raise DatabaseExecutionError(f"PostgreSQL execution error: {exc}") from exc
            finally:
                conn.rollback()


def resolve_sqlite_path(database_url: str) -> Path:
    """Resolve a sqlite:/// URL into a filesystem Path."""
    if not database_url.startswith("sqlite:///"):
        raise ValueError(f"Not a sqlite:/// URL: {database_url}")
    raw_path = database_url[len("sqlite:///") :]
    if not raw_path or raw_path == ":memory:":
        raise ValueError("In-memory SQLite URLs are not supported; provide a file path.")
    return Path(raw_path)


def create_engine_for_url(
    database_url: str,
    query_timeout_seconds: float = 3.0,
) -> DatabaseEngine:
    """Instantiate the appropriate read-only DatabaseEngine for DATABASE_URL."""
    if database_url.startswith("sqlite:///"):
        return SQLiteReadOnlyEngine(
            db_path=resolve_sqlite_path(database_url),
            query_timeout_seconds=query_timeout_seconds,
        )
    if database_url.startswith(("postgresql://", "postgres://")):
        return PostgresReadOnlyEngine(
            dsn=database_url,
            query_timeout_seconds=max(query_timeout_seconds, 5.0),
        )
    raise ValueError(
        f"Unsupported DATABASE_URL scheme: {database_url}. Expected sqlite:/// or postgresql://."
    )
