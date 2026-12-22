import sqlite3
from pathlib import Path

import pytest

from app.db.engine import (
    DatabaseExecutionError,
    SQLiteReadOnlyEngine,
    create_engine_for_url,
)
from app.db.guardrails import SQLGuardrailError


@pytest.fixture()
def club_like_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "club_test.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            PRAGMA foreign_keys = ON;
            CREATE TABLE members (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                plan_tier TEXT NOT NULL,
                status TEXT DEFAULT 'active'
            );
            CREATE TABLE payments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                member_id INTEGER NOT NULL REFERENCES members(id),
                amount_cents INTEGER NOT NULL,
                paid_at TEXT NOT NULL
            );
            INSERT INTO members (full_name, plan_tier, status) VALUES
                ('Asha Patel', 'annual', 'active'),
                ('Liam Chen', 'monthly', 'active'),
                ('Maya Rao', 'monthly', 'expired');
            INSERT INTO payments (member_id, amount_cents, paid_at) VALUES
                (1, 12000, '2026-01-10'),
                (2, 1500, '2026-02-01');
            """
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def test_sqlite_schema_inspection_club_schema(club_like_db: Path):
    engine = SQLiteReadOnlyEngine(club_like_db)
    schema = engine.get_schema()
    by_name = {table.name: table for table in schema}
    assert set(by_name.keys()) == {"members", "payments"}

    assert by_name["members"].row_count == 3
    member_cols = {col.name: col for col in by_name["members"].columns}
    assert member_cols["id"].primary_key is True
    assert member_cols["full_name"].nullable is False

    assert by_name["payments"].row_count == 2
    assert len(by_name["payments"].foreign_keys) == 1
    fk = by_name["payments"].foreign_keys[0]
    assert fk.from_column == "member_id"
    assert fk.to_table == "members"
    assert fk.to_column == "id"


def test_sqlite_readonly_executes_valid_select(club_like_db: Path):
    engine = SQLiteReadOnlyEngine(club_like_db)
    result = engine.execute_readonly(
        "SELECT m.full_name, p.amount_cents FROM members m JOIN payments p ON p.member_id = m.id ORDER BY p.id"
    )
    assert result.columns == ["full_name", "amount_cents"]
    assert result.row_count == 2
    assert result.rows[0] == {"full_name": "Asha Patel", "amount_cents": 12000}
    assert result.execution_ms >= 0.0
    assert "LIMIT 100" in result.sql.upper()


def test_sqlite_readonly_blocks_guardrail_violations(club_like_db: Path):
    engine = SQLiteReadOnlyEngine(club_like_db)
    with pytest.raises(SQLGuardrailError):
        engine.execute_readonly("DELETE FROM members")


def test_sqlite_mode_ro_physically_blocks_writes(club_like_db: Path):
    engine = SQLiteReadOnlyEngine(club_like_db)
    conn = engine._connect()
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO members (full_name, plan_tier) VALUES ('Eve', 'monthly')")
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("CREATE TABLE pwn (id INT)")
    finally:
        conn.close()


def test_sqlite_timeout_aborts_runaway_cross_join(tmp_path: Path):
    db_path = tmp_path / "heavy.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE nums (n INTEGER)")
        conn.executemany("INSERT INTO nums (n) VALUES (?)", [(i,) for i in range(1500)])
        conn.commit()
    finally:
        conn.close()

    engine = SQLiteReadOnlyEngine(db_path, query_timeout_seconds=0.05)
    with pytest.raises(DatabaseExecutionError, match="(?i)timed out|interrupt"):
        engine.execute_readonly(
            "SELECT COUNT(*) AS cnt FROM nums a CROSS JOIN nums b CROSS JOIN nums c"
        )


def test_create_engine_for_url_sqlite_and_invalid_scheme(club_like_db: Path):
    url = f"sqlite:///{club_like_db.as_posix()}"
    engine = create_engine_for_url(url, query_timeout_seconds=2.5)
    assert isinstance(engine, SQLiteReadOnlyEngine)
    assert engine.dialect == "sqlite"

    with pytest.raises(ValueError, match="Unsupported DATABASE_URL"):
        create_engine_for_url("mysql://user:pass@localhost/db")


def test_sqlite_connect_closes_handle_if_pragma_fails(club_like_db: Path, monkeypatch):
    import sqlite3 as real_sqlite3

    closed = {"flag": False}

    class FakeConn:
        def execute(self, sql):
            raise real_sqlite3.DatabaseError("corrupt db")

        def close(self):
            closed["flag"] = True

    monkeypatch.setattr("app.db.engine.sqlite3.connect", lambda *a, **kw: FakeConn())
    engine = SQLiteReadOnlyEngine(club_like_db)
    with pytest.raises(real_sqlite3.DatabaseError):
        engine._connect()
    assert closed["flag"] is True


def test_postgres_engine_sets_conn_read_only_without_manual_begin(monkeypatch):
    import psycopg
    from app.db.engine import PostgresReadOnlyEngine

    executed_sql: list[str] = []

    class FakeDesc:
        def __init__(self, name: str):
            self.name = name

    class FakeCursor:
        description = [FakeDesc("id")]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            executed_sql.append(sql)

        def fetchmany(self, n):
            return [(1,)]

        def fetchall(self):
            return []

        def fetchone(self):
            return None

    class FakePgConn:
        def __init__(self):
            self.read_only = None
            self.rolled_back = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return FakeCursor()

        def rollback(self):
            self.rolled_back = True

    fake_conn = FakePgConn()
    monkeypatch.setattr(psycopg, "connect", lambda dsn: fake_conn)

    pg_engine = PostgresReadOnlyEngine("postgresql://user:pass@localhost/db", query_timeout_seconds=5.0)
    res = pg_engine.execute_readonly("SELECT id FROM vehicles")
    assert fake_conn.read_only is True
    assert fake_conn.rolled_back is True
    assert not any("BEGIN READ ONLY" in s.upper() for s in executed_sql)
    assert any("SET LOCAL statement_timeout" in s for s in executed_sql)
    assert res.rows == [{"id": 1}]


def test_sensitive_table_hidden_from_schema_and_blocked_in_queries(tmp_path: Path):
    db_path = tmp_path / "club_with_creds.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE members (
                id INTEGER PRIMARY KEY,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL,
                mobile TEXT NOT NULL,
                plan_tier TEXT NOT NULL
            );
            CREATE TABLE owner_credentials (
                id INTEGER PRIMARY KEY,
                username TEXT NOT NULL,
                password_hash TEXT NOT NULL
            );
            INSERT INTO members VALUES (1, 'Asha Patel', 'asha@example.com', '+919876543210', 'annual');
            INSERT INTO owner_credentials VALUES (1, 'owner', '$2b$12$hash');
            """
        )
        conn.commit()
    finally:
        conn.close()

    engine = SQLiteReadOnlyEngine(db_path)
    schema = engine.get_schema()
    assert [t.name for t in schema] == ["members"]

    with pytest.raises(SQLGuardrailError):
        engine.execute_readonly("SELECT * FROM owner_credentials")


def test_hide_pii_omits_email_mobile_from_schema_and_redacts_query_rows(tmp_path: Path):
    db_path = tmp_path / "club_pii.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE members (
                id INTEGER PRIMARY KEY,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL,
                mobile TEXT NOT NULL,
                plan_tier TEXT NOT NULL
            );
            INSERT INTO members VALUES (1, 'Asha Patel', 'asha@example.com', '+919876543210', 'annual');
            """
        )
        conn.commit()
    finally:
        conn.close()

    engine = SQLiteReadOnlyEngine(db_path)
    schema_visible = engine.get_schema(hide_pii=False)
    assert [c.name for c in schema_visible[0].columns] == [
        "id", "full_name", "email", "mobile", "plan_tier"
    ]

    schema_hidden = engine.get_schema(hide_pii=True)
    assert [c.name for c in schema_hidden[0].columns] == [
        "id", "full_name", "plan_tier"
    ]

    res = engine.execute_readonly(
        "SELECT * FROM members",
        hide_pii=True,
    )
    assert res.rows == [
        {
            "id": 1,
            "full_name": "Asha Patel",
            "email": "***REDACTED***",
            "mobile": "***REDACTED***",
            "plan_tier": "annual",
        }
    ]

    with pytest.raises(SQLGuardrailError, match="(?i)pii"):
        engine.execute_readonly("SELECT email AS contact FROM members", hide_pii=True)


def test_sqlite_get_schema_enforces_progress_timeout(tmp_path: Path):
    db_path = tmp_path / "slow_schema.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            "\n".join(f"CREATE TABLE t_{i} (id INTEGER PRIMARY KEY, v TEXT);" for i in range(60))
        )
        conn.commit()
    finally:
        conn.close()

    engine = SQLiteReadOnlyEngine(db_path, query_timeout_seconds=-1.0)
    with pytest.raises(DatabaseExecutionError, match="(?i)timed out"):
        engine.get_schema()


def test_postgres_get_schema_uses_table_name_join_and_public_pg_class(monkeypatch):
    import psycopg
    from app.db.engine import PostgresReadOnlyEngine

    executed_sql: list[str] = []

    class FakeCursor:
        def __init__(self):
            self._last_sql = ""

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            self._last_sql = sql
            executed_sql.append(sql)

        def fetchall(self):
            if "information_schema.tables" in self._last_sql:
                return [("orders",)]
            if "information_schema.columns" in self._last_sql:
                return [("id", "integer", "NO")]
            return []

        def fetchone(self):
            if "pg_class" in self._last_sql:
                return (42,)
            return None

    class FakePgConn:
        def __init__(self):
            self.read_only = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return FakeCursor()

        def rollback(self):
            pass

    monkeypatch.setattr(psycopg, "connect", lambda dsn: FakePgConn())
    pg_engine = PostgresReadOnlyEngine("postgresql://user:pass@localhost/db")
    schema = pg_engine.get_schema()
    assert len(schema) == 1
    assert schema[0].row_count == 42
    joined_sql = "\n".join(executed_sql)
    assert "tc.table_name = kcu.table_name" in joined_sql
    assert "'public'::regnamespace" in joined_sql
