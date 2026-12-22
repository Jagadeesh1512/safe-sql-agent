import sqlite3
import time
from pathlib import Path

import pytest

from app.config import Settings
from app.db.sessions import (
    DatabaseSessionManager,
    SessionNotFoundError,
    SessionUploadLimitError,
    SessionValidationError,
)


def _make_sqlite_bytes(tmp_path: Path, sql: str | None = None, name: str = "sample.db") -> bytes:
    path = tmp_path / name
    conn = sqlite3.connect(path)
    try:
        if sql:
            conn.executescript(sql)
            conn.commit()
    finally:
        conn.close()
    return path.read_bytes()


def test_default_session_returns_default_engine(tmp_path: Path):
    default_db = tmp_path / "default.db"
    default_db.write_bytes(
        _make_sqlite_bytes(tmp_path, "CREATE TABLE items (id INTEGER PRIMARY KEY); INSERT INTO items VALUES (1);")
    )
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{default_db.as_posix()}",
        session_root_dir=str(tmp_path / "sessions"),
    )
    mgr = DatabaseSessionManager(settings)
    engine = mgr.get_engine(None)
    assert [t.name for t in engine.get_schema()] == ["items"]

    with pytest.raises(SessionNotFoundError):
        mgr.get_engine("")


def test_upload_valid_sqlite_creates_isolated_session_and_lists_tables(tmp_path: Path):
    db_bytes = _make_sqlite_bytes(
        tmp_path,
        "CREATE TABLE members (id INTEGER PRIMARY KEY, name TEXT); INSERT INTO members VALUES (1, 'Ada');",
    )
    settings = Settings(_env_file=None, session_root_dir=str(tmp_path / "sessions"))
    mgr = DatabaseSessionManager(settings)

    info = mgr.create_session("club.db", db_bytes)
    assert info.session_id
    assert info.filename == "club.db"
    assert [t.name for t in info.tables] == ["members"]

    engine = mgr.get_engine(info.session_id)
    res = engine.execute_readonly("SELECT name FROM members")
    assert res.rows == [{"name": "Ada"}]


def test_upload_rejects_non_sqlite_header(tmp_path: Path):
    settings = Settings(_env_file=None, session_root_dir=str(tmp_path / "sessions"))
    mgr = DatabaseSessionManager(settings)

    with pytest.raises(SessionValidationError, match="SQLite"):
        mgr.create_session("fake.db", b"not a sqlite file at all")


def test_upload_rejects_bad_extension(tmp_path: Path):
    db_bytes = _make_sqlite_bytes(tmp_path, "CREATE TABLE t (id INT);")
    settings = Settings(_env_file=None, session_root_dir=str(tmp_path / "sessions"))
    mgr = DatabaseSessionManager(settings)

    with pytest.raises(SessionValidationError, match="extension"):
        mgr.create_session("notes.txt", db_bytes)


def test_upload_rejects_empty_sqlite_zero_tables(tmp_path: Path):
    zero_byte_db = _make_sqlite_bytes(tmp_path, sql=None, name="zero.db")
    empty_sqlite = _make_sqlite_bytes(
        tmp_path,
        sql="CREATE TABLE tmp_t (id INT); DROP TABLE tmp_t;",
        name="empty.db",
    )
    settings = Settings(_env_file=None, session_root_dir=str(tmp_path / "sessions"))
    mgr = DatabaseSessionManager(settings)

    with pytest.raises(SessionValidationError):
        mgr.create_session("zero.db", zero_byte_db)

    with pytest.raises(SessionValidationError, match="table"):
        mgr.create_session("empty.db", empty_sqlite)


def test_upload_rejects_oversize_payload(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        upload_max_mb=1,
        session_root_dir=str(tmp_path / "sessions"),
    )
    mgr = DatabaseSessionManager(settings)

    oversize = b"SQLite format 3\x00" + (b"x" * (1024 * 1024 + 10))
    with pytest.raises(SessionUploadLimitError):
        mgr.create_session("huge.db", oversize)


def test_upload_sanitizes_path_traversal_filename(tmp_path: Path):
    db_bytes = _make_sqlite_bytes(tmp_path, "CREATE TABLE t (id INT);")
    sessions_dir = tmp_path / "sessions"
    settings = Settings(_env_file=None, session_root_dir=str(sessions_dir))
    mgr = DatabaseSessionManager(settings)

    info = mgr.create_session("../../evil.sqlite3", db_bytes)
    assert info.filename == "evil.sqlite3"
    saved_files = list(sessions_dir.rglob("evil.sqlite3"))
    assert len(saved_files) == 1
    assert sessions_dir.resolve() in saved_files[0].resolve().parents

    info_win = mgr.create_session(r"..\..\win_evil.db", db_bytes)
    assert info_win.filename == "win_evil.db"


def test_upload_rejects_null_byte_filename_and_corrupt_body_cleanly(tmp_path: Path):
    db_bytes = _make_sqlite_bytes(tmp_path, "CREATE TABLE t (id INT);")
    sessions_dir = tmp_path / "sessions"
    settings = Settings(_env_file=None, session_root_dir=str(sessions_dir))
    mgr = DatabaseSessionManager(settings)

    with pytest.raises(SessionValidationError, match="filename"):
        mgr.create_session("evil\x00.db", db_bytes)

    corrupt_bytes = b"SQLite format 3\x00" + (b"\xff" * 200)
    with pytest.raises(SessionValidationError):
        mgr.create_session("corrupt.db", corrupt_bytes)

    # Confirm no leftover empty or corrupt directories remain
    assert list(sessions_dir.iterdir()) == []


def test_expired_session_is_cleaned_up_and_raises_not_found(tmp_path: Path, monkeypatch):
    db_bytes = _make_sqlite_bytes(tmp_path, "CREATE TABLE t (id INT);")
    sessions_dir = tmp_path / "sessions"
    settings = Settings(
        _env_file=None,
        session_ttl_minutes=1,
        session_root_dir=str(sessions_dir),
    )
    mgr = DatabaseSessionManager(settings)

    base_time = 1_000_000.0
    monkeypatch.setattr(time, "time", lambda: base_time)
    info = mgr.create_session("ttl.db", db_bytes)

    monkeypatch.setattr(time, "time", lambda: base_time + 120.0)
    removed = mgr.cleanup_expired()
    assert removed == 1
    with pytest.raises(SessionNotFoundError):
        mgr.get_engine(info.session_id)


def test_delete_session_removes_file_and_session(tmp_path: Path):
    db_bytes = _make_sqlite_bytes(tmp_path, "CREATE TABLE t (id INT);")
    sessions_dir = tmp_path / "sessions"
    settings = Settings(_env_file=None, session_root_dir=str(sessions_dir))
    mgr = DatabaseSessionManager(settings)

    info = mgr.create_session("del.db", db_bytes)
    assert mgr.delete_session(info.session_id) is True
    assert mgr.delete_session(info.session_id) is False
    assert list(sessions_dir.rglob("del.db")) == []
    with pytest.raises(SessionNotFoundError):
        mgr.get_engine(info.session_id)


def test_rolling_ttl_extends_active_session_on_access(tmp_path: Path, monkeypatch):
    db_bytes = _make_sqlite_bytes(tmp_path, "CREATE TABLE t (id INT);")
    settings = Settings(
        _env_file=None,
        session_ttl_minutes=1,
        session_root_dir=str(tmp_path / "sessions"),
    )
    mgr = DatabaseSessionManager(settings)

    base_time = 2_000_000.0
    monkeypatch.setattr(time, "time", lambda: base_time)
    info = mgr.create_session("rolling.db", db_bytes)

    # Access at +40s refreshes rolling TTL to +100s
    monkeypatch.setattr(time, "time", lambda: base_time + 40.0)
    assert mgr.get_engine(info.session_id) is not None

    # Still valid at +80s (past original +60s expiry)
    monkeypatch.setattr(time, "time", lambda: base_time + 80.0)
    assert mgr.cleanup_expired() == 0
    assert mgr.get_engine(info.session_id) is not None
