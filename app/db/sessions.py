from __future__ import annotations

import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from pydantic import BaseModel

from app.config import Settings
from app.db.engine import (
    DatabaseEngine,
    DatabaseExecutionError,
    SQLiteReadOnlyEngine,
    TableSchema,
    create_engine_for_url,
)

SQLITE_HEADER = b"SQLite format 3\x00"
ALLOWED_EXTENSIONS = frozenset({".db", ".sqlite", ".sqlite3"})


class SessionValidationError(ValueError):
    """Raised when an uploaded database file fails format or schema checks."""


class SessionUploadLimitError(ValueError):
    """Raised when an uploaded database exceeds the configured size limit."""


class SessionNotFoundError(KeyError):
    """Raised when a requested upload session_id does not exist or has expired."""


class SessionInfo(BaseModel):
    session_id: str
    filename: str
    tables: list[TableSchema]
    expires_at: str


@dataclass
class _SessionRecord:
    session_id: str
    filename: str
    directory: Path
    db_path: Path
    engine: SQLiteReadOnlyEngine
    tables: list[TableSchema]
    expires_at_epoch: float


def _sanitize_filename(filename: str) -> str:
    raw = filename or ""
    if "\x00" in raw or any(ord(ch) < 32 for ch in raw):
        raise SessionValidationError("Invalid filename: control characters are not allowed.")
    clean_name = PurePosixPath(raw.replace("\\", "/")).name.strip()
    if not clean_name or clean_name in {".", ".."}:
        return "uploaded.db"
    return clean_name


class DatabaseSessionManager:
    """Manages default DB connections and TTL-scoped read-only SQLite upload sessions."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.session_root = Path(settings.session_root_dir)
        self.session_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._sessions: dict[str, _SessionRecord] = {}
        self._default_engine: DatabaseEngine | None = None

    @property
    def max_upload_bytes(self) -> int:
        return self.settings.upload_max_mb * 1024 * 1024

    @property
    def ttl_seconds(self) -> float:
        return float(self.settings.session_ttl_minutes * 60)

    def _cleanup_expired_locked(self, now: float) -> int:
        expired_ids = [
            sid for sid, rec in self._sessions.items() if rec.expires_at_epoch <= now
        ]
        for sid in expired_ids:
            rec = self._sessions.pop(sid)
            shutil.rmtree(rec.directory, ignore_errors=True)
        return len(expired_ids)

    def cleanup_expired(self) -> int:
        """Remove expired upload sessions and delete their temporary directories."""
        with self._lock:
            return self._cleanup_expired_locked(time.time())

    def get_engine(self, session_id: str | None = None) -> DatabaseEngine:
        """Return a read-only engine for the default DB or an active upload session."""
        if session_id is None:
            with self._lock:
                if self._default_engine is None:
                    self._default_engine = create_engine_for_url(
                        self.settings.database_url,
                        query_timeout_seconds=self.settings.query_timeout_seconds,
                    )
                return self._default_engine

        now = time.time()
        with self._lock:
            self._cleanup_expired_locked(now)
            rec = self._sessions.get(session_id)
            if rec is None:
                raise SessionNotFoundError(
                    f"Database session '{session_id}' was not found or has expired."
                )
            rec.expires_at_epoch = now + self.ttl_seconds
            return rec.engine

    def create_session(self, filename: str, content: bytes) -> SessionInfo:
        """Validate and register an uploaded SQLite database in a temporary directory."""
        safe_name = _sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise SessionValidationError(
                f"Unsupported file extension '{ext or '(none)'}'. Expected .db, .sqlite, or .sqlite3."
            )

        if len(content) > self.max_upload_bytes:
            raise SessionUploadLimitError(
                f"Uploaded file exceeds the {self.settings.upload_max_mb} MB limit."
            )

        if len(content) < len(SQLITE_HEADER) or content[: len(SQLITE_HEADER)] != SQLITE_HEADER:
            raise SessionValidationError(
                "Invalid SQLite file: missing 'SQLite format 3' binary header."
            )

        session_id = uuid.uuid4().hex
        session_dir = self.session_root / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        db_path = session_dir / safe_name

        try:
            db_path.write_bytes(content)
            engine = SQLiteReadOnlyEngine(
                db_path=db_path,
                query_timeout_seconds=self.settings.query_timeout_seconds,
            )
            tables = engine.get_schema()
            if not tables:
                raise SessionValidationError(
                    "Uploaded SQLite database contains no user tables."
                )
        except SessionValidationError:
            shutil.rmtree(session_dir, ignore_errors=True)
            raise
        except (DatabaseExecutionError, OSError, ValueError) as exc:
            shutil.rmtree(session_dir, ignore_errors=True)
            raise SessionValidationError(f"Could not open SQLite database: {exc}") from exc

        now = time.time()
        expires_epoch = now + self.ttl_seconds
        record = _SessionRecord(
            session_id=session_id,
            filename=safe_name,
            directory=session_dir,
            db_path=db_path,
            engine=engine,
            tables=tables,
            expires_at_epoch=expires_epoch,
        )
        with self._lock:
            self._cleanup_expired_locked(now)
            self._sessions[session_id] = record

        return SessionInfo(
            session_id=session_id,
            filename=safe_name,
            tables=tables,
            expires_at=datetime.fromtimestamp(expires_epoch, tz=timezone.utc).isoformat(),
        )

    def delete_session(self, session_id: str) -> bool:
        """Delete an uploaded session and its temporary files immediately."""
        with self._lock:
            rec = self._sessions.pop(session_id, None)
        if rec is None:
            return False
        shutil.rmtree(rec.directory, ignore_errors=True)
        return True
