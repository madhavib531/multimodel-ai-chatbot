"""Server-side session storage for FastAPI authentication.

Stores only SHA-256 hashes of opaque session IDs. Uses SQLite for local
development and PostgreSQL for production, with concurrency-safe locking
for refresh-token rotation.
"""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Optional, Tuple
from psycopg_pool import ConnectionPool

@dataclass
class SessionRecord:
    """Server-side session record containing Supabase tokens."""

    session_hash: str
    user_id: str
    email: str
    access_token: str
    refresh_token: str
    token_expires_at: float
    expires_at: float
    created_at: float
    updated_at: float


RefreshResult = Optional[Tuple[str, str, float]]
RefreshCallback = Callable[[str], RefreshResult]


def generate_session_id() -> str:
    """Generate a cryptographically random opaque session ID."""
    return secrets.token_urlsafe(32)


def hash_session_id(raw_session_id: str) -> str:
    """Return the SHA-256 hex digest of an opaque session ID."""
    return hashlib.sha256(raw_session_id.encode("utf-8")).hexdigest()


class BaseSessionStore(ABC):
    """Abstract interface for server-side session persistence."""

    @abstractmethod
    def init_schema(self) -> None:
        """Create the session table and indexes if they do not exist."""

    @abstractmethod
    def create(self, record: SessionRecord) -> None:
        """Persist a new session record."""

    @abstractmethod
    def get_by_raw_id(self, raw_session_id: str) -> Optional[SessionRecord]:
        """Look up a session by raw session ID (hashed before query)."""

    @abstractmethod
    def update_tokens(
        self,
        raw_session_id: str,
        access_token: str,
        refresh_token: str,
        token_expires_at: float,
        expires_at: float,
    ) -> None:
        """Update rotated Supabase tokens and expiration timestamps."""

    @abstractmethod
    def refresh_session_locked(
        self,
        raw_session_id: str,
        refresh_window_seconds: int,
        session_ttl_seconds: int,
        refresh_callback: RefreshCallback,
    ) -> Optional[SessionRecord]:
        """Validate and refresh a session under a per-session lock."""

    @abstractmethod
    def delete_by_raw_id(self, raw_session_id: str) -> None:
        """Revoke and remove a session by raw session ID."""

    @abstractmethod
    def delete_expired(self, now: Optional[float] = None) -> int:
        """Delete expired sessions and return the count removed."""

    @abstractmethod
    def ping(self) -> bool:
        """Return True if the session store is reachable."""


class SQLiteSessionStore(BaseSessionStore):
    """SQLite-backed session store for local development only."""

    def __init__(self, db_path: str = ".sessions.db") -> None:
        self.db_path = db_path
        self._locks_guard = threading.Lock()
        self._session_locks: dict[str, threading.Lock] = {}
        self.init_schema()

    def _get_session_lock(self, session_hash: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._session_locks.get(session_hash)
            if lock is None:
                lock = threading.Lock()
                self._session_locks[session_hash] = lock
            return lock

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS auth_sessions (
                    session_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    email TEXT NOT NULL,
                    access_token TEXT NOT NULL,
                    refresh_token TEXT NOT NULL,
                    token_expires_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_auth_sessions_expires_at
                ON auth_sessions (expires_at)
                """
            )

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> SessionRecord:
        return SessionRecord(
            session_hash=row["session_hash"],
            user_id=row["user_id"],
            email=row["email"],
            access_token=row["access_token"],
            refresh_token=row["refresh_token"],
            token_expires_at=float(row["token_expires_at"]),
            expires_at=float(row["expires_at"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def create(self, record: SessionRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO auth_sessions (
                    session_hash, user_id, email, access_token, refresh_token,
                    token_expires_at, expires_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.session_hash,
                    record.user_id,
                    record.email,
                    record.access_token,
                    record.refresh_token,
                    record.token_expires_at,
                    record.expires_at,
                    record.created_at,
                    record.updated_at,
                ),
            )

    def get_by_raw_id(self, raw_session_id: str) -> Optional[SessionRecord]:
        session_hash = hash_session_id(raw_session_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM auth_sessions WHERE session_hash = ?",
                (session_hash,),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def update_tokens(
        self,
        raw_session_id: str,
        access_token: str,
        refresh_token: str,
        token_expires_at: float,
        expires_at: float,
    ) -> None:
        session_hash = hash_session_id(raw_session_id)
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE auth_sessions
                SET access_token = ?,
                    refresh_token = ?,
                    token_expires_at = ?,
                    expires_at = ?,
                    updated_at = ?
                WHERE session_hash = ?
                """,
                (
                    access_token,
                    refresh_token,
                    token_expires_at,
                    expires_at,
                    now,
                    session_hash,
                ),
            )

    def refresh_session_locked(
        self,
        raw_session_id: str,
        refresh_window_seconds: int,
        session_ttl_seconds: int,
        refresh_callback: RefreshCallback,
    ) -> Optional[SessionRecord]:
        session_hash = hash_session_id(raw_session_id)
        lock = self._get_session_lock(session_hash)
        with lock:
            record = self.get_by_raw_id(raw_session_id)
            if record is None:
                return None

            now = time.time()
            if record.expires_at <= now:
                self.delete_by_raw_id(raw_session_id)
                return None

            if record.token_expires_at > now + refresh_window_seconds:
                return record

            refreshed = refresh_callback(record.refresh_token)
            if refreshed is None:
                # Re-check whether another process updated the token in SQLite.
                latest = self.get_by_raw_id(raw_session_id)
                if latest is not None and latest.refresh_token != record.refresh_token:
                    return latest
                self.delete_by_raw_id(raw_session_id)
                return None

            new_access, new_refresh, new_token_exp = refreshed
            new_expires_at = now + session_ttl_seconds
            self.update_tokens(
                raw_session_id=raw_session_id,
                access_token=new_access,
                refresh_token=new_refresh,
                token_expires_at=new_token_exp,
                expires_at=new_expires_at,
            )
            record.access_token = new_access
            record.refresh_token = new_refresh
            record.token_expires_at = new_token_exp
            record.expires_at = new_expires_at
            record.updated_at = now
            return record

    def delete_by_raw_id(self, raw_session_id: str) -> None:
        session_hash = hash_session_id(raw_session_id)
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM auth_sessions WHERE session_hash = ?",
                (session_hash,),
            )
        with self._locks_guard:
            self._session_locks.pop(session_hash, None)

    def delete_expired(self, now: Optional[float] = None) -> int:
        cutoff = time.time() if now is None else now
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM auth_sessions WHERE expires_at <= ?",
                (cutoff,),
            )
            return cursor.rowcount

    def ping(self) -> bool:
        with self._connect() as conn:
            conn.execute("SELECT 1").fetchone()
        return True


class PostgresSessionStore(BaseSessionStore):
    """Durable PostgreSQL-backed session store for production deployments."""

    def __init__(self, dsn: str, init_on_start: bool = True) -> None:
        if not dsn:
            raise ValueError("PostgreSQL DSN is required for PostgresSessionStore.")

        self.dsn = dsn
        self.pool = ConnectionPool(
            conninfo=self.dsn,
            min_size=1,
            max_size=10,
            open=True,
            kwargs={"row_factory": self._get_dict_row()},
        )

        if init_on_start:
            self.init_schema()

    @staticmethod
    def _get_dict_row():
        from psycopg.rows import dict_row
        return dict_row

    def _connect(self):
        return self.pool.connection()

    def init_schema(self) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS auth_sessions (
                        session_hash TEXT PRIMARY KEY,
                        user_id TEXT NOT NULL,
                        email TEXT NOT NULL,
                        access_token TEXT NOT NULL,
                        refresh_token TEXT NOT NULL,
                        token_expires_at DOUBLE PRECISION NOT NULL,
                        expires_at DOUBLE PRECISION NOT NULL,
                        created_at DOUBLE PRECISION NOT NULL,
                        updated_at DOUBLE PRECISION NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_auth_sessions_expires_at
                    ON auth_sessions (expires_at)
                    """
                )
            conn.commit()

    @staticmethod
    def _row_to_record(row: dict) -> SessionRecord:
        return SessionRecord(
            session_hash=row["session_hash"],
            user_id=row["user_id"],
            email=row["email"],
            access_token=row["access_token"],
            refresh_token=row["refresh_token"],
            token_expires_at=float(row["token_expires_at"]),
            expires_at=float(row["expires_at"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def create(self, record: SessionRecord) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO auth_sessions (
                        session_hash, user_id, email, access_token, refresh_token,
                        token_expires_at, expires_at, created_at, updated_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        record.session_hash,
                        record.user_id,
                        record.email,
                        record.access_token,
                        record.refresh_token,
                        record.token_expires_at,
                        record.expires_at,
                        record.created_at,
                        record.updated_at,
                    ),
                )
            conn.commit()

    def get_by_raw_id(self, raw_session_id: str) -> Optional[SessionRecord]:
        session_hash = hash_session_id(raw_session_id)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM auth_sessions WHERE session_hash = %s",
                    (session_hash,),
                )
                row = cur.fetchone()
        return self._row_to_record(row) if row is not None else None

    def update_tokens(
        self,
        raw_session_id: str,
        access_token: str,
        refresh_token: str,
        token_expires_at: float,
        expires_at: float,
    ) -> None:
        session_hash = hash_session_id(raw_session_id)
        now = time.time()
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE auth_sessions
                    SET access_token = %s,
                        refresh_token = %s,
                        token_expires_at = %s,
                        expires_at = %s,
                        updated_at = %s
                    WHERE session_hash = %s
                    """,
                    (
                        access_token,
                        refresh_token,
                        token_expires_at,
                        expires_at,
                        now,
                        session_hash,
                    ),
                )
            conn.commit()

    def refresh_session_locked(
        self,
        raw_session_id: str,
        refresh_window_seconds: int,
        session_ttl_seconds: int,
        refresh_callback: RefreshCallback,
    ) -> Optional[SessionRecord]:
        session_hash = hash_session_id(raw_session_id)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM auth_sessions WHERE session_hash = %s FOR UPDATE",
                    (session_hash,),
                )
                row = cur.fetchone()
                if row is None:
                    conn.commit()
                    return None

                record = self._row_to_record(row)
                now = time.time()
                if record.expires_at <= now:
                    cur.execute(
                        "DELETE FROM auth_sessions WHERE session_hash = %s",
                        (session_hash,),
                    )
                    conn.commit()
                    return None

                if record.token_expires_at > now + refresh_window_seconds:
                    conn.commit()
                    return record

                refreshed = refresh_callback(record.refresh_token)
                if refreshed is None:
                    cur.execute(
                        "DELETE FROM auth_sessions WHERE session_hash = %s",
                        (session_hash,),
                    )
                    conn.commit()
                    return None

                new_access, new_refresh, new_token_exp = refreshed
                new_expires_at = now + session_ttl_seconds
                cur.execute(
                    """
                    UPDATE auth_sessions
                    SET access_token = %s,
                        refresh_token = %s,
                        token_expires_at = %s,
                        expires_at = %s,
                        updated_at = %s
                    WHERE session_hash = %s
                    """,
                    (
                        new_access,
                        new_refresh,
                        new_token_exp,
                        new_expires_at,
                        now,
                        session_hash,
                    ),
                )
            conn.commit()
            record.access_token = new_access
            record.refresh_token = new_refresh
            record.token_expires_at = new_token_exp
            record.expires_at = new_expires_at
            record.updated_at = now
            return record

    def delete_by_raw_id(self, raw_session_id: str) -> None:
        session_hash = hash_session_id(raw_session_id)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM auth_sessions WHERE session_hash = %s",
                    (session_hash,),
                )
            conn.commit()

    def delete_expired(self, now: Optional[float] = None) -> int:
        cutoff = time.time() if now is None else now
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM auth_sessions WHERE expires_at <= %s",
                    (cutoff,),
                )
                count = cur.rowcount
            conn.commit()
        return count

    def ping(self) -> bool:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        return True

    def close(self) -> None:
        """Close the PostgreSQL connection pool."""
        self.pool.close()


def create_session_store(
    environment: str,
    sqlite_path: Optional[str] = None,
    postgres_dsn: Optional[str] = None,
) -> BaseSessionStore:
    """Create the appropriate session store for the active environment."""
    env = environment.strip().lower()
    if env == "production":
        if not postgres_dsn:
            raise ValueError(
                "SESSION_DATABASE_URL is required in production for PostgreSQL session storage."
            )
        return PostgresSessionStore(postgres_dsn)
    return SQLiteSessionStore(sqlite_path or ".sessions.db")
