
import os
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from dotenv import load_dotenv

from session_store import PostgresSessionStore, SessionRecord, hash_session_id


load_dotenv()

POSTGRES_DSN = os.getenv("SESSION_DATABASE_URL")

pytestmark = pytest.mark.skipif(
    not POSTGRES_DSN,
    reason="SESSION_DATABASE_URL is not configured.",
)


def test_concurrent_refresh_uses_postgres_row_lock():
    store = PostgresSessionStore(POSTGRES_DSN)

    raw_session_id = "postgres-lock-test-" + secrets.token_urlsafe(16)
    session_hash = hash_session_id(raw_session_id)

    now = time.time()

    record = SessionRecord(
        session_hash=session_hash,
        user_id="postgres-lock-test-user",
        email="postgres-lock-test@example.com",
        access_token="old-access-token",
        refresh_token="old-refresh-token",
        token_expires_at=now + 2,
        expires_at=now + 3600,
        created_at=now,
        updated_at=now,
    )

    callback_count = 0
    callback_lock = threading.Lock()
    barrier = threading.Barrier(2)

    def refresh_callback(_record):
        nonlocal callback_count

        with callback_lock:
            callback_count += 1

        # Keep the row lock held briefly so the second worker must wait.
        time.sleep(0.5)

        refreshed_at = time.time()

        return (
            "new-access-token",
            "new-refresh-token",
            refreshed_at + 3600,
        )

    try:
        store.create(record)

        assert store.get_by_raw_id(raw_session_id) is not None, (
            "The test session was not saved in PostgreSQL."
        )

        def refresh_worker():
            barrier.wait(timeout=10)

            return store.refresh_session_locked(
                raw_session_id=raw_session_id,
                refresh_window_seconds=60,
                session_ttl_seconds=3600,
                refresh_callback=refresh_callback,
            )

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(refresh_worker),
                executor.submit(refresh_worker),
            ]

            results = [
                future.result(timeout=20)
                for future in futures
            ]

        assert callback_count == 1

        assert all(result is not None for result in results)

        assert all(
            result.access_token == "new-access-token"
            for result in results
        )

        assert all(
            result.refresh_token == "new-refresh-token"
            for result in results
        )

        saved_record = store.get_by_raw_id(raw_session_id)

        assert saved_record is not None
        assert saved_record.access_token == "new-access-token"

    finally:
        store.delete_by_raw_id(raw_session_id)
        store.close()
