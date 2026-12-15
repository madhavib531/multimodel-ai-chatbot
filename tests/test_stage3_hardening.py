import logging
from types import SimpleNamespace

from fastapi.testclient import TestClient

import auth_api
from log_redaction import install_log_redaction, redact_sensitive_text
from tests.test_auth_api import FakeSupabaseClient
from session_store import (
    BaseSessionStore,
    PostgresSessionStore,
    SessionRecord,
    create_session_store,
    generate_session_id,
    hash_session_id,
)


def test_login_and_signup_rate_limiting_and_reset(tmp_path, monkeypatch):
    from session_store import SQLiteSessionStore

    store = SQLiteSessionStore(str(tmp_path / "rl.db"))
    monkeypatch.setattr(auth_api, "session_store", store)
    monkeypatch.setattr(auth_api, "create_supabase_client", lambda: FakeSupabaseClient())

    limiter = auth_api.SlidingWindowRateLimiter(max_attempts=2, window_seconds=10)
    monkeypatch.setattr(auth_api, "rate_limiter", limiter)

    now = [100.0]
    monkeypatch.setattr(auth_api.time, "monotonic", lambda: now[0])

    client = TestClient(auth_api.app)
    csrf = client.get("/auth/csrf").json()["csrf_token"]

    # Login: 2 allowed, 3rd blocked with 429
    for _ in range(2):
        r = client.post(
            "/auth/login",
            json={"email": "bob@example.com", "password": "Password123!"},
            headers={"X-CSRF-Token": csrf, "Origin": "http://localhost:8000"},
        )
        assert r.status_code == 200

    blocked = client.post(
        "/auth/login",
        json={"email": "bob@example.com", "password": "Password123!"},
        headers={"X-CSRF-Token": csrf, "Origin": "http://localhost:8000"},
    )
    assert blocked.status_code == 429
    assert "retry-after" in {k.lower() for k in blocked.headers.keys()}

    # Signup has its own bucket: 2 allowed, 3rd blocked
    for _ in range(2):
        r = client.post(
            "/auth/signup",
            json={"email": "alice@example.com", "password": "Password123!", "confirm_password": "Password123!"},
            headers={"X-CSRF-Token": csrf, "Origin": "http://localhost:8000"},
        )
        assert r.status_code == 201

    blocked_signup = client.post(
        "/auth/signup",
        json={"email": "alice@example.com", "password": "Password123!", "confirm_password": "Password123!"},
        headers={"X-CSRF-Token": csrf, "Origin": "http://localhost:8000"},
    )
    assert blocked_signup.status_code == 429

    # Advance clock past window -> rate limit resets
    now[0] += 11.0
    after_reset = client.post(
        "/auth/login",
        json={"email": "bob@example.com", "password": "Password123!"},
        headers={"X-CSRF-Token": csrf, "Origin": "http://localhost:8000"},
    )
    assert after_reset.status_code == 200


def test_client_ip_ignores_untrusted_forwarded_headers():
    # Untrusted peer spoofing X-Forwarded-For -> ignored
    untrusted_req = SimpleNamespace(
        client=SimpleNamespace(host="203.0.113.50"),
        headers={"x-forwarded-for": "1.2.3.4", "x-real-ip": "5.6.7.8"},
    )
    assert auth_api._get_client_ip(untrusted_req) == "203.0.113.50"

    # Trusted proxy (127.0.0.1) forwarding real client IP -> extracted right-to-left
    trusted_req = SimpleNamespace(
        client=SimpleNamespace(host="127.0.0.1"),
        headers={"x-forwarded-for": "198.51.100.22, 127.0.0.1"},
    )
    assert auth_api._get_client_ip(trusted_req) == "198.51.100.22"


def test_health_and_readiness_endpoints(tmp_path, monkeypatch):
    from session_store import SQLiteSessionStore

    store = SQLiteSessionStore(str(tmp_path / "health.db"))
    monkeypatch.setattr(auth_api, "session_store", store)
    client = TestClient(auth_api.app)

    assert client.get("/health").json() == {"status": "healthy"}

    # Ready when both store and Supabase are reachable
    monkeypatch.setattr(auth_api, "_check_supabase_reachable", lambda: True)
    ready_res = client.get("/ready")
    assert ready_res.status_code == 200
    assert ready_res.json() == {
        "status": "ready",
        "checks": {"session_store": "ok", "supabase": "ok"},
    }

    sb_res = client.get("/supabase-status")
    assert sb_res.status_code == 200
    assert sb_res.json() == {"configured": True, "reachable": True}

    # Not ready (503) when Supabase is unreachable; no secrets exposed
    monkeypatch.setattr(auth_api, "_check_supabase_reachable", lambda: False)
    down_res = client.get("/ready")
    assert down_res.status_code == 503
    assert down_res.json() == {
        "status": "not_ready",
        "checks": {"session_store": "ok", "supabase": "unavailable"},
    }
    assert "http" not in down_res.text.lower()


def test_sensitive_information_redaction():
    raw = (
        "Authorization: Bearer abc.def.ghi "
        "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1MSJ9.sig123 "
        "key=sk-or-v1-1234567890abcdef "
        "sb=sb_publishable_xyz123 "
        "ai_chat_session=signed-secret-cookie; "
        '{"password": "MySecretPassword!"}'
    )
    redacted = redact_sensitive_text(raw)
    assert "abc.def.ghi" not in redacted
    assert "eyJhbGciOiJIUzI1NiJ9" not in redacted
    assert "sk-or-v1-1234567890abcdef" not in redacted
    assert "sb_publishable_xyz123" not in redacted
    assert "signed-secret-cookie" not in redacted
    assert "MySecretPassword!" not in redacted

    # Verify logging filter redacts log records
    records = []

    class CaptureHandler(logging.Handler):
        def emit(self, record):
            records.append(self.format(record))

    test_logger = logging.getLogger("test_redaction_logger")
    test_logger.setLevel(logging.INFO)
    test_logger.handlers.clear()
    test_logger.addHandler(CaptureHandler())
    install_log_redaction(test_logger)

    test_logger.info("Failed with token %s", "Bearer secret-jwt-token")
    assert len(records) == 1
    assert "secret-jwt-token" not in records[0]
    assert "[REDACTED]" in records[0]

def test_sensitive_information_redacts_exception_text():
    secret = "Bearer exception-secret-token"

    try:
        raise RuntimeError(f"Authentication failed: {secret}")
    except RuntimeError as exc:
        redacted = redact_sensitive_text(str(exc))

    assert secret not in redacted
    assert "[REDACTED]" in redacted