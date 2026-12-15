import concurrent.futures
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import auth_api
from session_store import (
    PostgresSessionStore,
    SessionRecord,
    SQLiteSessionStore,
    create_session_store,
    hash_session_id,
)


class FakeSupabaseAuth:
    def __init__(self, responses=None):
        self.responses = responses or {}
        self.signed_out = False
        self.refreshed_with = None

    def sign_up(self, payload):
        if "sign_up" in self.responses:
            val = self.responses["sign_up"]
            if isinstance(val, Exception):
                raise val
            return val
        return SimpleNamespace(
            user=SimpleNamespace(id="user-new", email=payload["email"]),
            session=SimpleNamespace(
                access_token="access-new",
                refresh_token="refresh-new",
                expires_in=3600,
                expires_at=time.time() + 3600,
            ),
        )

    def sign_in_with_password(self, payload):
        if "sign_in" in self.responses:
            val = self.responses["sign_in"]
            if isinstance(val, Exception):
                raise val
            return val
        return SimpleNamespace(
            user=SimpleNamespace(id="user-123", email=payload["email"]),
            session=SimpleNamespace(
                access_token="access-123",
                refresh_token="refresh-123",
                expires_in=3600,
                expires_at=time.time() + 3600,
            ),
        )

    def refresh_session(self, refresh_token):
        self.refreshed_with = refresh_token
        if "refresh" in self.responses:
            val = self.responses["refresh"]
            if isinstance(val, Exception):
                raise val
            return val
        return SimpleNamespace(
            user=SimpleNamespace(id="user-123", email="user@example.com"),
            session=SimpleNamespace(
                access_token="access-rotated",
                refresh_token="refresh-rotated",
                expires_in=3600,
                expires_at=time.time() + 3600,
            ),
        )

    def set_session(self, access_token, refresh_token):
        self._session = (access_token, refresh_token)

    def sign_out(self):
        self.signed_out = True


class FakeSupabaseClient:
    def __init__(self, responses=None):
        self.auth = FakeSupabaseAuth(responses)


@pytest.fixture()
def isolated_auth_api(tmp_path, monkeypatch):
    db_file = tmp_path / "test_sessions.db"
    store = SQLiteSessionStore(str(db_file))
    monkeypatch.setattr(auth_api, "session_store", store)
    fake_sb = FakeSupabaseClient()
    monkeypatch.setattr(auth_api, "create_supabase_client", lambda: fake_sb)
    auth_api.rate_limiter.reset()
    return store, fake_sb


def _get_csrf(client: TestClient) -> str:
    res = client.get("/auth/csrf")
    assert res.status_code == 200
    return res.json()["csrf_token"]


def test_session_store_hashes_session_id(tmp_path):
    store = SQLiteSessionStore(str(tmp_path / "hash.db"))
    raw_id = "super-secret-raw-session-id"
    expected_hash = hash_session_id(raw_id)
    now = time.time()

    store.create(
        SessionRecord(
            session_hash=expected_hash,
            user_id="u1",
            email="u1@example.com",
            access_token="tok",
            refresh_token="ref",
            token_expires_at=now + 3600,
            expires_at=now + 7200,
            created_at=now,
            updated_at=now,
        )
    )

    loaded = store.get_by_raw_id(raw_id)
    assert loaded is not None
    assert loaded.session_hash == expected_hash
    assert loaded.session_hash != raw_id


def test_production_requires_postgres_dsn():
    with pytest.raises(ValueError, match="SESSION_DATABASE_URL"):
        create_session_store("production", postgres_dsn="")

    pg_store = PostgresSessionStore("postgresql://user:pass@localhost:5432/db", init_on_start=False)
    assert pg_store.dsn.startswith("postgresql://")


def test_signup_login_me_and_no_tokens_exposed(isolated_auth_api):
    store, _ = isolated_auth_api
    client = TestClient(auth_api.app)

    csrf = _get_csrf(client)
    signup_res = client.post(
        "/auth/signup",
        json={"email": "alice@example.com", "password": "Password123!", "confirm_password": "Password123!"},
        headers={"X-CSRF-Token": csrf, "Origin": "http://localhost:8000"},
    )
    assert signup_res.status_code == 201
    assert "access_token" not in signup_res.text
    assert "refresh_token" not in signup_res.text
    assert auth_api.settings.session_cookie_name in signup_res.cookies

    me_res = client.get("/auth/me")
    assert me_res.status_code == 200
    me_data = me_res.json()
    assert me_data["authenticated"] is True
    assert me_data["user"]["email"] == "alice@example.com"
    assert "access_token" not in me_data
    assert "refresh_token" not in me_data


def test_login_sets_httponly_cookie_and_rejects_invalid_credentials(isolated_auth_api, monkeypatch):
    client = TestClient(auth_api.app)
    csrf = _get_csrf(client)

    # Valid login
    login_res = client.post(
        "/auth/login",
        json={"email": "bob@example.com", "password": "Password123!"},
        headers={"X-CSRF-Token": csrf, "Origin": "http://localhost:8000"},
    )
    assert login_res.status_code == 200
    set_cookie = login_res.headers.get("set-cookie", "").lower()
    assert "httponly" in set_cookie
    assert "samesite=lax" in set_cookie

    # Invalid login
    failing_sb = FakeSupabaseClient({"sign_in": RuntimeError("Invalid login credentials")})
    monkeypatch.setattr(auth_api, "create_supabase_client", lambda: failing_sb)
    bad_res = client.post(
        "/auth/login",
        json={"email": "bob@example.com", "password": "wrong"},
        headers={"X-CSRF-Token": csrf, "Origin": "http://localhost:8000"},
    )
    assert bad_res.status_code == 401


def test_csrf_and_origin_protection(isolated_auth_api):
    client = TestClient(auth_api.app)
    csrf = _get_csrf(client)

    # Missing CSRF
    no_csrf = client.post(
        "/auth/login",
        json={"email": "bob@example.com", "password": "Password123!"},
        headers={"Origin": "http://localhost:8000"},
    )
    assert no_csrf.status_code == 403

    # Disallowed Origin
    bad_origin = client.post(
        "/auth/login",
        json={"email": "bob@example.com", "password": "Password123!"},
        headers={"X-CSRF-Token": csrf, "Origin": "https://evil.example.com"},
    )
    assert bad_origin.status_code == 403


def test_internal_session_and_refresh_token_rotation(isolated_auth_api):
    store, fake_sb = isolated_auth_api
    client = TestClient(auth_api.app)
    csrf = _get_csrf(client)

    client.post(
        "/auth/login",
        json={"email": "bob@example.com", "password": "Password123!"},
        headers={"X-CSRF-Token": csrf, "Origin": "http://localhost:8000"},
    )

    cookie_val = client.cookies.get(auth_api.settings.session_cookie_name)
    raw_id = auth_api._unsign_session_cookie(cookie_val)
    assert raw_id is not None

    # Force token close to expiration to trigger refresh-token rotation
    store.update_tokens(
        raw_session_id=raw_id,
        access_token="access-123",
        refresh_token="refresh-123",
        token_expires_at=time.time() - 10,
        expires_at=time.time() + 3600,
    )

    # Without internal secret -> 401
    unauth = client.get("/auth/internal/session", headers={"X-Session-Cookie": cookie_val})
    assert unauth.status_code == 401

    # With internal secret -> rotates token and returns new access_token
    internal_res = client.get(
        "/auth/internal/session",
        headers={
            "X-Internal-Secret": auth_api.settings.internal_api_secret,
            "X-Session-Cookie": cookie_val,
        },
    )
    assert internal_res.status_code == 200
    data = internal_res.json()
    assert data["access_token"] == "access-rotated"
    assert fake_sb.auth.refreshed_with == "refresh-123"

    updated_record = store.get_by_raw_id(raw_id)
    assert updated_record is not None
    assert updated_record.refresh_token == "refresh-rotated"


def test_session_expiration_and_logout_revocation(isolated_auth_api):
    store, fake_sb = isolated_auth_api
    client = TestClient(auth_api.app)
    csrf = _get_csrf(client)

    client.post(
        "/auth/login",
        json={"email": "bob@example.com", "password": "Password123!"},
        headers={"X-CSRF-Token": csrf, "Origin": "http://localhost:8000"},
    )
    cookie_val = client.cookies.get(auth_api.settings.session_cookie_name)
    raw_id = auth_api._unsign_session_cookie(cookie_val)

    # Expire session
    store.update_tokens(
        raw_session_id=raw_id,
        access_token="access-123",
        refresh_token="refresh-123",
        token_expires_at=time.time() + 3600,
        expires_at=time.time() - 5,
    )
    assert client.get("/auth/me").status_code == 401


def test_concurrent_token_refresh_calls_refresh_once(isolated_auth_api, monkeypatch):
    store, _ = isolated_auth_api
    refresh_calls = 0
    call_lock = threading.Lock()

    class CountingAuth(FakeSupabaseAuth):
        def refresh_session(self, refresh_token):
            nonlocal refresh_calls
            with call_lock:
                refresh_calls += 1
            time.sleep(0.1)
            return SimpleNamespace(
                user=SimpleNamespace(id="user-123", email="bob@example.com"),
                session=SimpleNamespace(
                    access_token="access-rotated-once",
                    refresh_token="refresh-rotated-once",
                    expires_in=3600,
                    expires_at=time.time() + 3600,
                ),
            )

    monkeypatch.setattr(
        auth_api, "create_supabase_client", lambda: SimpleNamespace(auth=CountingAuth())
    )

    client = TestClient(auth_api.app)
    csrf = _get_csrf(client)
    client.post(
        "/auth/login",
        json={"email": "bob@example.com", "password": "Password123!"},
        headers={"X-CSRF-Token": csrf, "Origin": "http://localhost:8000"},
    )
    cookie_val = client.cookies.get(auth_api.settings.session_cookie_name)
    raw_id = auth_api._unsign_session_cookie(cookie_val)
    assert raw_id is not None

    store.update_tokens(
        raw_session_id=raw_id,
        access_token="access-123",
        refresh_token="refresh-123",
        token_expires_at=time.time() - 10,
        expires_at=time.time() + 3600,
    )

    def _call_internal():
        with TestClient(auth_api.app) as c:
            return c.get(
                "/auth/internal/session",
                headers={
                    "X-Internal-Secret": auth_api.settings.internal_api_secret,
                    "X-Session-Cookie": cookie_val,
                },
            )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_call_internal)
        f2 = pool.submit(_call_internal)
        r1, r2 = f1.result(), f2.result()

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.json()["access_token"] == "access-rotated-once"
    assert r2.json()["access_token"] == "access-rotated-once"
    assert refresh_calls == 1
    assert store.get_by_raw_id(raw_id) is not None


def test_missing_origin_and_referer_is_rejected(isolated_auth_api):
    client = TestClient(auth_api.app)
    csrf = _get_csrf(client)

    res = client.post(
        "/auth/login",
        json={"email": "bob@example.com", "password": "Password123!"},
        headers={"X-CSRF-Token": csrf},
    )
    assert res.status_code == 403


def test_production_secret_validation(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("SESSION_SECRET_KEY", "short-secret")
    monkeypatch.setenv("INTERNAL_API_SECRET", "a" * 40)
    with pytest.raises(ValueError, match="at least 32 characters"):
        auth_api.AuthSettings()

    monkeypatch.setenv("SESSION_SECRET_KEY", "a" * 40)
    monkeypatch.setenv("INTERNAL_API_SECRET", "a" * 40)
    with pytest.raises(ValueError, match="must be distinct"):
        auth_api.AuthSettings()


def test_stale_cookie_cleared_on_login_page(isolated_auth_api):
    client = TestClient(auth_api.app)
    client.cookies.set(auth_api.settings.session_cookie_name, "invalid-or-expired-cookie")
    res = client.get("/auth/login")
    assert res.status_code == 200
    set_cookie = res.headers.get("set-cookie", "").lower()
    assert f"{auth_api.settings.session_cookie_name}=\"\"" in set_cookie or "max-age=0" in set_cookie
    assert store.get_by_raw_id(raw_id) is None

    # Re-login and test logout revocation
    client.post(
        "/auth/login",
        json={"email": "bob@example.com", "password": "Password123!"},
        headers={"X-CSRF-Token": csrf, "Origin": "http://localhost:8000"},
    )
    assert client.get("/auth/me").status_code == 200

    logout_res = client.post(
        "/auth/logout",
        json={},
        headers={"X-CSRF-Token": csrf, "Origin": "http://localhost:8000"},
    )
    assert logout_res.status_code == 200
    assert fake_sb.auth.signed_out is True
    assert client.get("/auth/me").status_code == 401


def test_concurrent_token_refresh_calls_refresh_once(isolated_auth_api, monkeypatch):
    store, _ = isolated_auth_api
    refresh_calls = 0
    call_lock = threading.Lock()

    class CountingAuth(FakeSupabaseAuth):
        def refresh_session(self, refresh_token):
            nonlocal refresh_calls
            with call_lock:
                refresh_calls += 1
            time.sleep(0.1)
            return SimpleNamespace(
                user=SimpleNamespace(id="user-123", email="bob@example.com"),
                session=SimpleNamespace(
                    access_token="access-rotated-once",
                    refresh_token="refresh-rotated-once",
                    expires_in=3600,
                    expires_at=time.time() + 3600,
                ),
            )

    monkeypatch.setattr(
        auth_api, "create_supabase_client", lambda: SimpleNamespace(auth=CountingAuth())
    )

    client = TestClient(auth_api.app)
    csrf = _get_csrf(client)
    client.post(
        "/auth/login",
        json={"email": "bob@example.com", "password": "Password123!"},
        headers={"X-CSRF-Token": csrf, "Origin": "http://localhost:8000"},
    )
    cookie_val = client.cookies.get(auth_api.settings.session_cookie_name)
    raw_id = auth_api._unsign_session_cookie(cookie_val)
    assert raw_id is not None

    store.update_tokens(
        raw_session_id=raw_id,
        access_token="access-123",
        refresh_token="refresh-123",
        token_expires_at=time.time() - 10,
        expires_at=time.time() + 3600,
    )

    def _call_internal():
        with TestClient(auth_api.app) as c:
            return c.get(
                "/auth/internal/session",
                headers={
                    "X-Internal-Secret": auth_api.settings.internal_api_secret,
                    "X-Session-Cookie": cookie_val,
                },
            )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_call_internal)
        f2 = pool.submit(_call_internal)
        r1, r2 = f1.result(), f2.result()

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.json()["access_token"] == "access-rotated-once"
    assert r2.json()["access_token"] == "access-rotated-once"
    assert refresh_calls == 1
    assert store.get_by_raw_id(raw_id) is not None


def test_missing_origin_and_referer_is_rejected(isolated_auth_api):
    client = TestClient(auth_api.app)
    csrf = _get_csrf(client)

    res = client.post(
        "/auth/login",
        json={"email": "bob@example.com", "password": "Password123!"},
        headers={"X-CSRF-Token": csrf},
    )
    assert res.status_code == 403


def test_production_secret_validation(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("SESSION_SECRET_KEY", "short-secret")
    monkeypatch.setenv("INTERNAL_API_SECRET", "a" * 40)
    with pytest.raises(ValueError, match="at least 32 characters"):
        auth_api.AuthSettings()

    monkeypatch.setenv("SESSION_SECRET_KEY", "a" * 40)
    monkeypatch.setenv("INTERNAL_API_SECRET", "a" * 40)
    with pytest.raises(ValueError, match="must be distinct"):
        auth_api.AuthSettings()


def test_stale_cookie_cleared_on_login_page(isolated_auth_api):
    client = TestClient(auth_api.app)
    client.cookies.set(auth_api.settings.session_cookie_name, "invalid-or-expired-cookie")
    res = client.get("/auth/login")
    assert res.status_code == 200
    set_cookie = res.headers.get("set-cookie", "").lower()
    assert f"{auth_api.settings.session_cookie_name}=\"\"" in set_cookie or "max-age=0" in set_cookie

