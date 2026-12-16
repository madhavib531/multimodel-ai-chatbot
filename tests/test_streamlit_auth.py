from types import SimpleNamespace

import auth_ui


class FakeRerun(Exception):
    pass


class FakeStreamlit:
    def __init__(self, cookies=None, logout_clicked=False):
        self.context = SimpleNamespace(cookies=cookies or {})
        self.secrets = {}
        self.session_state = {}
        self.query_params = {}
        self.titles = []
        self.infos = []
        self.errors = []
        self.writes = []
        self.links = []
        self._logout_clicked = logout_clicked
        self.sidebar = self

    def title(self, text):
        self.titles.append(text)

    def info(self, text):
        self.infos.append(text)

    def error(self, text):
        self.errors.append(text)

    def write(self, text):
        self.writes.append(text)

    def columns(self, n):
        return [self for _ in range(n)]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def link_button(self, label, url, **kwargs):
        self.links.append((label, url))

    def button(self, label, **kwargs):
        if label == "Logout":
            return self._logout_clicked
        return False

    def rerun(self):
        raise FakeRerun()


def test_unauthenticated_user_sees_login_and_signup_links(monkeypatch):
    fake_st = FakeStreamlit(cookies={})
    monkeypatch.setattr(auth_ui, "st", fake_st)
    monkeypatch.setenv("INTERNAL_API_SECRET", "test-internal-secret")
    monkeypatch.setenv("FASTAPI_PUBLIC_URL", "http://localhost:8000")

    sb, user = auth_ui.require_authenticated_user()
    assert sb is None
    assert user is None
    assert ("Sign In", "http://localhost:8000/auth/login") in fake_st.links
    assert ("Create Account", "http://localhost:8000/auth/signup") in fake_st.links


def test_authenticated_user_gets_rls_client_and_no_token_in_session_state(monkeypatch):
    fake_st = FakeStreamlit(cookies={"ai_chat_session": "signed-cookie-abc"})
    monkeypatch.setattr(auth_ui, "st", fake_st)
    monkeypatch.setenv("INTERNAL_API_SECRET", "test-internal-secret")
    monkeypatch.setenv("FASTAPI_INTERNAL_URL", "http://localhost:8000")

    captured = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {
                "authenticated": True,
                "user": {"id": "user-1", "email": "alice@example.com"},
                "access_token": "jwt-alice-secret",
            }

    class FakeHttpxClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, headers=None):
            captured["url"] = url
            captured["headers"] = headers
            return FakeResponse()

    monkeypatch.setattr(auth_ui.httpx, "Client", FakeHttpxClient)
    monkeypatch.setattr(
        auth_ui,
        "get_authenticated_supabase_client",
        lambda token: SimpleNamespace(token=token),
    )

    sb, user = auth_ui.require_authenticated_user()
    assert user == {"id": "user-1", "email": "alice@example.com"}
    assert sb is not None
    assert sb.token == "jwt-alice-secret"
    assert captured["url"] == "http://localhost:8000/auth/internal/session"
    assert captured["headers"]["X-Internal-Secret"] == "test-internal-secret"
    assert captured["headers"]["X-Session-Cookie"] == "signed-cookie-abc"
    assert "access_token" not in fake_st.session_state
    assert "refresh_token" not in fake_st.session_state


def test_expired_session_clears_state_and_prompts_login(monkeypatch):
    fake_st = FakeStreamlit(cookies={"ai_chat_session": "expired-cookie"})
    fake_st.session_state["messages"] = [{"role": "user", "content": "hi"}]
    fake_st.session_state["conversation_id"] = "conv-1"
    monkeypatch.setattr(auth_ui, "st", fake_st)
    monkeypatch.setenv("INTERNAL_API_SECRET", "test-internal-secret")

    class FakeResponse:
        status_code = 401

    class FakeHttpxClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, headers=None):
            return FakeResponse()

    monkeypatch.setattr(auth_ui.httpx, "Client", FakeHttpxClient)

    sb, user = auth_ui.require_authenticated_user()
    assert sb is None
    assert user is None
    assert "messages" not in fake_st.session_state
    assert "conversation_id" not in fake_st.session_state
    assert any("expired" in msg.lower() for msg in fake_st.infos)


def test_user_switch_clears_previous_user_chat_state(monkeypatch):
    fake_st = FakeStreamlit(cookies={"ai_chat_session": "user2-cookie"})
    fake_st.session_state["auth_user_id"] = "user-1"
    fake_st.session_state["messages"] = [{"role": "user", "content": "user1 msg"}]
    fake_st.session_state["conversation_id"] = "conv-user1"
    monkeypatch.setattr(auth_ui, "st", fake_st)
    monkeypatch.setenv("INTERNAL_API_SECRET", "test-internal-secret")

    class FakeResponse:
        status_code = 200

        def json(self):
            return {
                "authenticated": True,
                "user": {"id": "user-2", "email": "bob@example.com"},
                "access_token": "jwt-bob",
            }

    class FakeHttpxClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, headers=None):
            return FakeResponse()

    monkeypatch.setattr(auth_ui.httpx, "Client", FakeHttpxClient)
    monkeypatch.setattr(
        auth_ui,
        "get_authenticated_supabase_client",
        lambda token: SimpleNamespace(token=token),
    )

    sb, user = auth_ui.require_authenticated_user()
    assert user is not None
    assert user["id"] == "user-2"
    assert sb is not None
    assert sb.token == "jwt-bob"
    assert fake_st.session_state["auth_user_id"] == "user-2"
    assert "messages" not in fake_st.session_state
    assert "conversation_id" not in fake_st.session_state


def test_logout_revokes_backend_session_and_reruns(monkeypatch):
    fake_st = FakeStreamlit(
        cookies={"ai_chat_session": "valid-cookie"},
        logout_clicked=True,
    )
    fake_st.session_state["messages"] = [{"role": "user", "content": "hi"}]
    monkeypatch.setattr(auth_ui, "st", fake_st)
    monkeypatch.setenv("INTERNAL_API_SECRET", "test-internal-secret")

    posted = {}

    class FakeGetResponse:
        status_code = 200

        def json(self):
            return {
                "authenticated": True,
                "user": {"id": "user-1", "email": "alice@example.com"},
                "access_token": "jwt-alice",
            }

    class FakePostResponse:
        status_code = 200

    class FakeHttpxClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, headers=None):
            return FakeGetResponse()

        def post(self, url, headers=None):
            posted["url"] = url
            posted["headers"] = headers
            return FakePostResponse()

    monkeypatch.setattr(auth_ui.httpx, "Client", FakeHttpxClient)
    monkeypatch.setattr(
        auth_ui,
        "get_authenticated_supabase_client",
        lambda token: SimpleNamespace(token=token),
    )

    try:
        auth_ui.require_authenticated_user()
        assert False, "Expected FakeRerun"
    except FakeRerun:
        pass

    assert posted["url"].endswith("/auth/internal/logout")
    assert posted["headers"]["X-Internal-Secret"] == "test-internal-secret"
    assert posted["headers"]["X-Session-Cookie"] == "valid-cookie"
    assert "messages" not in fake_st.session_state
    assert fake_st.session_state.get("just_logged_out") is True
