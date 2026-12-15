"""Streamlit authentication integration with the FastAPI auth backend."""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Optional
from urllib.parse import urlparse

import httpx
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from log_redaction import install_log_redaction
from supabase_client import get_authenticated_supabase_client

logger = logging.getLogger(__name__)
install_log_redaction(logger)

SESSION_COOKIE_NAME = "ai_chat_session"


def _get_setting(name: str, default: str = "") -> str:
    try:
        value = st.secrets.get(name)
    except StreamlitSecretNotFoundError:
        value = None
    return (value or os.getenv(name) or default).strip()


def _clear_user_state() -> None:
    for key in ("user", "messages", "conversation_id", "history_selector", "auth_user_id", "backend_session_cookie"):
        st.session_state.pop(key, None)


def _should_bypass_proxy(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def _exchange_handoff(fastapi_internal_url: str, internal_secret: str, code: str) -> Optional[str]:
    try:
        with httpx.Client(
            timeout=3.0,
            trust_env=not _should_bypass_proxy(fastapi_internal_url),
        ) as client:
            resp = client.get(
                f"{fastapi_internal_url}/auth/internal/handoff",
                params={"code": code},
                headers={"X-Internal-Secret": internal_secret},
            )
    except Exception as exc:
        logger.warning("Session handoff request failed (%s)", type(exc).__name__)
        return None
    if resp.status_code != 200:
        return None
    return resp.json().get("session_cookie")


def _get_session_cookie() -> Optional[str]:
    return st.context.cookies.get(SESSION_COOKIE_NAME) or st.session_state.get(
        "backend_session_cookie"
    )

def _render_login_prompt(fastapi_public_url: str, message: Optional[str] = None) -> None:
    st.title("Welcome to AI Customer Support")
    if message:
        st.info(message)
    else:
        st.write("Sign in or create an account to continue.")

    col1, col2 = st.columns(2)
    with col1:
        st.link_button(
            "Sign In",
            f"{fastapi_public_url}/auth/login",
            type="primary",
            use_container_width=True,
        )
    with col2:
        st.link_button(
            "Create Account",
            f"{fastapi_public_url}/auth/signup",
            use_container_width=True,
        )


def _revoke_backend_session(
    fastapi_internal_url: str,
    internal_secret: str,
    session_cookie: str,
) -> None:
    try:
        with httpx.Client(
            timeout=5.0,
            trust_env=not _should_bypass_proxy(fastapi_internal_url),
        ) as client:
            client.post(
                f"{fastapi_internal_url}/auth/internal/logout",
                headers={
                    "X-Internal-Secret": internal_secret,
                    "X-Session-Cookie": session_cookie,
                },
            )
    except Exception as exc:
        logger.warning("Backend logout request failed (%s)", type(exc).__name__)


def require_authenticated_user() -> tuple[Optional[Any], Optional[dict[str, str]]]:
    """Verify the HttpOnly session cookie via FastAPI and return (supabase, user)."""
    fastapi_internal_url = _get_setting(
        "FASTAPI_INTERNAL_URL", "http://localhost:8000"
    ).rstrip("/")
    fastapi_public_url = _get_setting(
        "FASTAPI_PUBLIC_URL", "http://localhost:8000"
    ).rstrip("/")
    internal_secret = _get_setting("INTERNAL_API_SECRET")

    if not internal_secret:
        logger.error("INTERNAL_API_SECRET is not configured for Streamlit.")
        st.error("Authentication is misconfigured on the server.")
        return None, None

    handoff_code = st.query_params.get("handoff")
    if handoff_code:
        del st.query_params["handoff"]  # remove the code from the address bar
        exchanged = _exchange_handoff(fastapi_internal_url, internal_secret, handoff_code)
        if exchanged:
            st.session_state["backend_session_cookie"] = exchanged

    session_cookie = _get_session_cookie()
    if not session_cookie:
        _clear_user_state()
        logged_out_msg = (
            "You have been logged out."
            if st.session_state.pop("just_logged_out", False)
            else None
        )
        _render_login_prompt(fastapi_public_url, message=logged_out_msg)
        return None, None

    try:
        with httpx.Client(
            timeout=5.0,
            trust_env=not _should_bypass_proxy(fastapi_internal_url),
        ) as client:
            resp = client.get(
                f"{fastapi_internal_url}/auth/internal/session",
                headers={
                    "X-Internal-Secret": internal_secret,
                    "X-Session-Cookie": session_cookie,
                },
            )
    except Exception as exc:
        logger.warning("FastAPI session verification failed (%s)", type(exc).__name__)
        st.error("Authentication service is temporarily unavailable. Please try again.")
        return None, None

    if resp.status_code == 401:
        _clear_user_state()
        msg = (
            "You have been logged out."
            if st.session_state.pop("just_logged_out", False)
            else "Your session has expired. Please sign in again."
        )
        _render_login_prompt(fastapi_public_url, message=msg)
        return None, None

    if resp.status_code != 200:
        logger.warning("Unexpected auth verification status: %s", resp.status_code)
        st.error("Unable to verify your session. Please try again.")
        return None, None

    data = resp.json()
    user = data.get("user")
    access_token = data.get("access_token")
    if not isinstance(user, dict) or not user.get("id") or not access_token:
        _clear_user_state()
        _render_login_prompt(fastapi_public_url)
        return None, None

    # Isolate Streamlit session state if the authenticated user changes.
    if st.session_state.get("auth_user_id") != user["id"]:
        _clear_user_state()
        st.session_state["auth_user_id"] = user["id"]

    supabase = get_authenticated_supabase_client(access_token)

    st.sidebar.write(f"Logged in: {user.get('email', '')}")
    if st.sidebar.button("Logout"):
        _revoke_backend_session(fastapi_internal_url, internal_secret, session_cookie)
        _clear_user_state()
        st.session_state["just_logged_out"] = True
        st.rerun()

    return supabase, user
