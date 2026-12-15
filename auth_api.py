"""FastAPI authentication and server-side session service.

Handles Supabase email/password signup and login, server-side session
persistence (SQLite in development, PostgreSQL in production), opaque
HttpOnly session cookies, CSRF protection, origin validation, token
refresh rotation, and logout revocation.
"""

from __future__ import annotations

import html
import ipaddress
import logging
import os
import re
import secrets
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse
from contextlib import asynccontextmanager

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from itsdangerous import BadSignature, SignatureExpired, URLSafeSerializer, URLSafeTimedSerializer
from pydantic import BaseModel, EmailStr, ValidationError

from log_redaction import install_log_redaction
from session_store import (
    BaseSessionStore,
    PostgresSessionStore,
    SessionRecord,
    create_session_store,
    generate_session_id,
    hash_session_id,
)
from supabase_client import create_supabase_client

load_dotenv(Path(__file__).resolve().parent / ".env")

logger = logging.getLogger(__name__)
install_log_redaction(logger)
install_log_redaction(logging.getLogger())
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
PASSWORD_PATTERN = re.compile(r"(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[^A-Za-z0-9]).{8,72}")
def _parse_origin(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}".lower()
    return url.strip().rstrip("/").lower()


class AuthSettings:
    """Environment-aware configuration for FastAPI authentication."""

    def __init__(self) -> None:
        self.environment = os.getenv("ENVIRONMENT", "development").strip().lower()
        self.is_production = self.environment == "production"

        self.supabase_url = os.getenv("SUPABASE_URL", "").strip()
        self.supabase_key = os.getenv("SUPABASE_PUBLISHABLE_KEY", "").strip()
        if not self.supabase_url or not self.supabase_key:
            raise ValueError("Supabase configuration is missing.")

        secret = os.getenv("SESSION_SECRET_KEY", "").strip()
        if not secret:
            if self.is_production:
                raise ValueError("SESSION_SECRET_KEY is required in production.")
            secret = "dev-only-insecure-session-secret-change-me"
        if self.is_production and len(secret) < 32:
            raise ValueError(
                "SESSION_SECRET_KEY must be at least 32 characters in production."
            )
        self.session_secret_key = secret

        internal_secret = os.getenv("INTERNAL_API_SECRET", "").strip()
        if not internal_secret:
            if self.is_production:
                raise ValueError("INTERNAL_API_SECRET is required in production.")
            internal_secret = "dev-only-internal-secret-change-me"
        if self.is_production and len(internal_secret) < 32:
            raise ValueError(
                "INTERNAL_API_SECRET must be at least 32 characters in production."
            )
        if self.is_production and secrets.compare_digest(secret, internal_secret):
            raise ValueError(
                "SESSION_SECRET_KEY and INTERNAL_API_SECRET must be distinct in production."
            )
        self.internal_api_secret = internal_secret

        self.session_ttl_seconds = int(os.getenv("SESSION_TTL_SECONDS", "604800"))
        self.token_refresh_window_seconds = int(
            os.getenv("TOKEN_REFRESH_WINDOW_SECONDS", "60")
        )
        self.csrf_ttl_seconds = int(os.getenv("CSRF_TTL_SECONDS", "3600"))

        self.fastapi_public_url = os.getenv(
            "FASTAPI_PUBLIC_URL", "http://localhost:8000"
        ).rstrip("/")
        self.streamlit_app_url = os.getenv(
            "STREAMLIT_APP_URL", "http://localhost:8501"
        ).rstrip("/")

        raw_origins = os.getenv(
            "ALLOWED_ORIGINS",
            f"{self.fastapi_public_url},{self.streamlit_app_url}",
        )
        self.allowed_origins = [
            _parse_origin(o) for o in raw_origins.split(",") if o.strip()
        ]

        self.sqlite_path = os.getenv("SESSION_SQLITE_PATH", ".sessions.db")
        self.postgres_dsn = (
            os.getenv("SESSION_DATABASE_URL") or os.getenv("DATABASE_URL") or ""
        ).strip()

        self.session_cookie_name = "ai_chat_session"
        self.csrf_cookie_name = "ai_chat_csrf"

        self.rate_limit_max_attempts = max(
            1, int(os.getenv("AUTH_RATE_LIMIT_MAX_ATTEMPTS", "10"))
        )
        self.rate_limit_window_seconds = max(
            1, int(os.getenv("AUTH_RATE_LIMIT_WINDOW_SECONDS", "60"))
        )
        raw_proxies = os.getenv("TRUSTED_PROXY_IPS", "127.0.0.1,::1")
        self.trusted_proxy_networks = []
        for entry in raw_proxies.split(","):
            item = entry.strip()
            if item:
                self.trusted_proxy_networks.append(
                    ipaddress.ip_network(item, strict=False)
                )


settings = AuthSettings()

session_store: BaseSessionStore = create_session_store(
    environment=settings.environment,
    sqlite_path=settings.sqlite_path,
    postgres_dsn=settings.postgres_dsn,
)

_session_serializer = URLSafeSerializer(
    settings.session_secret_key, salt="ai-chat-session-cookie"
)
_csrf_serializer = URLSafeTimedSerializer(
    settings.session_secret_key, salt="ai-chat-csrf-token"
)

_HANDOFF_TTL_SECONDS = 60
_handoffs: dict[str, tuple[str, float]] = {}
_handoff_lock = threading.Lock()


def _create_handoff(raw_session_id: str) -> str:
    code = secrets.token_urlsafe(32)
    now = time.time()
    with _handoff_lock:
        for key, (_, expires_at) in list(_handoffs.items()):
            if expires_at < now:
                _handoffs.pop(key, None)
        _handoffs[code] = (
            _sign_session_cookie(raw_session_id),
            now + _HANDOFF_TTL_SECONDS,
        )
    return code


def _consume_handoff(code: str) -> Optional[str]:
    with _handoff_lock:
        item = _handoffs.pop(code, None)  # single use
    if item is None:
        return None
    signed_cookie, expires_at = item
    return signed_cookie if time.time() <= expires_at else None

class AuthCredentials(BaseModel):
    email: EmailStr
    password: str


class SignupCredentials(BaseModel):
    email: EmailStr
    password: str
    confirm_password: Optional[str] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield

    close = getattr(session_store, "close", None)

    if callable(close):
        close()


app = FastAPI(
    title="AI Chatbot Authentication API",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-CSRF-Token"],
)


# ---------------------------------------------------------------------------
# Cookie, CSRF & Origin Helpers
# ---------------------------------------------------------------------------


def _sign_session_cookie(raw_session_id: str) -> str:
    return _session_serializer.dumps(raw_session_id)


def _unsign_session_cookie(cookie_value: Optional[str]) -> Optional[str]:
    if not cookie_value:
        return None
    try:
        raw = _session_serializer.loads(cookie_value)
        return raw if isinstance(raw, str) and raw else None
    except BadSignature:
        return None


def _issue_csrf_token(response: Response) -> str:
    token = _csrf_serializer.dumps({"nonce": secrets.token_urlsafe(16)})
    response.set_cookie(
        key=settings.csrf_cookie_name,
        value=token,
        max_age=settings.csrf_ttl_seconds,
        httponly=True,
        secure=settings.is_production,
        samesite="lax",
        path="/",
    )
    return token


def _validate_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    referer = request.headers.get("referer")
    candidate = origin or referer
    if not candidate:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Missing Origin or Referer header.",
        )
    parsed = _parse_origin(candidate)
    if parsed not in settings.allowed_origins:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Request origin is not allowed.",
        )


def _validate_csrf(request: Request, submitted_token: Optional[str]) -> None:
    cookie_token = request.cookies.get(settings.csrf_cookie_name)
    header_token = request.headers.get("x-csrf-token")
    token = submitted_token or header_token

    if not cookie_token or not token:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Missing CSRF token.",
        )
    if not secrets.compare_digest(cookie_token, token):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="CSRF token mismatch.",
        )
    try:
        _csrf_serializer.loads(token, max_age=settings.csrf_ttl_seconds)
    except (BadSignature, SignatureExpired) as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or expired CSRF token.",
        ) from exc


def _set_session_cookie(response: Response, raw_session_id: str) -> None:
    signed = _sign_session_cookie(raw_session_id)
    response.set_cookie(
        key=settings.session_cookie_name,
        value=signed,
        max_age=settings.session_ttl_seconds,
        httponly=True,
        secure=settings.is_production,
        samesite="lax",
        path="/",
    )


def _clear_session_cookie(response: Response) -> None:
    response.delete_cookie(
        key=settings.session_cookie_name,
        path="/",
        httponly=True,
        secure=settings.is_production,
        samesite="lax",
    )


def _require_internal_secret(x_internal_secret: Optional[str]) -> None:
    if not x_internal_secret or not secrets.compare_digest(
        x_internal_secret, settings.internal_api_secret
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized internal request.",
        )


# ---------------------------------------------------------------------------
# Rate Limiting & Trusted Proxy IP Extraction
# ---------------------------------------------------------------------------


def _is_trusted_proxy(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return any(addr in net for net in settings.trusted_proxy_networks)


def _get_client_ip(request: Request) -> str:
    peer_ip = request.client.host if request.client and request.client.host else ""
    if peer_ip and _is_trusted_proxy(peer_ip):
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            for candidate in reversed(parts):
                try:
                    ipaddress.ip_address(candidate)
                except ValueError:
                    continue
                if not _is_trusted_proxy(candidate):
                    return candidate
        x_real = request.headers.get("x-real-ip", "").strip()
        if x_real:
            try:
                ipaddress.ip_address(x_real)
                return x_real
            except ValueError:
                pass
    return peer_ip or "unknown"


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter."""

    def __init__(self, max_attempts: int, window_seconds: int) -> None:
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._buckets: dict[tuple[str, str], deque[float]] = {}

    def check_and_record(self, action: str, client_ip: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        key = (action, client_ip)
        with self._lock:
            bucket = self._buckets.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_attempts:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


class PostgresSlidingWindowRateLimiter:
    """PostgreSQL-backed sliding-window limiter shared across workers."""

    def __init__(
        self,
        pool,
        max_attempts: int,
        window_seconds: int,
    ) -> None:
        self.pool = pool
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds

        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS auth_rate_limit_attempts (
                        action TEXT NOT NULL,
                        client_ip TEXT NOT NULL,
                        attempted_at DOUBLE PRECISION NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_auth_rate_limit_lookup
                    ON auth_rate_limit_attempts (action, client_ip, attempted_at)
                    """
                )
            conn.commit()

    def check_and_record(
        self,
        action: str,
        client_ip: str,
    ) -> tuple[bool, int]:
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                # Serialize requests for the same action and IP.
                cur.execute(
                    """
                    SELECT pg_advisory_xact_lock(
                        hashtextextended(%s, 0)
                    )
                    """,
                    (f"{action}:{client_ip}",),
                )

                now = time.time()
                cutoff = now - self.window_seconds

                # Remove expired attempts for this key.
                cur.execute(
                    """
                    DELETE FROM auth_rate_limit_attempts
                    WHERE action = %s
                      AND client_ip = %s
                      AND attempted_at <= %s
                    """,
                    (action, client_ip, cutoff),
                )

                cur.execute(
                    """
                        SELECT
                        COUNT(*) AS attempt_count,
                        MIN(attempted_at) AS oldest_attempt
                    FROM auth_rate_limit_attempts
                    WHERE action = %s
                    AND client_ip = %s
                    """,

                    (action, client_ip),
                )
                row = cur.fetchone()
                count = row["attempt_count"]
                oldest_attempt = row["oldest_attempt"]

                if count >= self.max_attempts:
                    retry_after = max(
                        1,
                        int(self.window_seconds - (now - oldest_attempt)) + 1,
                    )
                    conn.commit()
                    return False, retry_after

                cur.execute(
                    """
                    INSERT INTO auth_rate_limit_attempts (
                        action, client_ip, attempted_at
                    )
                    VALUES (%s, %s, %s)
                    """,
                    (action, client_ip, now),
                )

            conn.commit()

        return True, 0

    def cleanup_expired(self) -> int:
        """Remove expired rate-limit attempts."""
        cutoff = time.time() - self.window_seconds

        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    DELETE FROM auth_rate_limit_attempts
                    WHERE attempted_at <= %s
                    """,
                    (cutoff,),
                )
                deleted = cur.rowcount
            conn.commit()

        return deleted

if isinstance(session_store, PostgresSessionStore):
    rate_limiter = PostgresSlidingWindowRateLimiter(
        pool=session_store.pool,
        max_attempts=settings.rate_limit_max_attempts,
        window_seconds=settings.rate_limit_window_seconds,
    )
else:
    rate_limiter = SlidingWindowRateLimiter(
        max_attempts=settings.rate_limit_max_attempts,
        window_seconds=settings.rate_limit_window_seconds,
    )


# ---------------------------------------------------------------------------
# Session Lifecycle Helpers
# ---------------------------------------------------------------------------


def _create_server_session(auth_response: Any) -> str:
    user = getattr(auth_response, "user", None)
    session = getattr(auth_response, "session", None)
    if user is None or session is None:
        raise ValueError("Supabase did not return a valid user and session.")

    now = time.time()
    expires_in = getattr(session, "expires_in", None) or 3600
    token_expires_at = float(getattr(session, "expires_at", None) or (now + expires_in))

    raw_session_id = generate_session_id()
    record = SessionRecord(
        session_hash=hash_session_id(raw_session_id),
        user_id=str(user.id),
        email=str(user.email or ""),
        access_token=str(session.access_token),
        refresh_token=str(session.refresh_token),
        token_expires_at=token_expires_at,
        expires_at=now + settings.session_ttl_seconds,
        created_at=now,
        updated_at=now,
    )
    session_store.create(record)
    return raw_session_id


_cleanup_lock = threading.Lock()
_last_cleanup_ts = 0.0
_CLEANUP_INTERVAL_SECONDS = 300.0


def _maybe_cleanup_expired_sessions() -> None:
    global _last_cleanup_ts
    now = time.time()
    if now - _last_cleanup_ts < _CLEANUP_INTERVAL_SECONDS:
        return
    if not _cleanup_lock.acquire(blocking=False):
        return
    try:
        if time.time() - _last_cleanup_ts >= _CLEANUP_INTERVAL_SECONDS:
            session_store.delete_expired()
            _last_cleanup_ts = time.time()
    except Exception as exc:
        logger.warning("Expired session cleanup failed (%s)", type(exc).__name__)
    finally:
        _cleanup_lock.release()


def _refresh_supabase_tokens(refresh_token: str) -> Optional[tuple[str, str, float]]:
    try:
        sb = create_supabase_client()
        refreshed = sb.auth.refresh_session(refresh_token)
        new_session = getattr(refreshed, "session", None)
        if new_session is None or not getattr(new_session, "access_token", None):
            return None

        now = time.time()
        expires_in = getattr(new_session, "expires_in", None) or 3600
        new_token_exp = float(
            getattr(new_session, "expires_at", None) or (now + expires_in)
        )
        new_refresh = str(
            getattr(new_session, "refresh_token", None) or refresh_token
        )
        new_access = str(new_session.access_token)
        return (new_access, new_refresh, new_token_exp)
    except Exception as exc:
        logger.warning("Supabase token refresh failed (%s)", type(exc).__name__)
        return None


def _resolve_active_session(raw_session_id: Optional[str]) -> Optional[SessionRecord]:
    _maybe_cleanup_expired_sessions()
    if not raw_session_id:
        return None

    return session_store.refresh_session_locked(
        raw_session_id=raw_session_id,
        refresh_window_seconds=settings.token_refresh_window_seconds,
        session_ttl_seconds=settings.session_ttl_seconds,
        refresh_callback=_refresh_supabase_tokens,
    )


def _revoke_session(raw_session_id: Optional[str]) -> None:
    if not raw_session_id:
        return
    record = session_store.get_by_raw_id(raw_session_id)
    if record is not None:
        try:
            sb = create_supabase_client()
            sb.auth.set_session(record.access_token, record.refresh_token)
            sb.auth.sign_out()
        except Exception as exc:
            logger.warning("Supabase sign_out failed (%s)", type(exc).__name__)
    session_store.delete_by_raw_id(raw_session_id)


# ---------------------------------------------------------------------------
# HTML Rendering Helpers (Login & Signup Pages)
# ---------------------------------------------------------------------------


def _render_auth_page(
    *,
    mode: str,
    csrf_token: str,
    error_message: Optional[str] = None,
    info_message: Optional[str] = None,
    email_value: str = "",
) -> str:
    is_login = mode == "login"
    title = "Sign In" if is_login else "Create Account"
    action = "/auth/login" if is_login else "/auth/signup"
    alt_href = "/auth/signup" if is_login else "/auth/login"
    alt_label = "Create an account" if is_login else "Already have an account? Sign in"

    error_html = (
        f'<div class="alert error">{html.escape(error_message)}</div>'
        if error_message
        else ""
    )
    info_html = (
        f'<div class="alert info">{html.escape(info_message)}</div>'
        if info_message
        else ""
    )
    confirm_field = (
        ""
        if is_login
        else """
        <label for="confirm_password">Confirm password</label>
        <input id="confirm_password" name="confirm_password" type="password" required minlength="8" autocomplete="new-password" />
        """
    )
    pw_autocomplete = "current-password" if is_login else "new-password"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title} - AI Customer Support</title>
  <style>
    :root {{ color-scheme: light dark; }}
    body {{
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: #0f172a;
      color: #e2e8f0;
      display: flex;
      align-items: center;
      justify-content: center;
      min-height: 100vh;
      margin: 0;
      padding: 1rem;
    }}
    .card {{
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 12px;
      padding: 2rem;
      width: 100%;
      max-width: 400px;
      box-shadow: 0 20px 40px rgba(0, 0, 0, 0.35);
    }}
    h1 {{ margin: 0 0 0.25rem; font-size: 1.5rem; }}
    p.subtitle {{ margin: 0 0 1.5rem; color: #94a3b8; font-size: 0.92rem; }}
    label {{ display: block; margin-bottom: 0.35rem; font-size: 0.9rem; font-weight: 500; }}
    input[type="email"], input[type="password"] {{
      width: 100%;
      box-sizing: border-box;
      padding: 0.65rem 0.75rem;
      margin-bottom: 1rem;
      border-radius: 8px;
      border: 1px solid #475569;
      background: #0f172a;
      color: #f8fafc;
      font-size: 0.95rem;
    }}
    button {{
      width: 100%;
      padding: 0.75rem;
      border: none;
      border-radius: 8px;
      background: #3b82f6;
      color: #ffffff;
      font-size: 1rem;
      font-weight: 600;
      cursor: pointer;
    }}
    button:hover {{ background: #2563eb; }}
    .alert {{
      padding: 0.75rem;
      border-radius: 8px;
      margin-bottom: 1rem;
      font-size: 0.9rem;
    }}
    .alert.error {{ background: rgba(239, 68, 68, 0.15); border: 1px solid #ef4444; color: #fecaca; }}
    .alert.info {{ background: rgba(34, 197, 94, 0.15); border: 1px solid #22c55e; color: #bbf7d0; }}
    .footer {{ margin-top: 1.25rem; text-align: center; font-size: 0.9rem; }}
    .footer a {{ color: #60a5fa; text-decoration: none; }}
    .footer a:hover {{ text-decoration: underline; }}
  </style>
</head>
<body>
  <main class="card">
    <h1>{title}</h1>
    <p class="subtitle">AI Customer Support Chatbot</p>
    {error_html}
    {info_html}
    <form method="post" action="{action}">
      <input type="hidden" name="csrf_token" value="{html.escape(csrf_token)}" />
      <label for="email">Email address</label>
      <input id="email" name="email" type="email" required value="{html.escape(email_value)}" autocomplete="email" />
      <label for="password">Password</label>
      <input id="password" name="password" type="password" required minlength="8" autocomplete="{pw_autocomplete}" />
      {confirm_field}
      <button type="submit">{title}</button>
    </form>
    <div class="footer">
      <a href="{alt_href}">{alt_label}</a>
    </div>
  </main>
</body>
</html>"""


async def _parse_submission(request: Request) -> tuple[dict[str, Any], bool]:
    content_type = request.headers.get("content-type", "").lower()
    if "application/json" in content_type:
        data = await request.json()
        return (data if isinstance(data, dict) else {}), True
    form = await request.form()
    return dict(form), False


# ---------------------------------------------------------------------------
# Health & Utility Endpoints
# ---------------------------------------------------------------------------


def _check_session_store_ready() -> bool:
    try:
        return bool(session_store.ping())
    except Exception as exc:
        logger.warning("Session store readiness check failed (%s)", type(exc).__name__)
        return False


def _check_supabase_reachable() -> bool:
    try:
        with httpx.Client(timeout=3.0) as client:
            res = client.get(
                f"{settings.supabase_url}/auth/v1/health",
                headers={"apikey": settings.supabase_key},
            )
            return res.status_code < 500
    except Exception as exc:
        logger.warning("Supabase readiness check failed (%s)", type(exc).__name__)
        return False


@app.get("/")
def home():
    return {"message": "Authentication API is running"}


@app.get("/health")
def health_check():
    """Liveness endpoint for process health."""
    return {"status": "healthy"}


@app.get("/ready")
def readiness_check(response: Response):
    """Readiness endpoint verifying session store and Supabase Auth connectivity."""
    store_ok = _check_session_store_ready()
    supabase_ok = _check_supabase_reachable()
    checks = {
        "session_store": "ok" if store_ok else "unavailable",
        "supabase": "ok" if supabase_ok else "unavailable",
    }
    if store_ok and supabase_ok:
        return {"status": "ready", "checks": checks}
    response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "not_ready", "checks": checks}


@app.get("/supabase-status")
def supabase_status(response: Response):
    configured = bool(settings.supabase_url and settings.supabase_key)
    reachable = _check_supabase_reachable() if configured else False
    if not (configured and reachable):
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"configured": configured, "reachable": reachable}


@app.get("/auth/csrf")
def get_csrf_token(response: Response):
    token = _issue_csrf_token(response)
    return {"csrf_token": token}


# ---------------------------------------------------------------------------
# Browser Auth Pages
# ---------------------------------------------------------------------------


@app.get("/auth/login", response_class=HTMLResponse)
def login_page(request: Request):
    raw_cookie = request.cookies.get(settings.session_cookie_name)
    raw_session_id = _unsign_session_cookie(raw_cookie)
    if _resolve_active_session(raw_session_id) is not None:
        return _streamlit_handoff_redirect(raw_session_id)

    info_message = (
        "You have been logged out."
        if request.query_params.get("logged_out") == "1"
        else None
    )
    response = HTMLResponse(content="")
    if raw_cookie:
        _clear_session_cookie(response)
    csrf_token = _issue_csrf_token(response)
    response.body = _render_auth_page(
        mode="login", csrf_token=csrf_token, info_message=info_message
    ).encode("utf-8")
    response.headers["content-length"] = str(len(response.body))
    return response


# ---------------------------------------------------------------------------
# Signup Page and Action
# ---------------------------------------------------------------------------


def _render_message_page(title: str, message: str, button_label: str, button_href: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(title)} - AI Customer Support</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0;
      display: flex; align-items: center; justify-content: center; min-height: 100vh; margin: 0; padding: 1rem; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 2rem;
      width: 100%; max-width: 400px; text-align: center; }}
    a.button {{ display: inline-block; margin-top: 1rem; padding: 0.75rem 1.5rem; border-radius: 8px;
      background: #3b82f6; color: #ffffff; text-decoration: none; font-weight: 600; }}
  </style>
</head>
<body>
  <main class="card">
    <h1>{html.escape(title)}</h1>
    <p>{html.escape(message)}</p>
    <a class="button" href="{html.escape(button_href)}">{html.escape(button_label)}</a>
  </main>
</body>
</html>"""


def _streamlit_handoff_redirect(raw_session_id: Optional[str]) -> RedirectResponse:
    if not raw_session_id:
        raise ValueError("A session ID is required for the handoff.")
    return RedirectResponse(
        url=f"{settings.streamlit_app_url}/?handoff={_create_handoff(raw_session_id)}",
        status_code=status.HTTP_303_SEE_OTHER,
    )


@app.get("/auth/signup", response_class=HTMLResponse)
def signup_page(request: Request):
    raw_cookie = request.cookies.get(settings.session_cookie_name)
    raw_session_id = _unsign_session_cookie(raw_cookie)
    if _resolve_active_session(raw_session_id) is not None:
        return _streamlit_handoff_redirect(raw_session_id)

    response = HTMLResponse(content="")
    if raw_cookie:
        _clear_session_cookie(response)
    csrf_token = _issue_csrf_token(response)
    response.body = _render_auth_page(mode="signup", csrf_token=csrf_token).encode("utf-8")
    response.headers["content-length"] = str(len(response.body))
    return response


# ---------------------------------------------------------------------------
# Auth Action Endpoints
# ---------------------------------------------------------------------------


@app.post("/auth/signup")
async def signup(request: Request):
    _validate_origin(request)
    payload, is_json = await _parse_submission(request)
    _validate_csrf(request, str(payload.get("csrf_token") or ""))

    client_ip = _get_client_ip(request)
    allowed, retry_after = rate_limiter.check_and_record("signup", client_ip)
    if not allowed:
        msg = "Too many signup attempts. Please try again later."
        if is_json:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=msg,
                headers={"Retry-After": str(retry_after)},
            )
        resp = HTMLResponse(
            content="",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(retry_after)},
        )
        csrf_token = _issue_csrf_token(resp)
        resp.body = _render_auth_page(
            mode="signup", csrf_token=csrf_token, error_message=msg
        ).encode("utf-8")
        resp.headers["content-length"] = str(len(resp.body))
        return resp

    raw_email = str(payload.get("email") or "").strip()
    password = str(payload.get("password") or "")
    confirm_password = payload.get("confirm_password")

    def _error_reply(msg: str, code: int = status.HTTP_400_BAD_REQUEST):
        if is_json:
            raise HTTPException(status_code=code, detail=msg)
        resp = HTMLResponse(content="", status_code=code)
        csrf_token = _issue_csrf_token(resp)
        resp.body = _render_auth_page(
            mode="signup",
            csrf_token=csrf_token,
            error_message=msg,
            email_value=raw_email,
        ).encode("utf-8")
        resp.headers["content-length"] = str(len(resp.body))
        return resp

    if not EMAIL_PATTERN.fullmatch(raw_email):
        return _error_reply("Enter a valid email address.")

    if not PASSWORD_PATTERN.fullmatch(password):
        return _error_reply(
            "Password must be 8-72 characters and include an uppercase letter, "
            "a lowercase letter, a number, and a symbol."
        )

    try:
        creds = SignupCredentials(
            email=raw_email,
            password=password,
            confirm_password=str(confirm_password) if confirm_password is not None else None,
        )
    except ValidationError:
        return _error_reply("Please enter a valid email address and password.")

    if creds.confirm_password is not None and creds.password != creds.confirm_password:
        return _error_reply("Passwords do not match.")

    try:
        sb = create_supabase_client()
        auth_res = sb.auth.sign_up(
            {"email": str(creds.email), "password": creds.password}
        )
    except Exception as exc:
        logger.warning("Supabase sign-up failed (%s)", type(exc).__name__)
        return _error_reply(
            "Registration failed. This email may already be registered or invalid."
        )

    if getattr(auth_res, "user", None) is None:
        return _error_reply("Registration could not be completed. Please try again.")

    if getattr(auth_res, "session", None) is None:
        msg = "Account created! Please verify your email using the confirmation link sent to you."
        if is_json:
            return JSONResponse(
                status_code=status.HTTP_201_CREATED,
                content={
                    "authenticated": False,
                    "email_confirmation_required": True,
                    "message": msg,
                },
            )
        return HTMLResponse(
            content=_render_message_page(
                title="Account created successfully",
                message="Your account has been created. Sign in to continue.",
                button_label="Go to Sign In",
                button_href="/auth/login",
            ),
            status_code=status.HTTP_201_CREATED,
        )

    user = auth_res.user
    raw_session_id = _create_server_session(auth_res)
    if is_json:
        resp = JSONResponse(
            status_code=status.HTTP_201_CREATED,
            content={
                "authenticated": True,
                "user": {"id": str(user.id), "email": str(user.email)},
            },
        )
        _set_session_cookie(resp, raw_session_id)
        return resp

    resp = _streamlit_handoff_redirect(raw_session_id)
    _set_session_cookie(resp, raw_session_id)
    return resp

@app.post("/auth/login")
async def login(request: Request):
    _validate_origin(request)
    payload, is_json = await _parse_submission(request)
    _validate_csrf(request, str(payload.get("csrf_token") or ""))

    client_ip = _get_client_ip(request)
    allowed, retry_after = rate_limiter.check_and_record("login", client_ip)
    if not allowed:
        msg = "Too many login attempts. Please try again later."
        if is_json:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=msg,
                headers={"Retry-After": str(retry_after)},
            )
        resp = HTMLResponse(
            content="",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(retry_after)},
        )
        csrf_token = _issue_csrf_token(resp)
        resp.body = _render_auth_page(
            mode="login", csrf_token=csrf_token, error_message=msg
        ).encode("utf-8")
        resp.headers["content-length"] = str(len(resp.body))
        return resp

    raw_email = str(payload.get("email") or "").strip()
    password = str(payload.get("password") or "")

    def _error_reply(msg: str, code: int = status.HTTP_401_UNAUTHORIZED):
        if is_json:
            raise HTTPException(status_code=code, detail=msg)
        resp = HTMLResponse(content="", status_code=code)
        csrf_token = _issue_csrf_token(resp)
        resp.body = _render_auth_page(
            mode="login",
            csrf_token=csrf_token,
            error_message=msg,
            email_value=raw_email,
        ).encode("utf-8")
        resp.headers["content-length"] = str(len(resp.body))
        return resp

    try:
        creds = AuthCredentials(email=raw_email, password=password)
    except ValidationError:
        return _error_reply(
            "Enter a valid email address and password.",
            code=status.HTTP_400_BAD_REQUEST,
        )

    if not creds.password:
        return _error_reply(
            "Enter your email address and password.",
            code=status.HTTP_400_BAD_REQUEST,
        )

    try:
        sb = create_supabase_client()
        auth_res = sb.auth.sign_in_with_password(
            {"email": str(creds.email), "password": creds.password}
        )
    except Exception as exc:
        logger.warning("Supabase sign-in rejected (%s)", type(exc).__name__)
        return _error_reply(
            "Login failed. Check your email, password, and email confirmation."
        )

    user = getattr(auth_res, "user", None)
    session = getattr(auth_res, "session", None)

    if user is None or session is None:
        return _error_reply(
            "Login could not be completed. Check your credentials and email confirmation."
        )

    raw_session_id = _create_server_session(auth_res)
    if is_json:
        resp = JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "authenticated": True,
                "user": {"id": str(user.id), "email": str(user.email)},            },
        )
        _set_session_cookie(resp, raw_session_id)
        return resp
    
    resp = RedirectResponse(
        url=f"{settings.streamlit_app_url}/?handoff={_create_handoff(raw_session_id)}",
        status_code=status.HTTP_303_SEE_OTHER,
    )
    _set_session_cookie(resp, raw_session_id)
    return resp


@app.post("/auth/logout")
async def logout(request: Request):
    _validate_origin(request)
    payload, is_json = await _parse_submission(request)
    _validate_csrf(request, str(payload.get("csrf_token") or ""))

    raw_session_id = _unsign_session_cookie(
        request.cookies.get(settings.session_cookie_name)
    )
    _revoke_session(raw_session_id)

    if is_json:
        resp = JSONResponse(status_code=status.HTTP_200_OK, content={"logged_out": True})
        _clear_session_cookie(resp)
        return resp

    resp = RedirectResponse(
        url="/auth/login?logged_out=1", status_code=status.HTTP_303_SEE_OTHER
    )
    _clear_session_cookie(resp)
    return resp


@app.get("/auth/me")
def get_current_user(request: Request, response: Response):
    """Public browser endpoint returning only user identity (never tokens)."""
    raw_session_id = _unsign_session_cookie(
        request.cookies.get(settings.session_cookie_name)
    )
    record = _resolve_active_session(raw_session_id)
    if record is None:
        _clear_session_cookie(response)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )

    return {
        "authenticated": True,
        "user": {"id": record.user_id, "email": record.email},
    }


# ---------------------------------------------------------------------------
# Internal Backend-to-Backend Endpoints (Streamlit Server <-> FastAPI)
# ---------------------------------------------------------------------------


@app.get("/auth/internal/session")
def get_internal_session(
    request: Request,
    response: Response,
    x_internal_secret: Optional[str] = Header(default=None),
    x_session_cookie: Optional[str] = Header(default=None),
):
    """Return user identity and access token strictly to the Streamlit Python server."""
    _require_internal_secret(x_internal_secret)

    cookie_val = x_session_cookie or request.cookies.get(settings.session_cookie_name)
    raw_session_id = _unsign_session_cookie(cookie_val)
    record = _resolve_active_session(raw_session_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired session.",
        )

    return {
        "authenticated": True,
        "user": {"id": record.user_id, "email": record.email},
        "access_token": record.access_token,
    }

@app.get("/auth/internal/handoff")
def exchange_handoff(
    code: str,
    x_internal_secret: Optional[str] = Header(default=None),
):
    """Exchange a one-time handoff code for the signed session cookie value."""
    _require_internal_secret(x_internal_secret)
    signed_cookie = _consume_handoff(code)
    if signed_cookie is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired handoff code.",
        )
    return {"session_cookie": signed_cookie}

@app.post("/auth/internal/logout")
def internal_logout(
    request: Request,
    x_internal_secret: Optional[str] = Header(default=None),
    x_session_cookie: Optional[str] = Header(default=None),
):
    """Revoke a session on behalf of the Streamlit Python server."""
    _require_internal_secret(x_internal_secret)

    cookie_val = x_session_cookie or request.cookies.get(settings.session_cookie_name)
    raw_session_id = _unsign_session_cookie(cookie_val)
    _revoke_session(raw_session_id)
    return {"logged_out": True}
