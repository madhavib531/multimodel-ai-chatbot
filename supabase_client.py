import os
from pathlib import Path

from dotenv import load_dotenv
from supabase import Client, create_client

load_dotenv(Path(__file__).resolve().parent / ".env")


def get_setting(name: str):
    """Read a setting from Streamlit secrets (if running under Streamlit) or env."""
    try:
        import streamlit as st
        from streamlit.errors import StreamlitSecretNotFoundError

        try:
            value = st.secrets.get(name)
        except StreamlitSecretNotFoundError:
            value = None
    except Exception:
        value = None

    return value or os.getenv(name)


SUPABASE_URL = get_setting("SUPABASE_URL")
SUPABASE_KEY = get_setting("SUPABASE_PUBLISHABLE_KEY")


def _require_supabase_config() -> tuple[str, str]:
    url = get_setting("SUPABASE_URL") or SUPABASE_URL
    key = get_setting("SUPABASE_PUBLISHABLE_KEY") or SUPABASE_KEY
    if not url or not key:
        raise ValueError(
            "Supabase URL or Publishable Key is missing. Configure "
            "SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY."
        )
    return url, key


def create_supabase_client() -> Client:
    """Create a fresh, framework-agnostic Supabase client using the publishable key."""
    url, key = _require_supabase_config()
    return create_client(url, key)


def get_authenticated_supabase_client(access_token: str) -> Client:
    """Create a Supabase client scoped to a specific user's JWT for RLS queries."""
    if not access_token:
        raise ValueError("An access token is required to create an authenticated client.")
    client = create_supabase_client()
    client.postgrest.auth(access_token)
    return client
