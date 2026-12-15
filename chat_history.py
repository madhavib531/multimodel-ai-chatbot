
from datetime import datetime, timezone
from typing import Any


def create_conversation(supabase: Any, user_id: str, title: str = "New Chat") -> dict:
    if not title.strip():
        raise ValueError("Conversation title cannot be empty.")

    response = supabase.table("conversations").insert({
        "user_id": user_id,
        "title": title.strip()
    }).execute()

    if not response.data:
        raise RuntimeError("Conversation was not created.")
    return response.data[0]


def save_message(
    supabase: Any,
    user_id: str,
    conversation_id: str,
    role: str,
    content: str
) -> dict:
    if role not in {"user", "assistant"}:
        raise ValueError("Only user and assistant messages can be saved.")
    if not content.strip():
        raise ValueError("Message content cannot be empty.")

    response = supabase.table("messages").insert({
        "user_id": user_id,
        "conversation_id": conversation_id,
        "role": role,
        "content": content
    }).execute()

    if not response.data:
        raise RuntimeError("Message was not saved.")

    # Update conversation activity time
    supabase.table("conversations").update({
        "updated_at": datetime.now(timezone.utc).isoformat()
    }).eq("id", conversation_id).eq(
        "user_id", user_id
    ).execute()

    return response.data[0]


def get_conversations(supabase: Any, user_id: str) -> list[dict]:
    response = supabase.table("conversations") \
        .select("*") \
        .eq("user_id", user_id) \
        .order("updated_at", desc=True) \
        .execute()

    return response.data or []


def get_messages(supabase: Any, user_id: str, conversation_id: str) -> list[dict]:
    response = supabase.table("messages") \
        .select("role,content") \
        .eq("user_id", user_id) \
        .eq("conversation_id", conversation_id) \
        .order("created_at") \
        .execute()

    return response.data or []


def rename_conversation(
    supabase: Any,
    user_id: str,
    conversation_id: str,
    new_title: str
):
    if not new_title.strip():
        raise ValueError("Conversation title cannot be empty.")

    return supabase.table("conversations").update({
        "title": new_title.strip()
    }).eq("id", conversation_id).eq(
        "user_id", user_id
    ).execute()


def delete_conversation(supabase: Any, user_id: str, conversation_id: str):
    return supabase.table("conversations").delete().eq(
        "id", conversation_id
    ).eq("user_id", user_id).execute()
