from types import SimpleNamespace

from chat_history import delete_conversation, get_messages


class FakeQuery:
    def __init__(self):
        self.filters = []

    def select(self, fields):
        self.fields = fields
        return self

    def eq(self, column, value):
        self.filters.append((column, value))
        return self

    def order(self, column, desc=False):
        self.ordering = (column, desc)
        return self

    def delete(self):
        self.operation = "delete"
        return self

    def execute(self):
        return SimpleNamespace(data=[])


class FakeSupabase:
    def __init__(self):
        self.query = FakeQuery()

    def table(self, name):
        self.table_name = name
        return self.query


def test_message_history_is_filtered_by_user_and_conversation():
    supabase = FakeSupabase()
    get_messages(supabase, "user-1", "conversation-1")

    assert supabase.table_name == "messages"
    assert ("user_id", "user-1") in supabase.query.filters
    assert ("conversation_id", "conversation-1") in supabase.query.filters
    assert supabase.query.fields == "role,content"


def test_conversation_delete_is_filtered_by_owner():
    supabase = FakeSupabase()
    delete_conversation(supabase, "user-1", "conversation-1")

    assert supabase.table_name == "conversations"
    assert ("id", "conversation-1") in supabase.query.filters
    assert ("user_id", "user-1") in supabase.query.filters
