from types import SimpleNamespace

import chat_compare
from cache_manager import response_cache


class FakeClient:
    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls += 1
        assert kwargs["stream"] is True
        return iter([
            SimpleNamespace(
                choices=[SimpleNamespace(
                    delta=SimpleNamespace(content="Check your ")
                )],
                usage=None
            ),
            SimpleNamespace(
                choices=[SimpleNamespace(
                    delta=SimpleNamespace(content="order history.")
                )],
                usage=None
            )
        ])


def test_call_model_uses_cache_without_second_api_call(monkeypatch):
    response_cache.clear()
    fake_client = FakeClient()
    monkeypatch.setattr(chat_compare, "get_client", lambda: fake_client)
    args = (
        "openai/gpt-4.1",
        "You are a support agent.",
        "Where is my order?",
        "order_tracking"
    )

    first = chat_compare.call_model(*args, use_cache=True)
    second = chat_compare.call_model(*args, use_cache=True)

    assert first["response"] == "Check your order history."
    assert first["cache_hit"] is False
    assert second["response"] == first["response"]
    assert second["cache_hit"] is True
    assert fake_client.calls == 1
    response_cache.clear()
