import pytest

from cache_manager import (
    get_cached_response,
    response_cache,
    save_cached_response
)


@pytest.fixture(autouse=True)
def clear_cache():
    response_cache.clear()
    yield
    response_cache.clear()


def test_cache_returns_response_for_exact_model_and_messages():
    messages = [{"role": "user", "content": "Where is my order?"}]

    assert get_cached_response("openai/gpt-4.1", messages) is None
    save_cached_response(
        "openai/gpt-4.1",
        messages,
        "Please check your order history."
    )

    assert get_cached_response("openai/gpt-4.1", messages) == (
        "Please check your order history."
    )
    assert get_cached_response("openai/gpt-4.1", [
        {"role": "user", "content": "Where is order 123?"}
    ]) is None
    assert get_cached_response("anthropic/claude-haiku-5.5", messages) is None
