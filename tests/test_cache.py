
from cache_manager import (
    get_cached_response,
    save_cached_response
)

model = "openai/gpt-4.1"

messages = [
    {"role": "user", "content": "Where is my order?"}
]

# First request: cache is empty
response = get_cached_response(model, messages)
print("First lookup:", response)

# Store a response
save_cached_response(
    model,
    messages,
    "Your order is currently being processed."
)

# Second request: retrieve cached response
response = get_cached_response(model, messages)
print("Second lookup:", response)
