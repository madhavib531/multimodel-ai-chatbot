
from chat_compare import call_model, MODEL, SYSTEM_PROMPT, USER_PROMPT

model = MODEL[0]

print("First call:")
first_result = call_model(
    model,
    SYSTEM_PROMPT,
    USER_PROMPT,
    use_cache=True
)

print("\nFirst response received.")

print("\nSecond call:")
second_result = call_model(
    model,
    SYSTEM_PROMPT,
    USER_PROMPT,
    use_cache=True
)

print("\nSecond response received.")

print("\n--- CACHE TEST ---")
print("Responses match:", first_result["response"] == second_result["response"])
print("Second call TTFB:", second_result["latency_ttfb"])
print("Second call cost:", second_result["cost"])
