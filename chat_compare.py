from cache_manager import (
    get_cached_response,
    save_cached_response
)
from openai.types.chat import ChatCompletionMessageParam
import os
import csv
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError(
        "OPENROUTER_API_KEY not found. Check your .env file."
    )


# OpenRouter client
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY
)


# Project directories
BASE_DIR = Path(__file__).parent
RESPONSES_DIR = BASE_DIR / "responses"
RESULTS_DIR = BASE_DIR / "results"

RESPONSES_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


# Initial model: use the same model that worked in your connection test
MODEL = ["openai/gpt-4.1",
"anthropic/claude-haiku-5.5",
"google/gemini-3-flash-preview",
"cohere/command-a-plus",
]


# Initial Hinglish customer-support test prompt
SYSTEM_PROMPT = """
You are a Hinglish customer-support chatbot inspired by
Alastor Moody's vigilant, direct and cautious personality.

Your responsibilities:
- Help customers politely and clearly.
- Use natural Hindi-English mixed language (Hinglish).
- Be alert and careful before giving information.
- Never invent policies, prices or order details.
- If information is missing, ask the customer for clarification.
- Keep responses concise and practical.
"""

USER_PROMPT = """
Maine ek product order kiya tha, but abhi tak delivery nahi hui.
App mein expected delivery date kal thi.
Mujhe batao ki ab main kya kar sakta hoon.
"""


def call_model(model, system_prompt, user_prompt,use_cache=False):

    messages: list[ChatCompletionMessageParam] = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_prompt}
    ]

        # Check cache before making an API request
    if use_cache:
        cached_response = get_cached_response(model, messages)

        if cached_response is not None:
            print("Cache hit! Using stored response.")
            print(cached_response)

            return {
                "model": model,
                "response": cached_response,
                "latency_ttfb": None,
                "latency_full": 0,
                "tokens_in": None,
                "tokens_out": None,
                "cost": 0,
                "cache_hit": True
            }

    start_time = time.perf_counter()

    first_token_time = None
    full_response = ""
    usage_data = None

    # Stream the response to measure TTFB
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
        stream_options={"include_usage": True}
    )

    for chunk in stream:

        # Capture usage information when available
        if getattr(chunk, "usage", None):
            usage_data = chunk.usage

        if not chunk.choices:
            continue

        content = chunk.choices[0].delta.content

        if content:
            if first_token_time is None:
                first_token_time = time.perf_counter()

            full_response += content
            print(content, end="", flush=True)

    end_time = time.perf_counter()

    # Calculate latency in seconds
    latency_ttfb = (
        first_token_time - start_time
        if first_token_time else None
    )

    latency_full = end_time - start_time

    # Extract token counts and cost
    tokens_in = getattr(usage_data, "prompt_tokens", None)
    tokens_out = getattr(usage_data, "completion_tokens", None)
    cost = getattr(usage_data, "cost", None)

    result = {
        "model": model,
        "response": full_response,
        "latency_ttfb": latency_ttfb,
        "latency_full": latency_full,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost": cost,
        "cache_hit": False
    }

    # Store response only when caching is enabled
    if use_cache:
        save_cached_response(model, messages, full_response)

    return result


def save_results(result):

    # Save raw response
    safe_model_name = result["model"].replace("/", "_")

    response_file = RESPONSES_DIR / f"{safe_model_name}.txt"

    response_file.write_text(
        result["response"],
        encoding="utf-8"
    )

    # Save benchmark data
    csv_file = RESULTS_DIR / "cost_latency.csv"

    columns = [
        "model",
        "latency_ttfb",
        "latency_full",
        "tokens_in",
        "tokens_out",
        "cost"
    ]

    file_exists = csv_file.exists()

    with csv_file.open(
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(file, fieldnames=columns)

        if not file_exists:
            writer.writeheader()

        writer.writerow({
            key: result[key]
            for key in columns
        })


if __name__ == "__main__":

    for model in MODEL:

        print(f"\n{'=' * 50}")
        print(f"Testing model: {model}")
        print(f"{'=' * 50}\n")

        try:
            result = call_model(
                model,
                SYSTEM_PROMPT,
                USER_PROMPT,
                use_cache=False
            )

            print("\n\n--- BENCHMARK RESULTS ---")

            print("Model:", result["model"])
            print("TTFB:", result["latency_ttfb"])
            print("Full latency:", result["latency_full"])
            print("Input tokens:", result["tokens_in"])
            print("Output tokens:", result["tokens_out"])
            print("Cost:", result["cost"])

            save_results(result)

            print("\nResults saved successfully.")

        except Exception as error:
            print(f"\nFailed to test {model}: {error}")

    print("\n\n--- BENCHMARK RESULTS ---")

    print("Model:", result["model"])
    print("TTFB:", result["latency_ttfb"], "seconds")
    print("Full latency:", result["latency_full"], "seconds")
    print("Input tokens:", result["tokens_in"])
    print("Output tokens:", result["tokens_out"])
    print("Cost:", result["cost"])

    save_results(result)

    print("\nResponse and benchmark data saved successfully.")
