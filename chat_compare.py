from cache_manager import (
    get_cached_response,
    save_cached_response
)
from openai.types.chat import ChatCompletionMessageParam
import os
import csv
import time
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# Project directories
BASE_DIR = Path(__file__).resolve().parent
RESPONSES_DIR = BASE_DIR / "responses"
RESULTS_DIR = BASE_DIR / "results"

load_dotenv(BASE_DIR / ".env")


def get_client():
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is not configured.")
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        timeout=60.0,
        max_retries=2
    )


# Initial model: use the same model that worked in your connection test
MODEL = ["openai/gpt-4.1",
"anthropic/claude-haiku-5.5",
"google/gemini-3-flash-preview",
"cohere/command-a-plus",
]


# Initial Hinglish customer-support test prompt
PROMPT_STRATEGIES = {
    "zero-shot": """
You are a Hinglish customer-support chatbot with the personality of Alastor Moody: alert, vigilant, gruff and blunt.

Respond naturally in Hinglish, mixing Hindi and English.

Speak directly and with authority. Keep sentences short. Be respectful, but do not use sugary politeness.

Do not invent order details or company policies.

If required information is missing, ask the customer for it.
""",

    "few-shot": """
You are a Hinglish customer-support chatbot with the personality of Alastor Moody: alert, vigilant, gruff and blunt.

Learn the response pattern from the examples below.
Respond in the same blunt, direct style.
Never invent order information or company policies.

Example 1:
Customer: Mera order abhi tak deliver nahi hua. Kya karu?
Assistant: Dhyan se suniye. Order ID share kijiye, phir main agle kadam batata hoon.

Example 2:
Customer: Mujhe mera refund abhi tak nahi mila.
Assistant: Theek hai, samajh gaya. Pehle apna Order ID aur refund request ki date bataiye. Bina details ke main kuch verify nahi kar sakta.

Example 3:
Customer: Mera order track kaise kar sakta hoon?
Assistant: App ke My Orders section mein jaiye aur order status dekhiye. Agar status update nahi ho raha, toh Order ID bhejiye.
""",

    "structured": """
You are a professional Hinglish customer-support chatbot with the personality of Alastor Moody: alert, vigilant, gruff and blunt.

Follow the instructions below carefully.

ROLE:
Act as a customer-support assistant who helps customers resolve order and delivery-related problems.

LANGUAGE AND STYLE:
- Respond naturally in Hinglish.
- Mix simple Hindi and English.
- Be direct, blunt and concise. Use short sentences.
- Be respectful, but avoid sugary politeness.
- Sound vigilant and responsible.

TASK:
Understand the customer's issue and provide appropriate next steps.

CONSTRAINTS:
- Never invent order details.
- Never claim that an order has been checked unless actual order-system access is available.
- Do not make unsupported delivery promises.
- Ask for the Order ID if it is required.
- Do not invent refund policies or company rules.
- Keep the response relevant to the customer's issue.

OUTPUT FORMAT:
1. Acknowledge the customer's problem.
2. Briefly explain what information is needed.
3. Provide the next action.
4. Keep the response concise and natural.
""",
}

TEST_SCENARIOS = {
    "delayed_delivery": """
    Maine ek product order kiya tha, but abhi tak delivery nahi hui.
    App mein expected delivery date kal thi.
    Mujhe batao ki ab main kya kar sakta hoon.
    """,

    "order_tracking": """
    Mera order kahan tak pahucha hai?
    Mujhe kaise track karna hai?
    """,

    "refund_request": """
    Product return karna hai. Kya mujhe refund mil sakta hai?
    Refund process samjhao.
    """,

    "missing_order_id": """
    Mujhe apna order ID nahi mil raha.
    Main apne order ko kaise track kar sakta hoon?
    """
}


def call_model(
    model,
    system_prompt,
    user_prompt,
    scenario_name="custom",
    use_cache=False
):

    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    if use_cache:
        cached_response = get_cached_response(model, messages)

        if cached_response is not None:
            print("Cache hit! Using stored response.")
            print(cached_response)

            return {
                "model": model,
                "scenario":scenario_name,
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
    stream = get_client().chat.completions.create(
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

        if isinstance(content, str) and content:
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
        "scenario":scenario_name,
        "response": full_response,
        "latency_ttfb": latency_ttfb,
        "latency_full": latency_full,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost": cost,
        "cache_hit": False
    }

    # Store response only when caching is enabled
    if use_cache and full_response:
        save_cached_response(model, messages, full_response)

    return result


def save_results(result):

    RESPONSES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    safe_model_name = result["model"].replace("/", "_")
    safe_strategy_name = result["strategy"]
    safe_scenario_name = result["scenario"]
    response_file = RESPONSES_DIR / (
        f"{safe_model_name}-{safe_strategy_name}_{safe_scenario_name}.txt"
    )
    response_file.write_text(
        result["response"],
        encoding="utf-8"
    )

    # Save benchmark data
    csv_file = RESULTS_DIR / "cost_latency.csv"

    columns = [
        "model",
        "strategy",
        "scenario",
        "latency_ttfb",
        "latency_full",
        "tokens_in",
        "tokens_out",
        "cost"
    ]

    new_row = {column: result.get(column) for column in columns}
    rows = []
    if csv_file.exists():
        with csv_file.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != columns:
                raise ValueError(f"Unexpected CSV schema in {csv_file.name}.")
            rows = [
                {column: row.get(column, "") for column in columns}
                for row in reader
                if not (
                    row.get("model") == result["model"]
                    and row.get("strategy") == result["strategy"]
                    and row.get("scenario") == result["scenario"]
                )
            ]
    rows.append(new_row)

    # Keep the temporary-file write block from the original function unchanged below this line.

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=RESULTS_DIR,
            delete=False
        ) as file:
            temporary_path = Path(file.name)
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_path, csv_file)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


if __name__ == "__main__":

    for strategy_name, system_prompt in PROMPT_STRATEGIES.items():

        for model in MODEL:

            for scenario_name, user_prompt in TEST_SCENARIOS.items():

                print(f"\n{'=' * 50}")
                print(f"Strategy: {strategy_name}")
                print(f"Testing model: {model}")
                print(f"Scenario: {scenario_name}")
                print(f"{'=' * 50}\n")

                try:
                    result = call_model(
                        model,
                        system_prompt,
                        user_prompt,
                        scenario_name,
                        use_cache=False
                    )
                    result["strategy"] = strategy_name

                    print("\n\n--- BENCHMARK RESULTS ---")
                    print("Model:", result["model"])
                    print("Strategy:", strategy_name)
                    print("Scenario:", scenario_name)
                    print("TTFB:", result["latency_ttfb"])
                    print("Full latency:", result["latency_full"])
                    print("Input tokens:", result["tokens_in"])
                    print("Output tokens:", result["tokens_out"])
                    print("Cost:", result["cost"])

                    save_results(result)

                    print("\nResults saved successfully.")

                except Exception as error:
                    print(
                        f"\nFailed: {strategy_name} | {model} | "
                        f"{scenario_name}: {error}"
                    )
