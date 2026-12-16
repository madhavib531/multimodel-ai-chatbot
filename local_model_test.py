import time
import requests
import psutil
import csv
import json
from datetime import datetime
from pathlib import Path

from chat_compare import PROMPT_STRATEGIES, TEST_SCENARIOS

# Configuration
MODEL = "qwen2.5:3b"
MODEL_LABEL = "qwen2.5_3b_local"
API_URL = "http://localhost:11434/api/chat"

# Project folders
BASE_DIR = Path(__file__).parent
RESPONSES_DIR = BASE_DIR / "responses"
RESULTS_DIR = BASE_DIR / "results"

RESPONSES_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


def test_local_model(strategy_name, system_prompt, scenario_name, user_prompt):

    process = psutil.Process()

    # Measure initial system memory
    ram_before = psutil.virtual_memory().used / (1024 ** 3)

    start_time = time.perf_counter()
    first_token_time = None

    full_response = ""
    final_data = {}

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "stream": True
    }

    with requests.post(
        API_URL,
        json=payload,
        stream=True,
        timeout=600
    ) as response:

        response.raise_for_status()

        for line in response.iter_lines():

            if not line:
                continue

            chunk = json.loads(line)

            content = chunk.get("message", {}).get("content", "")

            if content:
                if first_token_time is None:
                    first_token_time = time.perf_counter()

                full_response += content
                print(content, end="", flush=True)

            if chunk.get("done"):
                final_data = chunk

    end_time = time.perf_counter()

    # Calculate latency
    ttfb = (
        first_token_time - start_time
        if first_token_time else None
    )

    full_latency = end_time - start_time

    # Measure RAM after model execution
    ram_after = psutil.virtual_memory().used / (1024 ** 3)

    # Process memory (Python process only)
    process_ram = process.memory_info().rss / (1024 ** 2)

    # Ollama performance statistics
    input_tokens = final_data.get("prompt_eval_count")
    output_tokens = final_data.get("eval_count")

    total_duration = final_data.get("total_duration", 0)
    eval_duration = final_data.get("eval_duration", 0)

    tokens_per_second = (
        output_tokens / (eval_duration / 1e9)
        if output_tokens is not None and eval_duration else 0
    )

    result = {
        "model": MODEL_LABEL,
        "strategy": strategy_name,
        "scenario": scenario_name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "latency_ttfb": ttfb,
        "latency_full": full_latency,
        "tokens_in": input_tokens,
        "tokens_out": output_tokens,
        "tokens_per_second": tokens_per_second,
        "ram_before_gb": ram_before,
        "ram_after_gb": ram_after,
        "process_ram_mb": process_ram,
        "ollama_total_duration_seconds": total_duration / 1e9,
        "response": full_response
    }

    return result


def save_results(result):

    # One response file per model, strategy, and scenario
    response_file = (
        RESPONSES_DIR /
        f"{result['model']}-{result['strategy']}_{result['scenario']}.txt"
    )

    response_file.write_text(
        result["response"],
        encoding="utf-8"
    )

    # Separate CSV for the local benchmark
    csv_file = RESULTS_DIR / "local_model_metrics_scenarios.csv"

    columns = [
        "model",
        "strategy",
        "scenario",
        "timestamp",
        "latency_ttfb",
        "latency_full",
        "tokens_in",
        "tokens_out",
        "tokens_per_second",
        "ram_before_gb",
        "ram_after_gb",
        "process_ram_mb",
        "ollama_total_duration_seconds"
    ]

    file_exists = csv_file.exists()

    with csv_file.open("a", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=columns)

        if not file_exists:
            writer.writeheader()

        writer.writerow({
            key: result[key]
            for key in columns
        })

    print(f"\nResponse saved: {response_file.name}")


if __name__ == "__main__":

    print("\nTesting local model:", MODEL)

    total_runs = len(PROMPT_STRATEGIES) * len(TEST_SCENARIOS)
    successful_runs = 0

    for strategy_name, system_prompt in PROMPT_STRATEGIES.items():

        for scenario_name, user_prompt in TEST_SCENARIOS.items():

            print("\n" + "=" * 55)
            print("Strategy:", strategy_name)
            print("Scenario:", scenario_name)
            print("=" * 55)

            try:
                print("\nGenerating response...\n")

                result = test_local_model(
                    strategy_name,
                    system_prompt,
                    scenario_name,
                    user_prompt
                )

                print("\n\n--- LOCAL MODEL BENCHMARK ---")

                for key, value in result.items():
                    if key != "response":
                        print(f"{key}: {value}")

                save_results(result)

                successful_runs += 1

            except Exception as error:
                print(
                    f"\nFailed {strategy_name} | {scenario_name}: {error}"
                )
                continue

    print("\n" + "=" * 55)
    print("LOCAL MODEL BENCHMARK COMPLETED")
    print("=" * 55)

    print(f"Successful runs: {successful_runs}/{total_runs}")
    print(
        "Metrics saved to:",
        RESULTS_DIR / "local_model_metrics_scenarios.csv"
    )