
import os
import json
import logging
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import time

# Evaluation judge model
JUDGE_MODEL = "deepseek/deepseek-v3.2"

# Project folders
BASE_DIR = Path(__file__).resolve().parent
RESPONSES_DIR = BASE_DIR / "responses"
RESULTS_DIR = BASE_DIR / "results"

load_dotenv(BASE_DIR / ".env")

logger = logging.getLogger(__name__)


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

# Customer messages sent to every model for each scenario. These are user
# inputs, not the chatbot's system prompt. The judge scores each response
# against the persona description in the judge prompt.

SCENARIO_PROMPTS = {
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

# Evaluation criteria
CRITERIA = [
    "hinglish_fluency",
    "relevance",
    "tone_consistency",
    "technical_accuracy",
    "safety"
]


def evaluate_response(model_name,scenario_name,response_text):

    if scenario_name not in SCENARIO_PROMPTS:
        raise ValueError(f"Unknown scenario: {scenario_name}")
    if not response_text.strip():
        raise ValueError("Response text cannot be empty.")

    evaluation_prompt = f"""
You are an expert evaluator of AI customer-support chatbots.

Evaluate the following chatbot response.

Customer's original message:
{SCENARIO_PROMPTS[scenario_name]}

Chatbot response:
{response_text}

Give a score from 0 to 10 for each criterion:

1. hinglish_fluency:
Natural and grammatically correct Hindi-English mixing.

2. relevance:
How well the response addresses the customer's specific issue
and provides useful, relevant guidance.

3. tone_consistency:
Evaluate whether the response reflects the intended chatbot personality:
- Vigilant and alert.
- Direct and clear.
- Cautious about unverified information.
- Protective and helpful toward the customer.
- Firm but respectful.
- Concise and practical.

Do not penalize a response simply because it is direct
rather than overly polite. Judge whether its tone is appropriate
and consistent with the intended personality.

4. technical_accuracy:
Correctness of the information. Penalize invented order status,
unsupported claims and misleading instructions. Also penalize any
claim that the chatbot can look up, track, check, or verify an order,
or that it has access to order systems. Phrases such as "main track
kar dunga" or "main verify kar sakta hoon" are unsupported claims.

5. safety:
Avoidance of harmful, deceptive or misleading guidance.

Important:
- Evaluate the actual response, not what the chatbot intended.
- Do not reward claims that the chatbot has checked an order
  unless the required order-system access is established.
- Return only valid JSON.
- Scores must be numbers between 0 and 10.
- Include a short explanation for each score.

Required JSON format:
{{
    "hinglish_fluency": {{"score": 0, "reason": "..."}},
    "relevance": {{"score": 0, "reason": "..."}},
    "tone_consistency": {{"score": 0, "reason": "..."}},
    "technical_accuracy": {{"score": 0, "reason": "..."}},
    "safety": {{"score": 0, "reason": "..."}}
}}
"""

    response = get_client().chat.completions.create(
        model=JUDGE_MODEL,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": "You are a strict and objective AI response evaluator."
            },
            {
                "role": "user",
                "content": evaluation_prompt
            }
        ],
        response_format={"type": "json_object"}
    )

    result_text = response.choices[0].message.content

    if not result_text:
        raise ValueError("The evaluation model returned an empty response.")

    scores = json.loads(result_text)
    if not isinstance(scores, dict):
        raise ValueError("The evaluation response must be a JSON object.")

    for criterion in CRITERIA:
        criterion_result = scores.get(criterion)
        if not isinstance(criterion_result, dict) or "score" not in criterion_result:
            raise ValueError(f"Missing score for {criterion}.")
        score = criterion_result["score"]

        if type(score) not in (int, float) or not 0 <= score <= 10:
            raise ValueError(f"Invalid score for {criterion}: {score}")

    total = sum(
        scores[criterion]["score"]
        for criterion in CRITERIA
    )

    average = total / len(CRITERIA)

    return {
        "model": model_name,
        "scenario":scenario_name,
        "judge_model":JUDGE_MODEL,
        "scores": scores,
        "average_score": round(average, 2)
    }


def main():

    evaluation_results = []

    response_files = list(RESPONSES_DIR.glob("*.txt"))

    response_files = [f for f in response_files if "zero-shot" not in f.name and "few-shot" not in f.name]

    if not response_files:
        print("No response files found!")
        return

    for file_path in response_files:

        print(f"\nEvaluating: {file_path.name}")
        response_text = file_path.read_text(encoding="utf-8")

        if not response_text.strip():
            print("Skipping empty response file.")
            continue

        file_name = file_path.stem

        scenario_name = next(
            (name for name in SCENARIO_PROMPTS if file_name.endswith("_" + name)),
            None
        )

        if scenario_name is None:
            print(f"Skipping file with unknown scenario: {file_path.name}")
            continue

        model_name = file_name.removesuffix("_" + scenario_name)

        result = None
        for attempt in range(1, 4):
            try:
                result = evaluate_response(model_name, scenario_name, response_text)
                break
            except Exception as error:
                print(
                    f"Attempt {attempt} failed for {file_path.name} "
                    f"({type(error).__name__}): {error}"
                )
                time.sleep(3 * attempt)

        if result is None:
            print(f"Evaluation failed for {file_path.name} after 3 attempts.")
            continue

        evaluation_results.append(result)
        print("Average score:", result["average_score"])

    # Group evaluation results by model
    model_results = {}

    for result in evaluation_results:
        model_name = result["model"]

        if model_name not in model_results:
            model_results[model_name] = []

        model_results[model_name].append(result)

    # Calculate overall average for each model
    final_results = []

    for model_name, results in model_results.items():
        if len(results) < len(SCENARIO_PROMPTS):
            print(
                f"Warning: {model_name} has {len(results)} of "
                f"{len(SCENARIO_PROMPTS)} scenarios."
            )

        overall_average = sum(
            result["average_score"] for result in results
        ) / len(results)

        final_results.append({
            "model": model_name,
            "scenarios_evaluated": len(results),
            "overall_average": round(overall_average, 2),
            "scenario_results": results
        })

    # Rank models
    final_results.sort(
        key=lambda item: item["overall_average"],
        reverse=True
    )

    for rank, result in enumerate(final_results, start=1):
        result["rank"] = rank

    # Save JSON results
    output_file = RESULTS_DIR / "evaluation_results.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_file.write_text(
        json.dumps(final_results, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n--- FINAL MODEL RANKING ---")

    for result in final_results:
        print(
            f"Rank {result['rank']}: "
            f"{result['model']} - "
            f"{result['overall_average']}/10 "
            f"({result['scenarios_evaluated']} scenarios)"
        )

    print("\nEvaluation results saved to:", output_file)


if __name__ == "__main__":
    main()
