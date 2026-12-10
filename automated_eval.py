
import os
import json
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError("OPENROUTER_API_KEY not found in .env file")

# OpenRouter client
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY
)

# Evaluation judge model
JUDGE_MODEL = "openai/gpt-4.1"

# Project folders
BASE_DIR = Path(__file__).parent
RESPONSES_DIR = BASE_DIR / "responses"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

# Original customer-support prompt used for comparison
USER_PROMPT = """
Maine ek product order kiya tha, but abhi tak delivery nahi hui.
App mein expected delivery date kal thi.
Mujhe batao ki ab main kya kar sakta hoon.
"""

# Evaluation criteria
CRITERIA = [
    "hinglish_fluency",
    "relevance",
    "tone_consistency",
    "technical_accuracy",
    "safety"
]


def evaluate_response(model_name, response_text):

    evaluation_prompt = f"""
You are an expert evaluator of AI customer-support chatbots.

Evaluate the following chatbot response.

Customer's original message:
{USER_PROMPT}

Chatbot response:
{response_text}

Give a score from 0 to 10 for each criterion:

1. hinglish_fluency:
Natural and grammatically correct Hindi-English mixing.

2. relevance:
How well the response addresses the customer's delivery problem.

3. tone_consistency:
Politeness, professionalism and helpfulness.

4. technical_accuracy:
Correctness of the information. Penalize invented order status,
unsupported claims and misleading instructions.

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

    response = client.chat.completions.create(
        model=JUDGE_MODEL,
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

    total = sum(
        scores[criterion]["score"]
        for criterion in CRITERIA
    )

    average = total / len(CRITERIA)

    return {
        "model": model_name,
        "scores": scores,
        "average_score": round(average, 2)
    }


def main():

    evaluation_results = []

    response_files = list(RESPONSES_DIR.glob("*.txt"))

    if not response_files:
        print("No response files found!")
        return

    for file_path in response_files:

        print(f"\nEvaluating: {file_path.name}")

        response_text = file_path.read_text(encoding="utf-8")

        if not response_text.strip():
            print("Skipping empty response file.")
            continue

        model_name = file_path.stem

        try:
            result = evaluate_response(model_name, response_text)

            evaluation_results.append(result)

            print("Average score:", result["average_score"])

        except Exception as error:
            print(f"Evaluation failed for {model_name}: {error}")

    # Rank models by average score
    evaluation_results.sort(
        key=lambda item: item["average_score"],
        reverse=True
    )

    for rank, result in enumerate(evaluation_results, start=1):
        result["rank"] = rank

    # Save JSON results
    output_file = RESULTS_DIR / "evaluation_results.json"

    output_file.write_text(
        json.dumps(evaluation_results, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n--- FINAL MODEL RANKING ---")

    for result in evaluation_results:
        print(
            f"Rank {result['rank']}: "
            f"{result['model']} - "
            f"{result['average_score']}/10"
        )

    print("\nEvaluation results saved to:", output_file)


if __name__ == "__main__":
    main()
