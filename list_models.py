
import os
import json
from urllib.request import Request, urlopen
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise ValueError("OpenRouter API key not found in .env")

url = "https://openrouter.ai/api/v1/models"

request = Request(
    url,
    headers={"Authorization": f"Bearer {api_key}"}
)

with urlopen(request, timeout=30) as response:
    data = json.loads(response.read().decode("utf-8"))

categories = {
    "OpenAI": ("openai/",),
    "Claude": ("anthropic/",),
    "Gemini": ("google/",),
    "Cohere": ("cohere/",),
    "Open-weight candidates": (
        "meta-llama/",
        "mistralai/",
        "google/",
        "qwen/",
    ),
}

models = data.get("data", [])

for category, prefixes in categories.items():
    print(f"\n{'=' * 55}")
    print(category)
    print("=" * 55)

    matches = [
        model for model in models
        if model.get("id", "").startswith(prefixes)
    ]

    for model in matches:
        pricing = model.get("pricing", {})

        print(f"\nName: {model.get('name')}")
        print(f"ID: {model.get('id')}")
        print(f"Input price: {pricing.get('prompt')}")
        print(f"Output price: {pricing.get('completion')}")
