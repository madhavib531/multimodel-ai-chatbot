
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

# Get API key
api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise ValueError("OpenRouter API key not found!")

# Connect to OpenRouter
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key
)

try:
    response = client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "You are a helpful Hinglish customer support assistant."
            },
            {
                "role": "user",
                "content": "Mera order abhi tak deliver nahi hua. Kya karu?"
            }
        ]
    )

    print("\nAI RESPONSE:")
    print(response.choices[0].message.content)

    print("\nTOKEN USAGE:")
    print(response.usage)

except Exception as error:
    print("\nAPI ERROR:")
    print(error)
