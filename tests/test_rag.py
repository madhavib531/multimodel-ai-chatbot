
import os
from openai.types.chat import ChatCompletionMessageParam
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from rag.rag_pipeline import (
    index_documents,
    retrieve_context
)

# Load OpenRouter API key
BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError("OPENROUTER_API_KEY not found in .env")

# OpenRouter client
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY
)

MODEL = "openai/gpt-4.1"

# Step 1: Index knowledge-base documents
index_documents()

# Step 2: Ask a Hinglish question
question = "Mera order abhi tak deliver nahi hua. Main kya karun?"

print("\nCustomer Question:", question)

# Step 3: Retrieve relevant information
results = retrieve_context(question)

retrieved_documents = results.get("documents")

if not retrieved_documents or not retrieved_documents[0]:
    print("No relevant information found.")
    raise SystemExit

context = "\n".join(retrieved_documents[0])

print("\nRetrieved Context:")
print(context)

# Step 4: Send question and context to the LLM
messages :list[ChatCompletionMessageParam]=[
    {
        "role": "system",
        "content": """
        You are a helpful customer-support chatbot.

        Instructions:
        - Always respond in natural Hinglish.
        - Use simple Hindi-English mixed language.
        - Answer using the provided knowledge-base context.
        - Do not invent policies or order details.
        - If information is insufficient, ask for clarification.
        - Keep the response concise and polite.
        """
    },
    {
        "role": "user",
        "content": f"""
        Customer Question:
        {question}

        Retrieved Knowledge-Base Context:
        {context}

        Provide the customer with a helpful Hinglish response.
        """
    }
]

response = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    temperature=0.3
)

# Step 5: Display final answer
answer = response.choices[0].message.content

print("\n--- FINAL HINGLISH RESPONSE ---")
print(answer)
