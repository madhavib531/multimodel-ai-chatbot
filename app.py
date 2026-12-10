import os
from dotenv import load_dotenv
from openai import OpenAI
import streamlit as st

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

st.set_page_config(
    page_title="AI Customer Support Chatbot",
    page_icon="🤖"
)

st.title("🤖 AI Customer Support Chatbot")
st.caption("Ask questions about orders, delivery, and refunds.")

# Model selection
MODEL_OPTIONS = {
    "GPT-4.1": "openai/gpt-4.1",
    "Claude Haiku": "anthropic/claude-haiku-5.5",
    "Gemini 3 Flash": "google/gemini-3-flash-preview",
    "Cohere Command A": "cohere/command-a-plus"
}

selected_model = st.selectbox(
    "Choose an AI Model",
    list(MODEL_OPTIONS.keys())
)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input

if prompt := st.chat_input("Ask your question here..."):

    # Save and display user message first
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and display assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = client.chat.completions.create(
                model=MODEL_OPTIONS[selected_model],
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful customer-support chatbot. Always respond in natural Hinglish."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                stream=True
            )

            answer = st.write_stream(
                chunk.choices[0].delta.content or ""
                for chunk in response
            )

    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })


st.sidebar.title("Chat Settings")
st.sidebar.write("Selected model:", selected_model)
st.sidebar.button("Clear Chat")
