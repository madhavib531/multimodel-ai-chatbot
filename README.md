# 🤖 Multi-Model AI Customer Support Chatbot

A multi-model AI customer-support chatbot built using Python and Streamlit. This project explores different Large Language Models (LLMs), Hinglish prompting, response streaming, performance benchmarking, response caching, and multilingual Retrieval-Augmented Generation (RAG).

## 📌 Project Overview

The objective of this project is to develop and evaluate a customer-support chatbot using multiple AI models and compare their performance based on response quality, latency, and API cost.

The chatbot is designed to answer customer queries related to order tracking, delayed deliveries, cancellations, and refunds using natural Hinglish.

## ✨ Features

- **Multi-Model Integration:** Compare OpenAI GPT-4.1, Claude Haiku, Gemini 3 Flash, and Cohere Command A through OpenRouter.
- **Hinglish Prompt Engineering:** Zero-shot, few-shot, and structured prompting techniques.
- **Streaming Responses:** Display AI-generated responses as they are generated.
- **Response Caching:** Reduce repeated API calls using TTL-based caching.
- **Multilingual RAG:** Retrieve relevant information from an English customer-support knowledge base using multilingual embeddings.
- **Local LLM Testing:** Evaluate Qwen 2.5 3B using Ollama.
- **Performance Benchmarking:** Measure Time to First Byte (TTFB), full response latency, token usage, and API cost.
- **Automated Evaluation:** Evaluate responses based on fluency, relevance, tone, accuracy, and safety.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Chatbot user interface |
| OpenRouter | Cloud LLM API integration |
| OpenAI SDK | API communication |
| Ollama | Local LLM execution |
| ChromaDB | Vector database |
| Sentence Transformers | Multilingual embeddings |
| CacheTools | Response caching |
| Pandas | Performance data analysis |
| Matplotlib | Benchmark visualizations |
| Python-dotenv | Environment variable management |

## 🧠 Models Evaluated

| Model | Provider |
|---|---|
| GPT-4.1 | OpenAI |
| Claude Haiku 5.5 | Anthropic |
| Gemini 3 Flash Preview | Google |
| Command A Plus | Cohere |
| Qwen 2.5 3B | Local via Ollama |

## 📂 Project Structure

```text
multimodel-ai-chatbot/
│
├── app.py
├── chat_compare.py
├── local_model_test.py
├── automated_eval.py
├── cache_manager.py
├── generate_charts.py
├── list_models.py
│
├── prompts.md
├── final_report.md
├── requirements.txt
├── README.md
├── .gitignore
│
├── rag/
│   ├── documents/
│   │   └── customer_support.txt
│   ├── vector_store/
│   └── rag_pipeline.py
│
├── responses/
│
├── results/
│   ├── cost_latency.csv
│   ├── local_model_metrics.csv
│   ├── evaluation_results.json
│   ├── ttfb_comparison.png
│   └── full_latency_comparison.png
│
├── tests/
│
└── assets/
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/multimodel-ai-chatbot.git
cd multimodel-ai-chatbot
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API key

Create a `.env` file in the project root:

```env
OPENROUTER_API_KEY=your_openrouter_api_key
```

Get an API key from [OpenRouter](https://openrouter.ai/).

**Important:** Never upload your `.env` file or expose your API key publicly.

## 🚀 Run the Application

Start the Streamlit chatbot:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## 📊 Performance Evaluation

The project evaluates cloud models based on:

- Time to First Byte (TTFB)
- Full response latency
- Input and output token usage
- API cost per request
- Automated response quality scores

### Benchmark Visualizations

**Time to First Byte Comparison**

![TTFB Comparison](results/ttfb_comparison.png)

**Full Response Latency Comparison**

![Full Latency Comparison](results/full_latency_comparison.png)

## 🔍 Retrieval-Augmented Generation (RAG)

The project uses a multilingual embedding model and ChromaDB to retrieve relevant information from a customer-support knowledge base.

The RAG workflow:

1. Load customer-support documents.
2. Split documents into smaller chunks.
3. Generate multilingual embeddings.
4. Store embeddings in ChromaDB.
5. Retrieve relevant context for a customer query.
6. Pass the retrieved context to an LLM.
7. Generate a contextual Hinglish response.

## 📈 Automated Evaluation

Responses are evaluated using an LLM-based evaluation process.

Evaluation criteria:

- Hinglish fluency
- Relevance
- Tone consistency
- Technical accuracy
- Safety

The evaluation scores are experimental and based on the tested customer-support scenario.

## 📄 Project Report

For detailed implementation, cost analysis, latency analysis, model comparison, and architecture, refer to:

[`final_report.md`](final_report.md)

## 🔮 Future Improvements

- Integrate RAG and caching directly into the Streamlit chatbot.
- Support document uploads for knowledge-base expansion.
- Add persistent conversation history.
- Improve retrieval quality through better document chunking.
- Evaluate models across more customer-support scenarios.
- Deploy the chatbot using Streamlit Community Cloud.

## 👩‍💻 Author

**Your Name**

Computer Science and Engineering Student

## 📜 License

This project is developed for educational and experimental purposes.
