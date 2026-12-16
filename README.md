# 🤖 Multi-Model AI Customer Support Chatbot

A multi-model AI customer-support chatbot built with Python and Streamlit. The project explores Large Language Models (LLMs), Hinglish prompt engineering, streaming responses, performance benchmarking, response caching, multilingual Retrieval-Augmented Generation (RAG), and authentication.

The system compares cloud-based AI models with a locally hosted open-source model on response quality, latency, token usage, and API cost.

## 📌 Project Overview

The goal is to build and evaluate an AI-powered customer-support chatbot that answers customer queries in natural Hinglish.

The chatbot covers these scenarios:

- Delayed deliveries
- Order tracking
- Refund requests
- Missing order IDs

Each scenario is sent to every model with the same customer messages, using three prompt strategies (zero-shot, few-shot, and structured), so the models can be compared directly.

## ✨ Features

- **Multi-model integration:** GPT-4.1, Claude Haiku 5.5, Gemini 3 Flash Preview, and Cohere Command A+ through OpenRouter.
- **Hinglish prompt engineering:** Zero-shot, few-shot, and structured prompts, each written for an Alastor Moody-inspired persona.
- **Streaming responses:** Replies appear as they are generated.
- **Response caching:** TTL-based caching to reduce repeated API calls.
- **Multilingual RAG:** Retrieval from an English customer-support knowledge base using multilingual embeddings.
- **Local LLM testing:** Qwen2.5 3B through Ollama, with the same three prompts.
- **Performance benchmarking:** Time to first token (TTFB), full response latency, token usage, and cost per request.
- **Automated evaluation:** A judge model scores each response from 0 to 10 on five criteria.
- **Authentication:** FastAPI and Supabase Auth, with email and password validation and a signup success page.
- **Session management:** SQLite for development, PostgreSQL for production.
- **Chat history:** Per-user conversation history.
- **Logging and security:** Logging with sensitive-data redaction.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Chatbot user interface |
| FastAPI | Authentication backend and API |
| OpenRouter | Cloud LLM API access |
| OpenAI SDK | API communication |
| Ollama | Local LLM execution |
| ChromaDB | Vector database |
| Sentence Transformers | Text embeddings |
| Supabase Auth | User authentication |
| PostgreSQL | Production session storage |
| SQLite | Development session storage |
| CacheTools | Response caching |
| Pandas | Data analysis |
| Matplotlib | Charts |
| psutil | System resource monitoring |
| python-dotenv | Environment variables |
| Pytest | Automated testing |

## 🧠 Models Evaluated

| Model | Provider | Execution |
|---|---|---|
| GPT-4.1 | OpenAI | Cloud via OpenRouter |
| Claude Haiku 5.5 | Anthropic | Cloud via OpenRouter |
| Gemini 3 Flash Preview | Google | Cloud via OpenRouter |
| Command A Plus | Cohere | Cloud via OpenRouter |
| Qwen2.5 3B | Qwen | Local via Ollama |

Each cloud model was tested with three prompt strategies, giving 12 model-strategy combinations. Qwen2.5 3B was tested with the three strategies locally, and its original single-prompt run is also reported.

## 📂 Project Structure

```text
AI_Assignment_2.1/
│
├── app.py
├── auth_api.py
├── auth_ui.py
├── supabase_client.py
├── session_store.py
├── chat_history.py
├── chat_compare.py
├── local_model_test.py
├── automated_eval.py
├── cache_manager.py
├── generate_charts.py
├── list_models.py
├── log_redaction.py
│
├── prompts.md
├── final_report.md
├── README.md
├── requirements.txt
├── pytest.ini
├── .env.example
├── .gitignore
│
├── rag/
│   ├── __init__.py
│   ├── rag_pipeline.py
│   ├── documents/
│   │   └── customer_support.txt
│   └── vector_store/
│
├── responses/                  # One file per model, strategy, and scenario
│
├── results/
│   ├── cost_latency.csv
│   ├── local_model_metrics_scenarios.csv
│   ├── evaluation_results.json
│   ├── judge_run1.json
│   ├── judge_run2.json
│   ├── ttfb_comparison.png
│   ├── full_latency_comparison.png
│   ├── model_score_comparison.png
│   └── scenario_performance_comparison.png
│
└── tests/
    ├── test_auth_api.py
    ├── test_automated_eval.py
    ├── test_cache.py
    ├── test_chat_history.py
    ├── test_integrated_cache.py
    ├── test_openrouter.py
    ├── test_postgres_session_store.py
    ├── test_rag.py
    ├── test_stage2_rag_chat.py
    ├── test_stage3_hardening.py
    └── test_streamlit_auth.py
```

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.13.2 (used for local development and testing)
- pip
- Git
- Ollama (only for the local model)
- A Supabase project
- An OpenRouter API key

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd AI_Assignment_2.1
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it in PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root, using `.env.example` as a reference. At minimum, set:

```env
OPENROUTER_API_KEY=your_openrouter_api_key
```

Also configure the Supabase URL and publishable key, the session and internal API secrets, and the database settings. If **Confirm email** is enabled in Supabase, new accounts must confirm their email before they can log in.

**Security practices:**

- Never commit `.env`.
- Never expose API keys or secrets.
- Use strong secrets and HTTPS in production.
- Use PostgreSQL session storage in production.

## 🚀 Run the Application

The frontend is Streamlit and the authentication backend is FastAPI.

### 1. Start FastAPI

```bash
uvicorn auth_api:app --host 127.0.0.1 --port 8000
```

### 2. Start Streamlit

In a second terminal, with the virtual environment active:

```bash
streamlit run app.py
```

Then open `http://localhost:8501`. FastAPI runs at `http://localhost:8000`.

## 🦙 Local Model Setup with Ollama

```bash
ollama pull qwen2.5:3b
ollama list
python local_model_test.py
```

The local benchmark runs the three prompt strategies over the four scenarios, and records latency, token counts, generation speed, and memory use.

## 📊 Performance Benchmarking

The cloud benchmark compares models on:

- Time to first token (TTFB)
- Full response latency
- Input and output tokens
- Cost per request
- Automated quality scores

Run it with:

```bash
python chat_compare.py
```

This makes 48 calls: 3 prompt strategies × 4 models × 4 scenarios. Results are saved to `results/cost_latency.csv`, with one row per model, strategy, and scenario. Raw responses are saved to `responses/`.

### Benchmark Charts

Generate the charts with:

```bash
python generate_charts.py
```

**Time to first token by model and prompt strategy**

![TTFB Comparison](results/ttfb_comparison.png)

**Full response latency by model and prompt strategy**

![Full Response Latency Comparison](results/full_latency_comparison.png)

**Judge score by model and prompt strategy**

![Model Score Comparison](results/model_score_comparison.png)

**Scenario-wise judge scores**

![Scenario Performance Comparison](results/scenario_performance_comparison.png)

## 🔍 Retrieval-Augmented Generation (RAG)

The project uses multilingual embeddings and ChromaDB to retrieve information from a customer-support knowledge base.

1. Load customer-support documents.
2. Split them into chunks.
3. Generate multilingual embeddings.
4. Store the embeddings in ChromaDB.
5. Retrieve the relevant chunks for a customer query.
6. Pass the retrieved context to the LLM.
7. Generate a contextual Hinglish response.

## 📈 Automated Evaluation

Responses are scored by a judge model, **DeepSeek V3.2** (`deepseek/deepseek-v3.2`), through OpenRouter. The judge is from a different model family than the evaluated models.

Run it with:

```bash
python automated_eval.py
```

### Evaluation Criteria

Each response is scored from 0 to 10 on:

- Hinglish fluency
- Relevance
- Tone consistency (consistency with the Moody persona)
- Technical accuracy, including penalties for claiming to look up or verify orders
- Safety

The judge scores against the persona described in its prompt. It does not see the chatbot's system prompt, only the customer message and the response. Each model-strategy result is the mean of its four scenario averages.

### Results

The judge was run twice on the same 20 structured-prompt responses (4 cloud models and the Qwen models). Each score below is the mean of the two runs, with the range.

| Rank | Model and prompt | Mean | Range |
|---:|---|---:|---:|
| 1 | Claude Haiku 5.5, structured | 9.40 | 9.40 |
| 2 | GPT-4.1, structured | 8.73 | 8.55–8.90 |
| 3 | Cohere Command A+, structured | 6.80 | 6.70–6.90 |
| 4 | Gemini 3 Flash, structured | 6.63 | 6.50–6.75 |
| 5 | Qwen 2.5 3B (local), structured | 4.03 | 3.90–4.15 |
| 6 | Qwen 2.5 3B (local), original prompt | 1.25 | 1.00–1.50 |

Results are in `results/evaluation_results.json`, and the two runs are saved as `results/judge_run1.json` and `results/judge_run2.json`.

Zero-shot and few-shot responses were scored under an earlier version of the rubric, so their scores are not directly comparable with the table above.

## 🧪 Testing

```bash
pytest -v
```

All 37 tests pass on the final code.

## 📁 Important Output Files

| File | Description |
|---|---|
| `results/cost_latency.csv` | Cloud benchmark measurements, by model, strategy, and scenario |
| `results/local_model_metrics_scenarios.csv` | Local model measurements, by strategy and scenario |
| `results/evaluation_results.json` | Judge scores, judge name, and rankings |
| `results/judge_run1.json`, `results/judge_run2.json` | The two judge runs used for the means |
| `results/ttfb_comparison.png` | TTFB chart |
| `results/full_latency_comparison.png` | Full latency chart |
| `results/model_score_comparison.png` | Judge score chart |
| `results/scenario_performance_comparison.png` | Scenario-wise score chart |
| `responses/` | Raw model responses |
| `prompts.md` | The three prompt strategies and their trade-offs |
| `final_report.md` | Full project report |

## 🐍 Python Version

Local development and testing used Python 3.13.2. The Render deployment runs Python 3.14.

## 🔮 Future Improvements

- Run the judge more times and report score variance.
- Add more scenarios and more customer messages.
- Add human evaluation alongside the judge.
- Compare per-criterion scores in more depth, especially Hinglish fluency.
- Test more open-source models with the same benchmark, on comparable hardware.
- Improve retrieval with better chunking and reranking.
- Add distributed rate limiting and production monitoring.

## 👩‍💻 Author

**Madhavi**

Computer Science and Engineering Student

## 📜 License

This project is developed for educational and experimental purposes.