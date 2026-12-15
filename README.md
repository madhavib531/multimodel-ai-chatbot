# 🤖 Multi-Model AI Customer Support Chatbot

A multi-model AI customer-support chatbot built using Python and Streamlit. This project explores Large Language Models (LLMs), Hinglish prompt engineering, streaming responses, performance benchmarking, response caching, multilingual Retrieval-Augmented Generation (RAG), and authentication.

The system compares cloud-based AI models with a locally hosted open-source model to evaluate response quality, latency, token usage, and API cost.

## 📌 Project Overview

The objective of this project is to develop and evaluate an AI-powered customer-support chatbot capable of understanding and responding to customer queries in natural Hinglish.

The chatbot handles customer-support scenarios related to:

- Order tracking
- Delayed deliveries
- Refund requests
- Missing order IDs

Multiple LLMs are evaluated using the same customer-support scenarios to compare their performance and identify a suitable model for production use.

## ✨ Features

- **Multi-Model Integration:** Compare GPT-4.1, Claude Haiku 5.5, Gemini 3 Flash Preview, and Cohere Command A Plus through OpenRouter.
- **Hinglish Prompt Engineering:** Implement zero-shot, few-shot, and structured prompting techniques.
- **Streaming Responses:** Display AI-generated responses as they are generated.
- **Response Caching:** Reduce repeated API calls using TTL-based caching.
- **Multilingual RAG:** Retrieve relevant information from an English customer-support knowledge base using multilingual embeddings.
- **Local LLM Testing:** Evaluate Qwen2.5 3B using Ollama.
- **Performance Benchmarking:** Measure Time to First Byte (TTFB), full response latency, token usage, and API cost.
- **Automated Evaluation:** Evaluate responses based on Hinglish fluency, relevance, tone consistency, technical accuracy, and safety.
- **Authentication:** Implement user authentication using FastAPI and Supabase Auth.
- **Session Management:** Support SQLite development sessions and PostgreSQL session storage.
- **Chat History:** Maintain customer conversation history.
- **Logging and Security:** Include logging and sensitive-data redaction functionality.
- **Benchmark Visualizations:** Generate charts comparing latency, model scores, and scenario performance.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Chatbot user interface |
| FastAPI | Authentication backend and API |
| OpenRouter | Cloud LLM API integration |
| OpenAI SDK | API communication |
| Ollama | Local LLM execution |
| ChromaDB | Vector database |
| Sentence Transformers | Text embeddings |
| Supabase Auth | User authentication |
| PostgreSQL | Production session storage |
| SQLite | Development session storage |
| CacheTools | Response caching |
| Pandas | Performance data analysis |
| Matplotlib | Benchmark visualizations |
| psutil | System resource monitoring |
| Python-dotenv | Environment variable management |
| Pytest | Automated testing |

## 🧠 Models Evaluated

| Model | Provider | Execution |
|---|---|---|
| GPT-4.1 | OpenAI | Cloud via OpenRouter |
| Claude Haiku 5.5 | Anthropic | Cloud via OpenRouter |
| Gemini 3 Flash Preview | Google | Cloud via OpenRouter |
| Command A Plus | Cohere | Cloud via OpenRouter |
| Qwen2.5 3B | Qwen | Local via Ollama |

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
├── responses/
│   └── Saved model responses
│
├── results/
│   ├── cost_latency.csv
│   ├── local_model_metrics_scenarios.csv
│   ├── evaluation_results.json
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

- Python 3.13.2 (version used during development)
- pip
- Git
- Ollama (only required for local model testing)
- Supabase project
- OpenRouter API key

### 1. Clone the Repository

Replace the repository URL with your actual GitHub repository URL.

```bash
git clone <YOUR_REPOSITORY_URL>
cd AI_Assignment_2.1
```

Alternatively, open your existing project folder directly in VS Code.

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root using `.env.example` as a reference.

Configure the required values for:

- OpenRouter API access.
- Supabase project URL.
- Supabase publishable key.
- Session secret.
- Internal API secret.
- Authentication and database settings.

Example cloud API configuration:

```env
OPENROUTER_API_KEY=your_openrouter_api_key
```

Get an API key from [OpenRouter](https://openrouter.ai/).

Create a Supabase project at [Supabase](https://supabase.com/) and configure the authentication settings.

**Important security practices:**

- Never upload `.env` to GitHub.
- Never expose API keys or secret values.
- Use strong secret values for production.
- Use HTTPS and secure cookie settings in production.
- Configure PostgreSQL session storage for production deployment.

## 🚀 Run the Application

The application uses Streamlit for the frontend and FastAPI for authentication operations.

### 1. Start FastAPI

Open a terminal in the project directory:

```bash
uvicorn auth_api:app --host 127.0.0.1 --port 8000
```

### 2. Start Streamlit

Open another terminal, activate the virtual environment, and run:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

FastAPI is available locally at:

```text
http://localhost:8000
```

## 🦙 Local Model Setup with Ollama

Install Ollama and download the Qwen2.5 3B model:

```bash
ollama pull qwen2.5:3b
```

Verify the installed model:

```bash
ollama list
```

Run the local model benchmark:

```bash
python local_model_test.py
```

The local model benchmark records response latency, token counts, generation speed, and system resource measurements.

## 📊 Performance Benchmarking

The project compares cloud models based on:

- Time to First Byte (TTFB).
- Full response latency.
- Input and output token usage.
- Estimated API cost per request.
- Automated response quality scores.

Run the cloud benchmark:

```bash
python chat_compare.py
```

The benchmark results are stored in:

```text
results/cost_latency.csv
```

Raw model responses are stored in the `responses/` directory.

### Benchmark Visualizations

Generate the charts:

```bash
python generate_charts.py
```

The generated charts are saved in the `results/` directory.

**Time to First Byte Comparison**

![TTFB Comparison](results/ttfb_comparison.png)

**Full Response Latency Comparison**

![Full Response Latency Comparison](results/full_latency_comparison.png)

**Model Evaluation Scores**

![Model Score Comparison](results/model_score_comparison.png)

**Scenario-wise Performance**

![Scenario Performance Comparison](results/scenario_performance_comparison.png)

## 🔍 Retrieval-Augmented Generation (RAG)

The project uses multilingual embeddings and ChromaDB to retrieve relevant information from a customer-support knowledge base.

### RAG Workflow

1. Load customer-support documents.
2. Split documents into smaller chunks.
3. Generate multilingual embeddings.
4. Store embeddings in ChromaDB.
5. Retrieve relevant context for a customer query.
6. Pass the retrieved context to an LLM.
7. Generate a contextual Hinglish response.

The retrieved knowledge helps the assistant generate responses relevant to the customer-support information available in the knowledge base.

## 📈 Automated Evaluation

Responses are evaluated using an LLM-based evaluation process.

GPT-4.1 is used as the judge model.

### Evaluation Criteria

- Hinglish fluency.
- Relevance.
- Tone consistency.
- Technical accuracy.
- Safety.

Each criterion is scored from 0 to 10.

The recorded overall evaluation results are:

| Rank | Model | Overall Score |
|---:|---|---:|
| 1 | Claude Haiku 5.5 | 9.75 |
| 2 | GPT-4.1 | 9.00 |
| 3 | Cohere Command A Plus | 8.40 |
| 4 | Gemini 3 Flash Preview | 8.15 |
| 5 | Qwen2.5 3B Local | 1.30 |

The evaluation scores are experimental and based on the tested customer-support scenarios.

Results are saved in:

```text
results/evaluation_results.json
```

## 🧪 Testing

Run the project test suite using:

```bash
pytest -v
```

The recorded development test result was 37 passing tests. Run the command above to verify the current project state.

The tests cover authentication, caching, chat history, model integration, RAG, session storage, and security-related functionality.

## 📁 Important Output Files

| File | Description |
|---|---|
| `results/cost_latency.csv` | Cloud model benchmark measurements |
| `results/local_model_metrics_scenarios.csv` | Local model performance measurements |
| `results/evaluation_results.json` | Automated model evaluation results |
| `results/ttfb_comparison.png` | TTFB comparison chart |
| `results/full_latency_comparison.png` | Full response latency chart |
| `results/model_score_comparison.png` | Model score comparison chart |
| `results/scenario_performance_comparison.png` | Scenario-wise evaluation chart |
| `responses/` | Saved raw model responses |
| `prompts.md` | Prompt engineering strategies |
| `final_report.md` | Complete project report |

## 📄 Project Report

For detailed implementation, cost analysis, latency analysis, Hinglish quality analysis, model comparison, production recommendations, and architecture diagrams, refer to:

[final_report.md](final_report.md)

## 🔮 Future Improvements

- Expand the benchmark to include more customer-support scenarios.
- Perform human evaluation alongside automated model evaluation.
- Export individual evaluation criterion scores for more detailed Hinglish analysis.
- Optimize local model inference.
- Expand the RAG knowledge base.
- Improve retrieval quality through document chunking and reranking.
- Add distributed rate limiting for multi-instance deployment.
- Improve monitoring and production logging.
- Conduct load and security testing before deployment.

## 👩‍💻 Author

**Madhavi**

Computer Science and Engineering Student

## 📜 License

This project is developed for educational and experimental purposes.
