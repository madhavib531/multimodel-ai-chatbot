# AI Assignment 2.1: Hinglish Customer-Support Chatbot

## 1. Introduction

This project builds an AI customer-support assistant that answers customer queries in Hinglish (a mix of Hindi and English). It compares four cloud models and one local open-source model, using three prompt strategies, and evaluates the responses with an automated judge.

The project covers prompt design, multi-model benchmarking, local model testing, automated evaluation, cost and latency analysis, and a working application with RAG, caching, and authentication.

### Objectives

- Design three prompt strategies for a Hinglish customer-support persona (Alastor Moody).
- Compare cloud models on latency, token use, and cost, using identical customer messages.
- Benchmark a local open-source model on latency and system resources.
- Score responses with an automated judge across five criteria.
- Build a working application with RAG, caching, and authentication.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.13.2 (development) |
| Frontend | Streamlit |
| Backend API | FastAPI |
| Cloud LLM access | OpenRouter (OpenAI-compatible SDK) |
| Cloud models | GPT-4.1, Claude Haiku 5.5, Gemini 3 Flash Preview, Cohere Command A+ |
| Local model | Qwen2.5 3B via Ollama |
| Judge model | DeepSeek V3.2 via OpenRouter |
| Vector database | ChromaDB |
| Embeddings | Sentence Transformers |
| Authentication | Supabase Auth |
| Session storage | SQLite (development), PostgreSQL (production) |
| Analysis and charts | Pandas, Matplotlib |
| System monitoring | psutil |
| Testing | Pytest |

## 3. Prompt Strategies

The chatbot uses an Alastor Moody-inspired persona: alert, vigilant, blunt, and careful not to invent information. Three prompt strategies were written for it. The full prompts and their trade-offs are in `prompts.md`.

### 3.1 Zero-Shot

The prompt gives instructions only, with no examples.

- **Strength:** short, cheap, and fast.
- **Weakness:** the model may interpret the instructions differently on each call.

### 3.2 Few-Shot

The prompt includes three example customer messages and the replies expected for them.

- **Strength:** the replies follow a visible pattern.
- **Weakness:** the prompt is longer, which adds cost and can add start-up latency.

### 3.3 Structured

The prompt is divided into labeled sections: role, language and style, task, constraints, and output format. The constraints forbid invented order details, forbid claiming to have checked an order, and require asking for the Order ID when it is needed.

- **Strength:** the most explicit control over what the model may say. It is the strategy selected in `prompts.md`.
- **Weakness:** it is the longest instruction set, and individual rules can still be read differently.

### 3.4 Observed Differences

The judge results show a pattern across strategies. Zero-shot replies more often promised pickup, refund timelines, or order tracking, which the prompts forbid. Few-shot and structured replies mostly stayed within the constraints.

## 4. Cloud Benchmark

### 4.1 Setup

Four cloud models were called through OpenRouter with the same four customer messages (delayed delivery, order tracking, refund request, and missing order ID) and each of the three prompt strategies. That is 48 calls. Each call was streamed, so TTFB (time to first token) and full latency were measured from the request to the first and last tokens. Caching was disabled for all benchmark calls.

### 4.2 Latency by Model and Prompt Strategy

Averages across the four scenarios:

| Model | Prompt | Avg. TTFB (s) | Avg. Full Latency (s) |
|---|---|---:|---:|
| GPT-4.1 | zero-shot | 1.39 | 1.82 |
| GPT-4.1 | few-shot | 0.90 | 1.31 |
| GPT-4.1 | structured | 1.01 | 1.43 |
| Claude Haiku 5.5 | zero-shot | 1.39 | 2.95 |
| Claude Haiku 5.5 | few-shot | 1.39 | 2.69 |
| Claude Haiku 5.5 | structured | 0.79 | 2.93 |
| Gemini 3 Flash | zero-shot | 1.14 | 2.36 |
| Gemini 3 Flash | few-shot | 1.15 | 1.65 |
| Gemini 3 Flash | structured | 1.50 | 2.15 |
| Cohere Command A+ | zero-shot | 2.14 | 2.70 |
| Cohere Command A+ | few-shot | 1.39 | 2.06 |
| Cohere Command A+ | structured | 1.28 | 1.83 |

![TTFB Comparison](results/ttfb_comparison.png)

![Full Response Latency Comparison](results/full_latency_comparison.png)

GPT-4.1 had the lowest full latency in all three strategies. Claude Haiku's structured prompt had the lowest TTFB of any cloud run (0.79 s), but its full latency was among the highest, because its replies were longer. Cohere's zero-shot prompt had the highest TTFB among the cloud runs. Differences of a few tenths of a second are within the normal variation of a single API call and should not be over-read.

### 4.3 Cost per Request

**[Pending: insert the table from the recalculation command, with columns Model, Prompt, Average cost per request, and Average input and output tokens.]**

Costs are estimated from the usage values that OpenRouter returns for each call. Prices can change, so the report uses the measured values in `results/cost_latency.csv`.

### 4.4 Monthly Cost Projection

Assumptions: 100 requests per user per month, and 1,000 active users. Each request costs the average measured for its model and prompt.

**[Pending: fill from section 4.3. Show cost per user per month and cost for 1,000 users per month, for each model and prompt.]**

## 5. Local Model Benchmark

### 5.1 Setup

Qwen2.5 3B ran through Ollama on the development laptop, using the same three prompt strategies and four scenarios (12 runs). Local runs are not directly comparable to the cloud API runs. The laptop's hardware and the absence of a network hop both affect the numbers, so the two groups should be compared only in broad terms.

### 5.2 Latency

| Prompt | Avg. TTFB (s) | Avg. Full Latency (s) |
|---|---:|---:|
| zero-shot | 4.73 | 18.07 |
| few-shot | 4.04 | 9.65 |
| structured | 4.40 | 31.64 |

Qwen's TTFB was about three times the cloud models', and its full latency was between roughly five and seventeen times longer. Full latency also depends on output length, so the structured run's longer replies account for much of its time.

### 5.3 System Resources

**[Pending: insert the table from the resource command, with columns Prompt, Avg. tokens per second, System RAM before and after (GB), and Python process RAM (MB).]**

GPU utilization and Ollama's own memory use were not measured, so the report does not state them.

## 6. Automated Evaluation

### 6.1 Method

DeepSeek V3.2 scored each response on five criteria from 0 to 10: Hinglish fluency, relevance, tone consistency, technical accuracy, and safety. The judge was instructed to score tone against the Moody persona, not against politeness, and to penalize any claim that the chatbot can look up, track, or verify an order.

The judge does not see the chatbot's system prompt. It sees only the customer message and the response, plus the persona description in its own prompt.

The rubric was revised during the project. The invented-capability rule was added after the first full run, and it lowered several scores. Only the revised rubric is used for the results below.

### 6.2 Results

The judge was run twice on the same 20 structured-prompt responses. Each score is the mean of the two runs, with the range.

| Rank | Model and prompt | Mean | Range |
|---:|---|---:|---:|
| 1 | Claude Haiku 5.5, structured | 9.40 | 9.40 |
| 2 | GPT-4.1, structured | 8.73 | 8.55–8.90 |
| 3 | Cohere Command A+, structured | 6.80 | 6.70–6.90 |
| 4 | Gemini 3 Flash, structured | 6.63 | 6.50–6.75 |
| 5 | Qwen 2.5 3B (local), structured | 4.03 | 3.90–4.15 |
| 6 | Qwen 2.5 3B (local), original prompt | 1.25 | 1.00–1.50 |

![Model Score Comparison](results/model_score_comparison.png)

![Scenario Performance Comparison](results/scenario_performance_comparison.png)

Claude and GPT-4.1 ranked first and second in both runs. Cohere and Gemini overlapped within the run-to-run range, so they should be reported as tied. The two Qwen entries were clearly last.

### 6.3 Limitations of the Judge

- The judge is a language model, so its scores are informed opinions, not ground truth.
- Scores changed between runs on identical files, by up to about 0.5 points on some entries. Differences smaller than this should not be treated as a ranking.
- The judge scored only the structured prompt under the final rubric. Zero-shot and few-shot were scored under an earlier rubric and are discussed qualitatively in section 3.4.
- Qwen's order-tracking response scored 8.8 to 9.0, against 2 to 3 on its other scenarios. **[Verify the response before submitting, and state the result here.]**

## 7. Model Comparison

### 7.1 GPT-4.1

- **Strengths:** lowest full latency in all three prompt strategies; strong judge scores (8.73 mean).
- **Weaknesses:** the highest cost per request in the benchmark.

### 7.2 Claude Haiku 5.5

- **Strengths:** highest judge score (9.40 mean) with the structured prompt; lowest TTFB with that prompt.
- **Weaknesses:** long replies, which give high full latency.

### 7.3 Cohere Command A+

- **Strengths:** competitive full latency with the few-shot and structured prompts.
- **Weaknesses:** the highest TTFB with the zero-shot prompt; scored lower on technical accuracy because replies promised to track orders.

### 7.4 Gemini 3 Flash Preview

- **Strengths:** consistently in the Moody persona, with blunt, vigilant language.
- **Weaknesses:** the lowest scores among the cloud models (6.63 mean), mainly on delayed-delivery replies.

### 7.5 Qwen2.5 3B (Local)

- **Strengths:** runs offline, with no API cost and no data leaving the machine.
- **Weaknesses:** the longest latency; the lowest scores, with some replies in pure Devanagari instead of Hinglish.

## 8. Recommendation

For production, **Claude Haiku 5.5 with the structured prompt** is the strongest option in this benchmark, with the highest judge score (9.40). It stays within the constraints and uses Hinglish consistently.

GPT-4.1 with the structured prompt is a reasonable alternative when response speed matters most, because it had the lowest full latency. Its judge score (8.73) is close behind Claude's, but its cost per request is the highest.

A local model is not suitable as the primary model. It is useful only where offline operation or data privacy outweighs latency and quality.

Before deployment, the team should run the judge more times, review a sample of replies by a Hinglish speaker, add more scenarios, and track costs in production.

## 9. System Architecture

The system has four layers, as required by the assignment:

```mermaid
flowchart TD
    A[Customer Query] --> B[API Layer]
    B --> C[Prompting Layer]
    C --> D[Evaluation Layer]
    D --> E[Logging System]
    E --> F[Responses and Benchmark Results]

    B --- B1[OpenRouter API]
    B --- B2[FastAPI]
    B --- B3[Ollama Local API]

    C --- C1[Zero-Shot Prompt]
    C --- C2[Few-Shot Prompt]
    C --- C3[Structured Prompt]

    D --- D1[DeepSeek V3.2 Judge]
    D --- D2[Five Criteria Scores]

    E --- E1[Latency and Token Usage]
    E --- E2[Cost Measurements]
    E --- E3[Raw Responses]
    E --- E4[CSV and JSON Results]
```

**API layer:** calls cloud models through OpenRouter and the local model through Ollama. FastAPI handles authentication and sessions.

**Prompting layer:** the three prompt strategies, with the persona and language rules.

**Evaluation layer:** the judge model, which scores each response on five criteria.

**Logging system:** records latency, token use, cost, raw responses, and results in CSV and JSON files.

## 10. Additional Features

### 10.1 RAG

Retrieval uses Sentence Transformers embeddings and ChromaDB over a customer-support knowledge base. Retrieved context is passed to the model. The RAG benchmark recorded a cold retrieval time of about 12.7 seconds and a warm retrieval time of about 0.04 seconds, showing the cost of loading the embedding model once.

### 10.2 Caching

Responses can be cached with a TTL to avoid repeated model calls. Caching was disabled for all benchmark runs so that latency measurements reflect real calls.

### 10.3 Authentication

The FastAPI service uses Supabase Auth and provides signup, login, logout, CSRF protection, origin validation, and cookie-based sessions. Signup validates the email format and enforces password rules, then shows a success page with a link to login. Sessions are stored in SQLite in development and PostgreSQL in production.

The application is deployed on Streamlit Community Cloud (frontend) and Render (backend).

## 11. Testing

The test suite has 37 tests, covering authentication, caching, chat history, model integration, RAG, session storage, and security. All 37 pass on the final code.

## 12. Limitations

- The benchmark uses four customer messages, which is a small sample.
- Latency varies with network conditions and provider load.
- Judge scores come from two runs. Scores moved by up to about 0.5 points between runs.
- Only the structured prompt was judged under the final rubric.
- Local and cloud latencies were measured on different hardware and networks, so they are not directly comparable.
- Production deployment, HTTPS, and load testing have not been fully validated.

## 13. Conclusion

Claude Haiku 5.5 with the structured prompt gave the best replies in this benchmark, with a judge score of 9.40. GPT-4.1 was second and had the lowest latency. Cohere and Gemini scored lower, mainly because their replies promised actions the chatbot cannot perform. The local Qwen model was clearly weaker and much slower on the laptop used for testing.

The project also delivers a working application with RAG, caching, and authentication, supported by 37 passing tests.

## 14. Output Files

| File | Purpose |
|---|---|
| `results/cost_latency.csv` | Cloud benchmark measurements |
| `results/local_model_metrics_scenarios.csv` | Local model measurements |
| `results/evaluation_results.json` | Judge scores and rankings |
| `results/judge_run1.json`, `results/judge_run2.json` | The two judge runs |
| `results/ttfb_comparison.png` | TTFB chart |
| `results/full_latency_comparison.png` | Full latency chart |
| `results/model_score_comparison.png` | Judge score chart |
| `results/scenario_performance_comparison.png` | Scenario-wise score chart |
| `responses/` | Raw model responses |
| `prompts.md` | Prompt strategies and trade-offs |