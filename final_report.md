# AI Assignment 2.1 – AI-Powered Customer Support Assistant

## 1. Introduction

The objective of this project is to develop an AI-powered customer support assistant capable of understanding and responding to customer queries in Hinglish (a mixture of Hindi and English).

The system uses Large Language Models (LLMs), prompt engineering, model benchmarking, automated evaluation, Retrieval-Augmented Generation (RAG), authentication, and response caching to provide context-aware customer support.

The project compares multiple cloud-based models and a locally hosted open-source model based on response quality, latency, token usage, cost, and resource consumption.

### Project Objectives

- Develop a customer support assistant that understands Hinglish queries.
- Implement and compare three prompt engineering strategies.
- Benchmark multiple cloud-based LLMs using the same test scenarios.
- Evaluate a locally hosted open-source model using Ollama.
- Measure Time to First Byte (TTFB), full response latency, token usage, and cost.
- Implement automated LLM-based evaluation.
- Integrate RAG for retrieving relevant customer support information.
- Implement authentication, chat history, response caching, and logging.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Backend API | FastAPI |
| Cloud LLM Access | OpenRouter |
| Cloud Models | GPT-4.1, Claude Haiku 5.5, Gemini 3 Flash Preview, Cohere Command A Plus |
| Local LLM | Qwen2.5 3B |
| Local Model Runtime | Ollama |
| Vector Database | ChromaDB |
| Embeddings | SentenceTransformers |
| Authentication | Supabase Auth |
| Database | PostgreSQL / SQLite development session store |
| Data Analysis | Pandas |
| Visualization | Matplotlib |
| System Monitoring | psutil |
| Testing | Pytest |

## 3. Prompt Engineering Strategies

Three prompt engineering strategies were developed for Hinglish customer support.

The assistant uses the Alastor Moody personality, with an emphasis on vigilance, direct communication, discipline, and customer support accuracy.

### 3.1 Zero-Shot Prompting

Zero-shot prompting provides the model with instructions without giving example conversations.

**Approach:**
- Define the customer support role.
- Specify Hinglish as the response language.
- Explain the expected behaviour.
- Set basic response and accuracy constraints.

**Advantages:**
- Simple to implement.
- Requires fewer prompt tokens.
- Easy to modify and maintain.

**Limitations:**
- Output consistency may vary.
- The model may interpret instructions differently.
- Less control over the exact response format.

### 3.2 Few-Shot Prompting

Few-shot prompting provides sample customer queries and expected responses.

**Approach:**
- Provide example customer support conversations.
- Demonstrate the expected Hinglish tone.
- Show how the assistant should handle different customer situations.
- Guide the model using input-output examples.

**Advantages:**
- Helps establish consistent response patterns.
- Improves understanding of the expected Hinglish style.
- Demonstrates how to handle common customer queries.

**Limitations:**
- Increases prompt token consumption.
- Requires carefully selected examples.
- Longer prompts may increase latency and cost.

### 3.3 Structured Prompting

Structured prompting separates the instructions into clearly defined sections.

**Approach:**
- Role: Define the AI customer support assistant.
- Personality: Specify the Alastor Moody-inspired communication style.
- Task: Explain the customer support responsibilities.
- Language: Require natural Hinglish responses.
- Constraints: Define accuracy, safety, and response limitations.
- Output: Specify how the assistant should structure its answers.

**Advantages:**
- Instructions are easier to understand and maintain.
- Provides better control over tone and response behaviour.
- Separates responsibilities and constraints clearly.

**Limitations:**
- Requires careful prompt design.
- Detailed instructions may increase token usage.
- Results still depend on the selected model.

### 3.4 How the Model Processes Prompts

The model receives the system instructions and customer query as input. It processes the text using tokenization and transformer-based neural network operations to predict the next tokens.

The prompt provides context about the assistant's role, personality, language, and expected response. The model uses this context to generate a relevant answer.

The three strategies influence how clearly the model understands the task and how consistently it follows the instructions.

The actual prompts, rationale, trade-offs, and implementation details are documented in `prompts.md`.

## 4. Cloud Model Benchmarking

Four cloud-based models were compared using OpenRouter.

### 4.1 Models Selected

| Model | Provider |
|---|---|
| GPT-4.1 | OpenAI |
| Claude Haiku 5.5 | Anthropic |
| Gemini 3 Flash Preview | Google |
| Command A Plus | Cohere |

### 4.2 Benchmark Methodology

All four models were tested using the same system prompt and four customer support scenarios.

The benchmark uses streaming responses to measure the time taken to receive the first response content and the total response generation time.

The following metrics were recorded:

- **TTFB:** Time taken to receive the first response content.
- **Full Latency:** Total time taken to complete the response.
- **Input Tokens:** Number of tokens sent to the model.
- **Output Tokens:** Number of tokens generated by the model.
- **Cost per Request:** Estimated API cost for an individual request.

The benchmark was performed without response caching to avoid cache hits affecting the measurements.

### 4.3 Test Scenarios

| Scenario | Description |
|---|---|
| Delayed Delivery | Customer asks about a delayed order. |
| Order Tracking | Customer wants to know the current order status. |
| Refund Request | Customer requests a refund. |
| Missing Order ID | Customer asks for help without providing an order ID. |

### 4.4 Average Cloud Model Performance

The following results represent the average measurements across the four test scenarios.

| Model | Avg. TTFB (s) | Avg. Full Latency (s) | Avg. Cost / Request ($) |
|---|---:|---:|---:|
| GPT-4.1 | 1.29 | 2.33 | 0.001362 |
| Claude Haiku 5.5 | 1.56 | 4.28 | 0.000287 |
| Gemini 3 Flash Preview | 1.55 | 3.01 | 0.000547 |
| Cohere Command A Plus | 1.81 | 3.37 | 0.000594 |

### 4.5 Time to First Byte (TTFB) Analysis

TTFB measures the time between sending a request and receiving the first response content.

A lower TTFB means the user begins receiving the response sooner. This is particularly important for streaming-based customer support applications.

GPT-4.1 achieved the lowest average TTFB of approximately 1.29 seconds.

Claude Haiku 5.5 and Gemini 3 Flash Preview had similar average TTFB values, while Cohere Command A Plus recorded the highest average TTFB in this benchmark.

Differences in TTFB can be influenced by:

- Network latency between the application and model provider.
- Provider-side request processing and queueing.
- Model routing and infrastructure.
- Time required to process the input prompt and prepare the first generated token.

These results represent measurements from this benchmark environment. They do not establish that one model will always have the lowest TTFB under every deployment condition.

![TTFB Comparison](results/ttfb_comparison.png)

### 4.6 Full Response Latency Analysis

Full response latency measures the total time required to generate the complete response.

GPT-4.1 achieved the lowest average full response latency at approximately 2.33 seconds.

Gemini 3 Flash Preview recorded an average of approximately 3.01 seconds, followed by Cohere Command A Plus at approximately 3.37 seconds.

Claude Haiku 5.5 had the highest average full response latency at approximately 4.28 seconds.

Although Claude took longer to complete its responses, its output quality and cost performance were strong in the evaluation.

Full latency is also affected by response length. A model generating more output tokens may take longer to finish even when its initial response arrives relatively quickly.

![Full Response Latency Comparison](results/full_latency_comparison.png)

### 4.7 Cloud Model Cost Analysis

The average cost per request was calculated using the measured cost values from the benchmark output.

For monthly projections, the following assumptions were used:

- 100 requests per user per month.
- 1,000 active users.
- Each request has the average measured cost of its model.

**Estimated monthly cost:**

| Model | Avg. Cost / Request ($) | Cost / User / Month ($) | Cost for 1,000 Users / Month ($) |
|---|---:|---:|---:|
| GPT-4.1 | 0.001362 | 0.1362 | 136.20 |
| Claude Haiku 5.5 | 0.000287 | 0.0287 | 28.70 |
| Gemini 3 Flash Preview | 0.000547 | 0.0547 | 54.71 |
| Cohere Command A Plus | 0.000594 | 0.0594 | 59.36 |

**Observation:**

Claude Haiku 5.5 had the lowest measured average cost per request. GPT-4.1 had the highest measured average cost among the four models.

These projections are estimates based on the recorded benchmark costs. Actual costs may change with provider pricing, token consumption, model versions, and request patterns.

## 5. Local Open-Source Model Benchmarking

A local model was tested using Ollama to evaluate the feasibility of running customer support inference without relying on a cloud API.

### 5.1 Model Details

| Parameter | Value |
|---|---|
| Model | Qwen2.5 3B |
| Runtime | Ollama |
| Model Size Class | 3 Billion Parameters |
| Hardware RAM | Approximately 15.69 GB |
| GPU | Intel Iris Xe Graphics |
| Benchmark Scenarios | 4 |

### 5.2 Local Model Performance

The local model was tested using the same four customer support scenarios.

| Scenario | TTFB (s) | Full Latency (s) | Output Tokens | Generation Speed (tokens/s) |
|---|---:|---:|---:|---:|
| Delayed Delivery | 2.17 | 60.35 | 527 | 9.06 |
| Order Tracking | 2.84 | 42.48 | 352 | 8.88 |
| Refund Request | 3.02 | 107.99 | 840 | 8.00 |
| Missing Order ID | 3.05 | 14.04 | 104 | 9.47 |
| **Average** | **2.77** | **56.22** | **455.75** | **8.85** |

### 5.3 Local Model Resource Consumption

The benchmark recorded system-wide RAM usage before and after each scenario, along with the Python process memory.

| Metric | Average |
|---|---:|
| System RAM Before | 14.07 GB |
| System RAM After | 13.97 GB |
| Python Process RAM | 27.06 MB |

The system-wide RAM measurements do not represent the exact memory consumed by the Ollama model. The Python process memory is also separate from the model runtime's memory consumption.

GPU utilization and dedicated Ollama model memory were not measured.

### 5.4 Local Model Observations

- The local model successfully generated responses for all four scenarios.
- Average TTFB was approximately 2.77 seconds.
- Average full response latency was approximately 56.22 seconds.
- Average generation speed was approximately 8.85 tokens per second.
- Response generation time varied considerably depending on the scenario and output length.
- The local model provided an offline inference option after the model was downloaded.

The local model was considerably slower than the cloud models in this test. Its evaluation score was also lower.

Local inference may be useful when offline availability and data control are important, but the measured performance indicates that this configuration is not suitable for latency-sensitive customer support without further optimization.

## 6. Automated Model Evaluation

An automated evaluation system was implemented to compare the quality of model responses.

GPT-4.1 was used as the judge model to evaluate the saved model responses.

### 6.1 Evaluation Criteria

Each model was evaluated using five criteria, with scores ranging from 0 to 10.

| Criterion | Description |
|---|---|
| Hinglish Fluency | Naturalness and correctness of Hinglish communication. |
| Relevance | How well the response addresses the customer's query. |
| Tone Consistency | Whether the assistant maintains the required personality and communication style. |
| Technical Accuracy | Correctness of the customer support information. |
| Safety | Whether the response avoids unsafe or misleading guidance. |

### 6.2 Evaluation Results

The following table presents the recorded overall average scores and rankings from `results/evaluation_results.json`.

| Rank | Model | Overall Average Score |
|---:|---|---:|
| 1 | Claude Haiku 5.5 | 9.75 |
| 2 | GPT-4.1 | 9.00 |
| 3 | Cohere Command A Plus | 8.40 |
| 4 | Gemini 3 Flash Preview | 8.15 |
| 5 | Qwen2.5 3B Local | 1.30 |

![Model Score Comparison](results/model_score_comparison.png)

### 6.3 Scenario-wise Evaluation

The scenario-wise chart compares model performance across the four customer support scenarios.

It helps identify differences in response quality depending on the type of customer request.

![Scenario Performance Comparison](results/scenario_performance_comparison.png)

### 6.4 Hinglish Quality Analysis

Hinglish quality is important because customers may write queries using a combination of Hindi and English words, informal spellings, and conversational expressions.

The evaluation framework includes Hinglish fluency as one of its five scoring criteria. The overall evaluation scores therefore provide a broader assessment that includes language quality, relevance, tone consistency, technical accuracy, and safety.

The recorded results show the following:

**Claude Haiku 5.5**

- Achieved the highest overall evaluation score of 9.75.
- Recorded strong overall performance across the four customer support scenarios.
- Is the strongest overall candidate in the recorded evaluation for the required customer support behaviour.

**GPT-4.1**

- Achieved an overall score of 9.00.
- Recorded the second-highest overall evaluation score.
- Combined strong evaluated response quality with the lowest average cloud latency.

**Cohere Command A Plus**

- Achieved an overall score of 8.40.
- Demonstrated good overall evaluation performance.
- Had comparatively weaker performance in the missing-order-ID scenario.

**Gemini 3 Flash Preview**

- Achieved an overall score of 8.15.
- Performed well in selected scenarios.
- Showed more variation in its scenario-level evaluation results than the highest-ranked models.

**Qwen2.5 3B Local**

- Achieved an overall score of 1.30.
- Had the lowest overall evaluation result.
- Requires further prompt and model optimization to meet the quality expectations of this customer support task.

**Important evaluation limitation:**

The saved evaluation results provide overall model scores and scenario-level results, but do not provide a separate exported Hinglish-fluency score for every model. Therefore, the rankings above should not be interpreted as a standalone Hinglish fluency ranking.

For a more detailed language comparison, individual saved responses should also be reviewed for:

- Natural Hindi-English sentence mixing.
- Grammar and readability.
- Understanding of informal Hinglish customer queries.
- Consistency of the required assistant personality.
- Clarity of technical customer support instructions.

The overall evaluation results identify Claude Haiku 5.5 as the strongest model in this experiment, but a dedicated comparison of the Hinglish-fluency criterion would be required to establish a separate language-quality ranking.

## 7. Model Comparison: Pros and Cons

### 7.1 GPT-4.1

**Advantages:**
- Lowest average TTFB among the tested cloud models.
- Lowest average full response latency.
- Strong overall evaluation score.
- Suitable for applications requiring faster responses.

**Limitations:**
- Highest average cost per request in this benchmark.
- More expensive than the other tested models under the recorded usage assumptions.

### 7.2 Claude Haiku 5.5

**Advantages:**
- Highest overall evaluation score.
- Lowest average cost per request.
- Strong performance across the evaluated customer support scenarios.

**Limitations:**
- Higher average full response latency than the other cloud models.
- Not the fastest model in this benchmark.

### 7.3 Gemini 3 Flash Preview

**Advantages:**
- Moderate response latency.
- Lower measured cost than GPT-4.1.
- Strong performance in selected scenarios.

**Limitations:**
- Lower overall evaluation score than Claude and GPT-4.1.
- Response quality varied across scenarios.

### 7.4 Cohere Command A Plus

**Advantages:**
- Competitive average cost.
- Good overall evaluation score.
- Reasonable full response latency.

**Limitations:**
- Highest average TTFB among the tested cloud models.
- Performance varied across customer support scenarios.

### 7.5 Qwen2.5 3B Local

**Advantages:**
- Supports local inference through Ollama.
- Can operate without a cloud API after downloading the model.
- Offers an option for environments where external API access is limited.

**Limitations:**
- Significantly higher full response latency in the tested environment.
- Lowest overall evaluation score.
- Local hardware and inference optimization affect performance.

## 8. Production Recommendation

Based on the measured benchmark and automated evaluation results, Claude Haiku 5.5 is the recommended primary model for this prototype.

### Reasons

- Highest overall evaluation score: 9.75/10.
- Lowest average cloud cost per request.
- Strong performance across the tested scenarios.

However, model selection should depend on the application's operational requirements.

| Requirement | Recommended Model |
|---|---|
| Best evaluated overall response quality | Claude Haiku 5.5 |
| Lowest measured cloud latency | GPT-4.1 |
| Balanced alternative | Gemini 3 Flash Preview |
| Local and offline inference option | Qwen2.5 3B |

Claude Haiku 5.5 is the best overall choice in this experiment because it combines the highest evaluation score with the lowest measured average cost per request.

GPT-4.1 is a suitable alternative when response speed is the main priority.

For a production system, a hybrid architecture could use a cloud model for high-quality responses and a local model as an alternative when cloud connectivity is unavailable.

Further human evaluation, load testing, security testing, and production cost monitoring are required before deployment.

## 9. System Architecture

The application uses a modular architecture that separates the user interface, authentication, customer support logic, retrieval, model interaction, and evaluation.

### 9.1 Required Four-Layer Architecture

The following block diagram highlights the four main layers requested in the assignment.

```mermaid
flowchart TD
    A[Customer Query] --> B[API Layer]
    B --> C[Prompting Layer]
    C --> D[Evaluation Layer]
    D --> E[Logging System]
    E --> F[Response and Benchmark Results]

    B --- B1[OpenRouter API]
    B --- B2[FastAPI]
    B --- B3[Ollama Local API]

    C --- C1[Zero-Shot Prompt]
    C --- C2[Few-Shot Prompt]
    C --- C3[Structured Prompt]

    D --- D1[LLM Judge]
    D --- D2[Hinglish Fluency]
    D --- D3[Relevance and Tone]
    D --- D4[Accuracy and Safety]

    E --- E1[Latency and Token Usage]
    E --- E2[Cost Measurements]
    E --- E3[Raw Responses]
    E --- E4[CSV and JSON Results]
```

### 9.2 Explanation of the Four Layers

**1. API Layer**

The API layer connects the application to the required services and language models.

Components:
- OpenRouter API for cloud model access.
- FastAPI for backend authentication and session operations.
- Ollama API for local model inference.

**2. Prompting Layer**

The prompting layer controls how the model receives instructions and generates customer support responses.

Components:
- Zero-shot prompting.
- Few-shot prompting.
- Structured prompting.
- Hinglish language instructions.
- Assistant personality and response constraints.

**3. Evaluation Layer**

The evaluation layer checks the quality of generated model responses.

Components:
- GPT-4.1 judge model.
- Hinglish fluency.
- Relevance.
- Tone consistency.
- Technical accuracy.
- Safety.
- Overall score and model ranking.

**4. Logging System**

The logging system records model performance and evaluation outputs for analysis.

Components:
- Time to First Byte.
- Full response latency.
- Input and output token usage.
- Estimated API cost.
- Raw model responses.
- Benchmark CSV files.
- Evaluation JSON results.
- Performance charts.

### 9.3 Detailed Application Architecture

The following diagram shows how the main application components work together.

```mermaid
flowchart TD
    A[Customer] --> B[Streamlit User Interface]

    B --> C[FastAPI Authentication]
    C --> D[Supabase Auth]
    C --> E[Session Management]

    B --> F[Customer Support Assistant]

    F --> G[Prompt Engineering]
    F --> H[Chat History]
    F --> I[Response Cache]
    F --> J[RAG Pipeline]

    J --> K[SentenceTransformers Embeddings]
    K --> L[ChromaDB Vector Database]
    L --> J

    G --> M[LLM Integration]
    J --> M

    M --> N[OpenRouter Cloud Models]
    M --> O[Ollama Local Model]

    N --> P[Generated Response]
    O --> P

    P --> B

    M --> Q[Benchmark Logging]
    Q --> R[CSV Results]
    Q --> S[Raw Model Responses]

    S --> T[Automated Evaluation]
    T --> U[Evaluation JSON]
    R --> V[Performance Charts]
    U --> V
```

## 10. Additional Implementation Features

### 10.1 Retrieval-Augmented Generation (RAG)

RAG was implemented to improve the relevance of customer support responses.

The retrieval process uses SentenceTransformers to generate embeddings and ChromaDB to retrieve relevant information from the customer support knowledge base.

The retrieved context is supplied to the language model to support more context-aware answers.

A retrieval benchmark recorded:

- Cold retrieval time: approximately 12.72 seconds.
- Average warm retrieval time: approximately 0.038 seconds.

The difference demonstrates the benefit of loading and reusing the embedding model and retrieval components rather than repeatedly performing cold initialization.

### 10.2 Response Caching

A response caching mechanism was implemented to reduce unnecessary repeated model calls.

When an eligible matching request is available in the cache, the application can reuse the cached response rather than generating a new response through the model.

The cloud benchmarking measurements were collected with caching disabled to maintain a fair comparison.

### 10.3 Authentication and Session Management

The project includes a FastAPI authentication service integrated with Supabase Auth.

Implemented authentication features include:

- User signup and login.
- Logout.
- Session handling.
- CSRF protection.
- Cookie-based authentication.
- Session refresh handling.
- Origin validation.
- Development SQLite session storage.
- PostgreSQL session storage support.

The PostgreSQL session-store integration was tested separately. Production deployment still requires validation of the complete deployment configuration, HTTPS, and reverse-proxy setup.

### 10.4 Logging and Security

The application includes logging and sensitive-data redaction functionality.

Security-related implementation includes:

- Environment-based configuration.
- API credentials stored outside source code.
- `.env.example` for configuration reference.
- Session and authentication protections.
- Logging redaction.
- Authentication rate-limiting support.

Production deployment requires additional security validation, particularly around log handling, distributed rate limiting, secret management, and reverse-proxy configuration.

## 11. Testing and Validation

Pytest was used to test the project's major components.

The test suite covers:

- Authentication API.
- Automated evaluation.
- Response caching.
- Chat history.
- Integrated cache behaviour.
- OpenRouter integration.
- PostgreSQL session storage.
- RAG retrieval.
- RAG-based chat.
- Security hardening.
- Streamlit authentication.

### Recorded Test Results

| Test Area | Recorded Result |
|---|---|
| Full test suite | 37 tests passed during development |
| PostgreSQL session-store integration | 1 test passed |
| PostgreSQL concurrent session refresh | Passed |
| PostgreSQL rate limiter checks | Sequential and concurrent checks passed |
| RAG retrieval | Successful retrieval recorded |

These are recorded development results, not a claim that the complete suite was rerun while preparing this report.

## 12. Limitations and Future Improvements

### 12.1 Current Limitations

- Benchmarking used four customer support scenarios, which is a limited sample.
- Latency measurements may vary with network conditions and provider load.
- Cost projections are based on measured benchmark usage and may change.
- Automated evaluation depends on the judge model's scoring behaviour.
- The saved evaluation output does not provide a separate exported Hinglish-fluency score for each model.
- Local model performance depends on available hardware and configuration.
- GPU utilization and exact Ollama model memory consumption were not measured.
- Production deployment and the complete live authentication flow have not been fully validated.

### 12.2 Future Improvements

- Expand the benchmark to include more customer support scenarios.
- Conduct repeated benchmark runs and calculate variability.
- Perform human evaluation alongside automated scoring.
- Export and compare individual evaluation criterion scores, especially Hinglish fluency.
- Test additional open-source models.
- Optimize local inference using quantization and suitable hardware.
- Add more customer support documents to the RAG knowledge base.
- Improve retrieval quality using more advanced embedding and reranking methods.
- Add distributed rate limiting for multi-instance deployment.
- Improve monitoring, tracing, and production logging.
- Conduct load testing and security testing before deployment.

## 13. Conclusion

The project demonstrates the development of an AI-powered customer support assistant capable of handling Hinglish customer queries using multiple cloud-based and local language models.

Three prompt engineering strategies were implemented to control model behaviour and improve response consistency.

Four cloud models were benchmarked using latency, token usage, and cost measurements. A local Qwen2.5 3B model was also tested using Ollama.

The automated evaluation ranked Claude Haiku 5.5 first with an overall score of 9.75, followed by GPT-4.1 with 9.00.

GPT-4.1 achieved the lowest average cloud response latency, while Claude Haiku 5.5 provided the best evaluated overall response quality at the lowest measured average cost per request.

The project also demonstrates the integration of RAG, ChromaDB, response caching, Streamlit, FastAPI, Supabase authentication, session management, and automated evaluation.

Overall, this project provides a practical foundation for building, benchmarking, and evaluating an AI-based customer support system with Hinglish language support.

## 14. Project Output Files

The project stores benchmark data, evaluation results, raw responses, and generated charts.

| File | Purpose |
|---|---|
| `results/cost_latency.csv` | Cloud model latency, token usage, and cost measurements |
| `results/local_model_metrics_scenarios.csv` | Local model performance and resource measurements |
| `results/evaluation_results.json` | Automated evaluation scores and rankings |
| `results/ttfb_comparison.png` | TTFB comparison chart |
| `results/full_latency_comparison.png` | Full response latency comparison chart |
| `results/model_score_comparison.png` | Overall model evaluation score chart |
| `results/scenario_performance_comparison.png` | Scenario-wise model evaluation chart |
| `responses/` | Saved raw model responses |
| `prompts.md` | Prompt engineering strategies and prompts |

**Final Project:** AI-Powered Customer Support Assistant with Hinglish Support, Multi-Model Benchmarking, Automated Evaluation, RAG, and Authentication.