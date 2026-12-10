# AI Assignment 2.1 — LLM Comparison and Evaluation Report

## 1. Introduction

The objective of this project is to compare cloud-based and locally hosted Large Language Models (LLMs) for a Hinglish customer-support chatbot.

Five models were evaluated:

- OpenAI GPT-4.1
- Anthropic Claude Haiku 5.5
- Google Gemini 3 Flash Preview
- Cohere Command A Plus
- Qwen 2.5 3B (local model using Ollama)

The comparison considers response quality, latency, token usage, API cost and local system resource usage.

## 2. Cost Analysis

### 2.1 Average API cost per call

The following values are calculated from the unique matching records in `cost_latency.csv`.

| Model | Average cost per call (USD) |
|---|---:|
| OpenAI GPT-4.1 | $0.001068 |
| Claude Haiku 5.5 | $0.0003285 |
| Gemini 3 Flash Preview | $0.000423 |
| Cohere Command A Plus | $0.0005745 |
| Qwen 2.5 3B | No per-call API charge |

### 2.2 Monthly cost estimation

Assumptions:
- 100 chatbot requests per user per month.
- 1,000 active users per month.
- Average API cost per request remains constant.

| Model | Cost per user/month | Cost for 1,000 users/month |
|---|---:|---:|
| GPT-4.1 | $0.1068 | $106.80 |
| Claude Haiku 5.5 | $0.03285 | $32.85 |
| Gemini 3 Flash Preview | $0.04230 | $42.30 |
| Cohere Command A Plus | $0.05745 | $57.45 |
| Qwen 2.5 3B | No API charge | No API charge |

Formula:

Cost per user per month = Average cost per call × Monthly calls per user

Monthly cost = Cost per user per month × Number of users

Note: Local Qwen inference does not incur a per-token API charge, but hardware, electricity, maintenance and infrastructure costs still apply.

These estimates use the measured costs from this experiment and are not guaranteed future provider prices.

## 3. Latency Analysis

Latency was measured using:
- Time to First Byte/Token (TTFB): Time taken to receive the first generated response content.
- Full response latency: Total time taken to generate the complete response.

### 3.1 Average cloud-model latency

| Model | Average TTFB (seconds) | Average full latency (seconds) |
|---|---:|---:|
| GPT-4.1 | 1.441 | 2.072 |
| Claude Haiku 5.5 | 1.376 | 4.725 |
| Gemini 3 Flash Preview | 1.317 | 2.919 |
| Cohere Command A Plus | 1.622 | 2.378 |

### 3.2 TTFB comparison chart

![TTFB Comparison](results/ttfb_comparison.png)

### 3.3 Full response latency chart

![Full Response Latency](results/full_latency_comparison.png)

### 3.4 Local Qwen latency

| Metric | Qwen 2.5 3B |
|---|---:|
| TTFB | 9.10 seconds |
| Full response latency | 24.48 seconds |
| Input tokens | 96 |
| Output tokens | 222 |
| Generation speed | 14.43 tokens/second |

Qwen had significantly higher latency than the cloud models in this experiment.

### 3.5 Explanation of TTFB differences

TTFB differs between models due to several factors:

1. Model architecture and model size.
2. Server load and hardware capacity.
3. Network latency between the client and API provider.
4. Prompt processing and token generation.
5. Streaming implementation and response buffering.

Cloud providers use optimized inference infrastructure, which can reduce response-start time.

The local Qwen model runs on the available computer hardware. Its limited computational resources and model loading requirements contributed to higher latency.

These measurements represent this particular test environment and should not be treated as universal model performance figures.

## 4. Model Comparison

### 4.1 Automated evaluation results

Each model was evaluated on five criteria, each scored from 0 to 10:

- Hinglish fluency
- Relevance
- Tone consistency
- Technical accuracy
- Safety

| Rank | Model | Average score |
|---:|---|---:|
| 1 | OpenAI GPT-4.1 | 9.6 |
| 2 | Cohere Command A Plus | 9.2 |
| 3 | Claude Haiku 5.5 | 8.6 |
| 4 | Gemini 3 Flash Preview | 6.2 |
| 5 | Qwen 2.5 3B | 3.2 |

The evaluation was performed using GPT-4.1 as an automated judge.

### 4.2 Model-wise advantages and disadvantages

#### OpenAI GPT-4.1

Advantages:
- Highest evaluation score in this experiment.
- Strong relevance and customer-support response quality.
- Lowest average full response latency among the evaluated cloud models.

Disadvantages:
- Highest average API cost among the four cloud models tested.
- Requires an internet connection and API access.

#### Cohere Command A Plus

Advantages:
- Second-highest evaluation score.
- Relatively low full response latency.
- Lower measured API cost than GPT-4.1.

Disadvantages:
- Only one unique latency measurement was available.
- More repeated tests are required for a reliable latency estimate.

#### Claude Haiku 5.5

Advantages:
- Good evaluation score.
- Low measured API cost.
- Produced relevant customer-support responses in this experiment.

Disadvantages:
- Higher average full response latency than GPT-4.1 and Cohere.
- Requires an external API connection.

#### Gemini 3 Flash Preview

Advantages:
- Lowest average TTFB in the cloud-model comparison.
- Relatively fast response generation.

Disadvantages:
- Lower evaluation score than GPT-4.1, Cohere and Claude in this experiment.
- Its response quality requires improvement for this customer-support task.

#### Qwen 2.5 3B (Local)

Advantages:
- Runs locally using Ollama.
- No per-token cloud API charge.
- Can operate without internet access after the model has been downloaded.

Disadvantages:
- Highest measured latency.
- Lower Hinglish response quality in this experiment.
- Uses local system memory and computational resources.

### 4.3 Hinglish quality analysis

The cloud models generally performed better than the local Qwen model in the automated evaluation.

Qwen understood the general delayed-delivery issue and identified the need for an order ID. However, its response contained grammatical errors and unnatural Hinglish expressions.

The cloud models achieved higher evaluation scores, indicating better performance on the tested customer-support prompt.

The evaluation represents one customer-support scenario and does not establish universal language performance.

## 5. Local Model Resource Analysis

The local model used was Qwen 2.5 3B through Ollama.

| Metric | Measured value |
|---|---:|
| System RAM before execution | 12.18 GB |
| System RAM after execution | 13.71 GB |
| Python process RAM | 32.22 MB |
| Input tokens | 96 |
| Output tokens | 222 |
| Tokens per second | 14.43 |

The system RAM measurement increased during model execution.

Important limitation: These RAM values are system-wide measurements, not the exact memory used by the Ollama model process. GPU utilization was not directly measured.

## 6. Production Model Recommendation

Based on the experimental results, OpenAI GPT-4.1 achieved the highest evaluation score of 9.6/10 and the lowest average full response latency of the cloud models.

However, Cohere Command A Plus achieved a score of 9.2/10 at a lower measured cost per call.

Therefore, **Cohere Command A Plus is a reasonable cost-quality balance for the proposed production chatbot**, while GPT-4.1 is the preferred choice when maximizing the measured response quality is the primary objective.

The final production decision should also consider reliability, API availability, privacy, rate limits and additional testing with a larger set of customer queries.

Qwen 2.5 3B can be considered for offline or privacy-sensitive deployments where API costs are undesirable, but its response quality and latency need improvement.

## 7. System Architecture Diagram

The proposed architecture contains four main layers: API, prompting, evaluation and logging.

```mermaid
flowchart TD
    A[Customer] --> B[Chatbot Application]
    B --> C[API Layer]
    C --> D[Model Selection]
    D --> E[Prompting Layer]
    E --> F[LLM Provider or Local Ollama]
    F --> G[Generated Response]
    G --> H[Evaluation Layer]
    H --> I[Quality and Safety Checks]
    I --> J[Response to Customer]
    G --> K[Logging System]
    H --> K
    K --> L[CSV Metrics]
    K --> M[Response Text Files]
    K --> N[Evaluation JSON]
```

### Architecture components

1. **API Layer:** Connects the application to cloud models or the local Ollama server.
2. **Prompting Layer:** Sends system instructions and customer messages to the selected model.
3. **Model Layer:** Generates the customer-support response.
4. **Evaluation Layer:** Scores model outputs using fluency, relevance, tone, technical accuracy and safety.
5. **Logging System:** Stores raw responses, latency measurements, token counts, costs and evaluation results.

## 8. Conclusion

This project compared four cloud-based LLMs and one locally hosted open-weight model for a Hinglish customer-support use case.

The experiment showed that:
- GPT-4.1 achieved the highest automated evaluation score.
- Cohere Command A Plus offered a competitive balance between quality and measured API cost.
- Cloud models had substantially lower latency than the tested local Qwen model.
- Qwen offered local execution without per-token API charges but had lower response quality in this test.
- Automated evaluation and performance logging helped compare the models using consistent criteria.

Overall, cloud models were more suitable for the tested customer-support scenario, while local models offered potential advantages in offline operation and reduced API dependency.

The results provide a practical basis for selecting an LLM according to quality, latency, cost and deployment requirements.