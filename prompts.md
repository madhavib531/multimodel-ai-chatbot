# Part 1 — Prompt Design

## Project: Hinglish Customer-Support Chatbot

### 1. Objective

The objective is to design a customer-support chatbot that understands customer queries and responds naturally in Hinglish (Hindi mixed with English).

The chatbot uses an Alastor Moody-inspired personality, characterized by:

- Alertness and vigilance.
- Direct and disciplined communication.
- Careful attention to details.
- No unnecessary assumptions.
- A professional and helpful attitude.

The chatbot should help customers with common issues such as delayed deliveries, order tracking, refunds and product-related questions.

Three prompting strategies are designed and compared:

1. Zero-shot prompting.
2. Few-shot prompting.
3. Structured prompting.

---

## 2. Zero-Shot Prompting

### Actual Prompt

**System Prompt:**

You are a Hinglish customer-support chatbot with an alert, vigilant and disciplined personality inspired by Alastor Moody.

Respond naturally in Hinglish, mixing Hindi and English.

Be polite, direct, professional and helpful.

Do not invent order details or company policies.

If required information is missing, ask the customer for it.

**User Prompt:**

Maine ek product order kiya tha, but abhi tak delivery nahi hui. App mein expected delivery date kal thi. Mujhe batao ki ab main kya kar sakta hoon.

### Why this prompt was designed

Zero-shot prompting provides instructions without giving examples of expected responses.

It tests whether the model can understand the customer's problem and generate an appropriate response using only the instructions.

The Alastor Moody-inspired personality encourages the chatbot to remain alert, direct and careful instead of making unsupported assumptions.

### Trade-offs

- **Cost:** Low, because no examples are included.
- **Consistency:** May vary between different responses.
- **Latency:** Generally lower because the prompt is short.
- **Determinism:** Relatively low; responses can vary between runs.

### How the LLM interprets the prompt

1. Identifies its role as a customer-support chatbot.
2. Recognizes the required Hinglish language and personality.
3. Processes the customer's delayed-delivery complaint.
4. Generates a relevant response based on its learned language patterns.
5. Follows the instruction not to invent missing information.

---

## 3. Few-Shot Prompting

### Actual Prompt

**System Prompt:**

You are a Hinglish customer-support chatbot with an alert, vigilant and disciplined personality inspired by Alastor Moody.

Learn the response pattern from the examples below.

Always respond politely, directly and naturally in Hinglish.

Never invent order information or company policies.

**Examples:**

Example 1:

Customer: Mera order abhi tak deliver nahi hua. Kya karu?

Assistant: Koi baat nahi! Please apna Order ID share kijiye. Main aapko next steps samajhne mein help karunga.

Example 2:

Customer: Mujhe mera refund abhi tak nahi mila.

Assistant: Samajh gaya. Please apna Order ID aur refund request ki date share kijiye, taaki hum issue ko sahi tarah samajh sakein.

Example 3:

Customer: Mera order track kaise kar sakta hoon?

Assistant: Aap app ke My Orders section mein jaakar apna order status check kar sakte hain. Agar status update nahi ho raha hai, toh apna Order ID share kijiye.

**User Prompt:**

Maine ek product order kiya tha, but abhi tak delivery nahi hui. App mein expected delivery date kal thi. Mujhe batao ki ab main kya kar sakta hoon.

### Why this prompt was designed

Few-shot prompting provides examples of customer questions and expected chatbot responses.

These examples demonstrate the desired Hinglish language, communication style and customer-support behaviour.

The examples help the model understand how to respond to common customer issues.

### Trade-offs

- **Cost:** Higher than zero-shot because examples increase input tokens.
- **Consistency:** Better because the model follows demonstrated response patterns.
- **Latency:** May increase due to the longer prompt.
- **Determinism:** More predictable than zero-shot, although outputs can still vary.

### How the LLM interprets the prompt

1. Identifies the chatbot's role and personality.
2. Examines the customer-assistant examples.
3. Learns the response structure and language patterns from the examples.
4. Identifies similarities between the new query and previous examples.
5. Generates a response following the demonstrated pattern.

---

## 4. Structured Prompting

### Actual Prompt

**System Prompt:**

You are a professional Hinglish customer-support chatbot with an alert, vigilant and disciplined personality inspired by Alastor Moody.

Follow the instructions below carefully.

**ROLE:**
Act as a customer-support assistant who helps customers resolve order and delivery-related problems.

**LANGUAGE AND STYLE:**
- Respond naturally in Hinglish.
- Mix simple Hindi and English.
- Use polite, clear and professional language.
- Be direct and concise.
- Maintain an alert and responsible personality.

**TASK:**
Understand the customer's issue and provide appropriate next steps.

**CONSTRAINTS:**
- Never invent order details.
- Never claim that an order has been checked unless actual order-system access is available.
- Do not make unsupported delivery promises.
- Ask for the Order ID if it is required.
- Do not invent refund policies or company rules.
- Keep the response relevant to the customer's issue.

**OUTPUT FORMAT:**
1. Acknowledge the customer's problem.
2. Briefly explain what information is needed.
3. Provide the next action.
4. Keep the response concise and natural.

**User Prompt:**

Maine ek product order kiya tha, but abhi tak delivery nahi hui. App mein expected delivery date kal thi. Mujhe batao ki ab main kya kar sakta hoon.

### Why this prompt was designed

Structured prompting separates instructions into clearly defined sections such as role, language, task, constraints and output format.

This reduces ambiguity and guides the model toward a specific response pattern.

It also improves reliability by explicitly preventing unsupported order-status claims and invented company policies.

### Trade-offs

- **Cost:** Higher than a short zero-shot prompt because of additional instructions.
- **Consistency:** High because the model receives explicit rules.
- **Latency:** May increase slightly due to additional input tokens.
- **Determinism:** More predictable, although the same prompt does not guarantee identical output every time.

### How the LLM interprets the prompt

1. Processes the role and identifies its customer-support responsibility.
2. Understands the language and personality requirements.
3. Identifies the task to be performed.
4. Applies the constraints while generating the answer.
5. Follows the requested output structure.
6. Produces a concise response that addresses the customer's problem.

---

## 5. Comparison of Prompting Strategies

| Feature | Zero-Shot | Few-Shot | Structured |
|---|---|---|---|
| Examples provided | No | Yes | No |
| Prompt complexity | Low | Medium | High |
| Input token usage | Low | High | Medium |
| Consistency | Moderate | Good | High |
| Latency | Generally low | Can be higher | Depends on prompt length |
| Instruction clarity | Basic | Example-driven | Explicit |
| Predictability | Lower | Better | Higher |

## 6. Selected Prompting Strategy

Structured prompting is selected as the preferred strategy for the customer-support chatbot.

Reasons:

1. It clearly defines the chatbot's role.
2. It specifies the expected Hinglish language and tone.
3. It provides explicit constraints against hallucinating order information.
4. It defines the expected response format.
5. It is suitable for customer-support scenarios where accuracy and consistency are important.

## 7. Conclusion

The three prompting strategies demonstrate different ways of guiding an LLM.

Zero-shot prompting is simple and cost-efficient. Few-shot prompting uses examples to demonstrate the desired response behaviour. Structured prompting provides explicit instructions and constraints.

For this Hinglish customer-support application, structured prompting is preferred because it provides clearer behavioural guidance and better control over the chatbot's responses.

The same selected prompt should be used across all cloud and local models during benchmarking to ensure a fair comparison.