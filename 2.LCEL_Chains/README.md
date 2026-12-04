# Modular GenAI & RAG Pipelines with LangChain (LCEL)

This repository contains practical, modular implementations of **LangChain Expression Language (LCEL)** workflows—moving from structured prompt engineering to fault-tolerant JSON extraction, dynamic query routing, parallel execution, and grounded Retrieval-Augmented Generation (RAG).

Instead of relying on legacy chain abstractions, every workflow here is built using composable LCEL runnables (`|`) designed to handle real-world LLM edge cases like malformed outputs, latency bottlenecks, and hallucinations.

---

## What's Inside & How It Works

### 1. Prompt Engineering & Role Separation
* **Parameterized Prompts (`PromptTemplate`):** Separated static system instructions from dynamic user inputs so prompts stay reusable across different queries.
* **Structured Chat Messages (`ChatPromptTemplate`):** Used explicit `SystemMessage`, `HumanMessage`, and `AIMessage` roles for few-shot conditioning and cleaner multi-turn context management.

### 2. Type-Safe Structured Outputs & Error Handling
* **Schema Enforcement:** Used `PydanticOutputParser` with custom **Pydantic v2** models (`answer`, `confidence`, `source`) and boundary checks (`0.0 <= confidence <= 1.0`) to turn raw LLM text into predictable Python objects.
* **Graceful Degradation:** Wrapped the extraction chain with `.with_retry()` (up to 3 attempts) and `.with_fallbacks()` using `RunnableLambda`. If the model returns malformed JSON or out-of-range confidence scores, the pipeline returns a safe default object instead of crashing.

### 3. Dynamic Routing & Parallel Execution
* **Intent-Based Routing (`RunnableBranch`):** Built a lightweight classifier that checks whether a user query is *factual* or *general*. Factual queries are routed to a vector retriever, while general queries go straight to the LLM—saving unnecessary retrieval overhead.
* **Concurrent Processing (`RunnableParallel`):** Executed three independent chains simultaneously on a single input to return a detailed answer, a 1-sentence TL;DR summary, and 3 follow-up questions in one pass.

### 4. Grounded RAG Pipeline
* **Hybrid Cloud + Local Stack:** Combined **Google Gemini (`gemini-3.5-flash-lite`)** for generation with local **Ollama (`nomic-embed-text`)** embeddings and **FAISS** for fast vector similarity search.
* **Hallucination Guardrail:** Tested the retriever against out-of-domain queries (e.g., *"What is the capital of France?"* when the knowledge base only covers LCEL) to verify that the system strictly answers from context rather than guessing.

---

## Tech Stack
* **Framework:** LangChain (`langchain-core`, `langchain-community`), LCEL
* **LLM:** Google Gemini (`gemini-3.5-flash-lite`)
* **Embeddings:** Ollama (`nomic-embed-text`)
* **Vector Stores:** FAISS, InMemoryVectorStore
* **Validation:** Pydantic v2

---

## Running Locally

1. **Install the required packages:**
   ```bash
   pip install langchain-core langchain-community langchain-google-genai langchain-ollama faiss-cpu pydantic
   ```

2. **Start Ollama and pull the embedding model:**
   ```bash
   ollama pull nomic-embed-text
   ```

3. **Set your Gemini API key:**
   ```bash
   export GOOGLE_API_KEY="your-api-key"
   ```
