# Agentic RAG — Career Point University (CPU) AI Assistant

An engineering-focused, production-deployed **Retrieval-Augmented Generation (RAG)** system built for **Career Point University (CPU), Kota, Rajasthan**.

Rather than treating RAG as a simple vector-lookup script or an unconstrained multi-tool agent loop, this repository is structured around **deterministic LangGraph orchestration**, **two-stage retrieval with reranking**, **pre-retrieval security guardrails**, **Postgres-backed conversational state**, and **isolated component-level evaluation** using DeepEval and LangSmith.

---

## Why This Architecture? (Design Rationale)

### 1. Deterministic LangGraph State Machine Over Unconstrained Agent Loops
In production university counselling, an open-ended ReAct/tool-calling agent adds unnecessary LLM round-trips, unpredictable latency, and higher token costs for queries that almost always follow the same safe reasoning path.

Instead, [`src/graph.py`](src/graph.py) compiles an explicit `StateGraph(AgentState)` with a strict execution flow:

```text
START ──▶ Guardrails ──(check == True)──▶ Retrieval ──▶ Reranking ──▶ Generation ──▶ END
               │
         (check == False)
               ▼
              END (Immediate Safe Refusal)
```

- **Why Guardrails run *before* Retrieval:** Out-of-scope requests (coding, travel planning, financial advice) and prompt-injection/jailbreak attempts are stopped at the entry node using structured output (`check: bool, answer: str`). Short-circuiting in [`main.py`](main.py) avoids paying embedding, Qdrant vector search, Cohere reranking, and generation latency on invalid traffic, and prevents untrusted instructions from mixing with retrieved context.
- **Persistent Multi-Turn Memory:** The compiled graph uses `AsyncPostgresSaver` (`DATABASE_URL_POOLED`) keyed by `thread_id`. Combined with the `add_messages` reducer in [`src/state.py`](src/state.py), follow-up questions like *"What are its fees?"* resolve naturally from conversation history without re-asking the user.

---

### 2. Deep Dive: Two-Stage Retrieval & Reranker Engineering

Single-stage dense retrieval (bi-encoders) compresses an entire chunk into one embedding vector. While fast for approximate nearest-neighbor search over a corpus, **bi-encoders struggle with fine-grained query-document interaction**—especially on scraped web pages where navigation menus, FAQ headings, and promotional banners share high lexical/semantic overlap with user queries.

To solve this, the pipeline separates **candidate recall** from **ranking precision**:

1. **Stage 1 — Dense Bi-Encoder Retrieval (High Recall):**
   - Uses `jina-embeddings-v4` (2048-dimensional vectors) via [`src/llm_gateway.py`](src/llm_gateway.py) against a Qdrant Cloud collection (`"CPU RAG"`).
   - Fetches a broader candidate pool (`top_k=6` in production, `top_k=8` in retrieval benchmarks) so the true answer chunk is not lost just outside top-3 cosine similarity.
2. **Stage 2 — Reranking (High Precision):**
   - Jointly scores each `(query, document)` pair and prunes the candidate list down to `rerank_top_k=3` in production ([`src/config/hyper_para.py`](src/config/hyper_para.py)).
   - Feeding only the top 3 reranked chunks into the generator reduces prompt tokens, lowers generation latency, and removes noisy distractor chunks that otherwise confuse the LLM or trigger hallucinations.

#### Why We Migrated from a Local Cross-Encoder to Cohere Rerank API
The reranker in [`src/Reranker/Reranker_code.py`](src/Reranker/Reranker_code.py) went through two deliberate iterations:

- **Iteration 1 — Local HuggingFace Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2` / `BAAI/bge-reranker-base`):**
  Implemented with PyTorch `AutoModelForSequenceClassification` running on CPU (`torch.inference_mode()`, batch size 8, `max_length=256`). While effective in offline tests, running transformer cross-encoders on CPU added noticeable request latency, and bundling `torch`, `transformers`, and `sentence-transformers` bloated the Docker image, making cloud deployment slow and fragile.
- **Iteration 2 — Managed Reranker API (`cohere` `rerank-v5.0-pro`):**
  Replaced the local PyTorch model with Cohere's rerank endpoint while preserving the exact `Reranker_model.rerank(query, documents, top_n)` interface (and returning original LangChain `Document` objects via `result.index`). This stripped heavy ML runtimes from [`pyproject.toml`](pyproject.toml), kept [`Dockerfile`](Dockerfile) lean on `python:3.13-slim`, and significantly cut container size and inference latency.

*(Similarly, embeddings moved from local `BAAI/bge-base-en-v1.5` to `jina-embeddings-v4` API for lightweight deployment and higher-dimensional representation.)*

#### Production vs. Experiment Hyperparameter Split
[`src/config/hyper_para.py`](src/config/hyper_para.py) explicitly decouples deployment parameters from evaluation parameters:
- **`production`:** `top_k=6`, `rerank_top_k=3`, `chunk_size=250`, `chunk_overlap=50` — optimized for concise context, low latency, and minimal token waste.
- **`experiment`:** `top_k=6`, `rerank_top_k=6` (and `8 -> 4` in retrieval evals) — keeps more candidates visible when diagnosing ranking failures.

---

### 3. Data Ingestion & Chunking Trade-offs

University homepages scraped via `WebBaseLoader` ([`Data/data_scrab.py`](Data/data_scrab.py)) pack heterogeneous content tightly together (header links, accreditation badges, placement numbers, research summaries, FAQs, and footer contacts in [`Data/raw/cpur_data.txt`](Data/raw/cpur_data.txt)).

[`src/dataInjection/data_injection.py`](src/dataInjection/data_injection.py) implements two strategies:
- `chunking_semantic` (`SemanticChunker` with Jina embeddings and percentile breakpoint thresholding).
- `chunking_Recursive_text_split` (`RecursiveCharacterTextSplitter`, tuned down from `800 / 100` to `chunk_size=250, chunk_overlap=50`).

**Why `250 / 50` recursive splitting is active in `vector_db()`:** Larger chunks (`800` chars) merged unrelated sections (e.g., campus clubs + placement stats + FAQ headings) into a single vector, diluting embedding specificity and hurting contextual precision. Tight `250`-character chunks with `50`-character overlap isolate individual facts so the reranker can cleanly promote the exact passage needed.

---

### 4. Grounded Counsellor Prompting Without Sales Pressure

[`src/genrator/genrator.py`](src/genrator/genrator.py) defines a structured 12-section system prompt designed specifically for prospective-student conversations:
- **Strict Factual Grounding:** University facts (courses, fees, placements, approvals, dates) may only come from `<CONTEXT>`. When information is absent, the model falls back to a fixed, honest admission-office referral rather than guessing.
- **No Pipeline Leakage:** Never exposes internal phrasing like *"According to the retrieved document..."* and adapts to **Hinglish** when the student writes in Hinglish.
- **Natural Lead Discovery (Non-Pushy):** Gradually learns student context (name, course, specialization, qualification, city, admission session, optional contact) by asking **at most one** contextual follow-up question—and never sacrifices answer quality or fabricates lead submission.

---

### 5. Evaluation Engineering & How Eval Scores Were Diagnosed and Improved

A core focus of this repository is **separating retrieval failures from generation failures** and tracking real score regressions instead of guessing.

#### Three-Layer Evaluation Suite (`Eval/`)
| Layer | Script | Metrics Used | Why It Exists |
| :--- | :--- | :--- | :--- |
| **Retriever + Reranker** | [`Eval/qaulity_eval/reterival_eval.py`](Eval/qaulity_eval/reterival_eval.py) | `ContextualRecallMetric`, `ContextualPrecisionMetric` | Measures whether the needed facts are retrieved *and* ranked above noise chunks. |
| **Generator (Isolated)** | [`Eval/qaulity_eval/eval_generator.py`](Eval/qaulity_eval/eval_generator.py) | `FaithfulnessMetric`, `AnswerRelevancyMetric` | Passes golden `expected_retrieval_output` as oracle context so generator hallucinations are measured independently of retriever misses. |
| **End-to-End & Rubrics** | [`Eval/qaulity_eval/eval_rag_pipeline.py`](Eval/qaulity_eval/eval_rag_pipeline.py), [`Eval/correctnes.py`](Eval/correctnes.py), [`Eval/completness.py`](Eval/completness.py), [`Eval/scope.py`](Eval/scope.py) | RAG Triad + custom `GEval` (`1–10` rubrics) | Evaluates full answers for factual correctness, sub-question completeness, and out-of-scope / jailbreak handling. |

- **Rate-Limit Engineering for LLM-as-a-Judge:** Evaluating with DeepEval over free-tier Groq limits initially failed under concurrent requests. [`src/llm_gateway.py`](src/llm_gateway.py) introduces two judge wrappers (`GroqJudge` on `GROQ_API_KEY1` and `GroqJudge2` on `GROQ_API_KEY2`, spanning `llama-3.3-70b-versatile` and `openai/gpt-oss-120b`) paired with `AsyncConfig(max_concurrent=1, throttle_value=100)` so metrics alternate keys without hitting rate-limit errors.
- **Online Golden Datasets:** [`Eval/eval_common.py`](Eval/eval_common.py) pulls versioned datasets directly from LangSmith (`cpu_homepage_golden_dataset`, `CPU_RAG_Scope_Evaluation_15_Questions`) rather than drifting local files.

#### Observed Eval Score Progression & Root-Cause Fixes (`eval_results/`)
The JSON artifacts in [`eval_results/`](eval_results) capture the exact progression across iterations:

1. **Initial Cross-Encoder Benchmark (`test_run_20261018_181835.json`, 14 cases):**
   - **Contextual Recall:** `0.9643` (14/14 passed) | **Contextual Precision:** `0.9430` (13/14 passed)
   - Showed that two-stage retrieval + cross-encoder reranking worked strongly on clean, structured text.
2. **Domain Shift to Scraped CPU Website (`test_run_20261110_234713.json` → `retrieval_20261114_154404.json`):**
   - When switching to the scraped `cpur.in` corpus, scores dropped sharply:
     - `test_run_20261110_234713.json` (30 cases): Recall `0.7111`, Precision `0.6433`
     - `test_run_20261112_154737.json` (13 cases): Recall `0.6667`, Precision `0.5769`
     - `retrieval_20261114_154404.json` (15 cases): **Recall `0.6889` (9/15)**, **Precision `0.5870` (6/15)**
   - **Why the score dropped:** Inspecting the per-case DeepEval verdicts in [`eval_results/retrieval_20261114_154404.json`](eval_results/retrieval_20261114_154404.json) revealed two causes:
     1. **Boilerplate Rank Inversion:** Generic FAQ headings (`"What programs does Career Point University offer?"`) and promo blurbs (`"AI-First University"`) ranked at positions 1–2 ahead of the actual factual chunks at positions 3–4, slashing Contextual Precision to `0.25–0.42`.
     2. **Unanswerable Golden Expectations:** Questions like PCB-to-B.Tech eligibility and detailed scholarship conditions expected facts not present in the homepage scrape (`0.0–0.33` recall).
3. **Post-Alignment & Reranker Tuning (`retrieval_20261114_173301.json`, 20 cases, `retrieval_top_k=8` → `top_k=4`):**
   - After curating the LangSmith golden dataset to match verifiable corpus ground truth and tightening retrieval-to-rerank narrowing (`8 → 4`):
     - **Contextual Recall improved from `0.6889` → `0.8700` (17/20 passed)**
     - **Contextual Precision improved from `0.5870` → `0.6458` (11/20 passed)**
   - **Remaining Known Gaps (from [`eval_results/retrieval_20261114_173301.json`](eval_results/retrieval_20261114_173301.json)):** Two queries (`CPU_002` on AI-First academic focus and `CPU_005` on explicit accreditation badges) still scored `0.0` when relevant chunks fell outside the top-4 reranked cut, and navigation/promo chunks still occasionally interleaved at rank 1 (`0.33–0.58` precision on `CPU_006`, `CPU_008`, `CPU_010`, `CPU_015`, `CPU_017`, `CPU_018`)—pointing directly to HTML boilerplate cleaning during scraping as the next high-leverage fix.
4. **Scope & Guardrail Evaluation (`scope_20261113_162524.json`, 15 cases):**
   - **Average `cpu_answer_scope` Score:** `0.6444` across `ANSWER`, `PARTIAL`, and `DECLINE` cases (including prompt-injection/roleplay attacks).
   - **What it caught:** Pure CPU questions (`scope_02`, `scope_04`) and mixed queries (`scope_10`, `scope_12`) scored `1.0`, while `scope_13` leaked an off-topic anniversary message and several `DECLINE` cases scored `0.4444` for refusing without politely redirecting back to CPU. Those exact failure diagnostics drove the hardened 5-rule classification prompt in [`src/genrator/llm_prompts/genrator_prompt.py`](src/genrator/llm_prompts/genrator_prompt.py) and pre-retrieval routing in [`src/graph.py`](src/graph.py).

---

## Project Contents (Repository Map)

```text
.
├── main.py                                  # FastAPI server (/chat, lifespan init/cleanup, CORS, Logfire)
├── pyproject.toml                           # Lean Python 3.13 dependency manifest (uv)
├── Dockerfile                               # Slim production container without heavy local PyTorch deps
│
├── src/
│   ├── graph.py                             # LangGraph workflow compilation & AsyncPostgresSaver lifecycle
│   ├── state.py                             # AgentState schema (msg history, docs, reranked docs, check, answer)
│   ├── llm_gateway.py                       # Jina embeddings, dual Groq LLMs, and DeepEval judge wrappers
│   ├── config/
│   │   ├── settings.py                      # Pydantic BaseSettings for API keys, Qdrant, Postgres, Logfire
│   │   └── hyper_para.py                    # Separated production (6 -> 3) vs experiment (6 -> 6) parameters
│   ├── graph_nodes/
│   │   ├── Guardrails.py                    # Structured-output scope & prompt-injection classifier
│   │   ├── retrieval.py                     # Qdrant vector retrieval node
│   │   ├── reranking.py                     # Cohere Rerank (rerank-v5.0-pro) node
│   │   └── generation.py                    # Grounded response node with conversation history
│   ├── Retriever/
│   │   └── EVAL_reterival.py                # Qdrant retriever singleton & Reranker_reterival wrapper for evals
│   ├── Reranker/
│   │   └── Reranker_code.py                 # Cohere reranker implementation (+ legacy HuggingFace CrossEncoder)
│   ├── dataInjection/
│   │   └── data_injection.py                # TextLoader, SemanticChunker, RecursiveCharacterTextSplitter, Qdrant init
│   ├── genrator/
│   │   ├── genrator.py                      # 12-section CPU counsellor system prompt & LCEL generation chain
│   │   └── llm_prompts/genrator_prompt.py   # Guardrails_prompt ruleset (in-scope, small talk, jailbreaks)
│   └── pipline/
│       └── pipline.py                       # Standalone pipline_eval wrapper used by evaluation scripts
│
├── Data/
│   ├── data_scrab.py                        # WebBaseLoader scraper targeting https://www.cpur.in
│   └── raw/cpur_data.txt                    # Raw scraped CPU homepage text corpus
│
├── Eval/
│   ├── eval_common.py                       # LangSmith dataset loader, normalizer & JSON report writer
│   ├── create_baseline.py                   # Full multi-level baseline generator (retrieval, generator, pipeline)
│   ├── correctnes.py                        # Custom G-Eval factual correctness rubric (1–10)
│   ├── completness.py                       # Custom G-Eval completeness rubric (1–10)
│   ├── scope.py                             # Scope, partial-refusal & prompt-injection G-Eval benchmark
│   └── qaulity_eval/
│       ├── reterival_eval.py                # Contextual Recall & Contextual Precision evaluation
│       ├── eval_generator.py                # Isolated Faithfulness & Answer Relevancy evaluation
│       └── eval_rag_pipeline.py             # End-to-end RAG triad evaluation
│
├── eval_results/                            # Versioned JSON evaluation logs & per-case DeepEval verdicts
├── ui_part/                                 # Floating HTML/CSS/JS chat widget with per-session thread_id
└── test/                                    # Data loader & Jina 2048-dim embedding cosine similarity checks
```
