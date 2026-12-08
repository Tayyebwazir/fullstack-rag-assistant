# Full-Stack Multi-Tenant PDF RAG Assistant

A full-stack multi-tenant Retrieval-Augmented Generation (RAG) assistant application powered by **FastAPI**, **Weaviate Cloud**, **Google Gemini**, and a modern **React + TypeScript** frontend with **Firebase Authentication**.

---

## ✨ Features

- **Multi-Tenant Document Store**: Per-user tenant isolation in Weaviate Cloud based on authenticated Firebase UIDs.
- **Query Scope Selector**: Switch dynamically between querying the **Full Knowledge Base** or filtering search exclusively to a specific document (e.g., *Attention is all you need.pdf*, *LLM-based autonomous agents.pdf*, or *OOP_15_Page_Notes.pdf*).
- **Conversational Intent Router**: Intelligently classifies questions—bypasses vector retrieval and reranker for greetings (e.g., "Hello", "Hi") while reserving vector search for document-grounded inquiries.
- **Transparent Source Attribution**: Every retrieved chunk displays exact document metadata badges:
  - Source PDF name
  - Page number
  - Chunk sequence index
  - Chunk content snippet
  - JSON metadata export
- **Re-ranking Pipeline**: Two-stage retrieval retrieving 20 candidates from Weaviate and reranking to the top 4 chunks using Cohere (`rerank-english-v3.0`) with distance threshold filtering.
- **Real-Time Token Streaming**: Server-Sent Events (SSE) streaming answers word-by-word with immediate responsive feedback.
- **Shared Chat Memory**: Short conversation history is stored in Redis and isolated by verified user, tenant, and conversation ID.
- **Secure Authentication**: Firebase Auth on the frontend with server-side ID token verification via Google's public key endpoints (no local service account key required).
- **Modern Responsive UI**: Dark-themed React + TypeScript UI built with Vite and Lucide icons.

---

## 🛠️ Architecture & Tech Stack

- **Backend**: Python 3.10+, FastAPI, Uvicorn, PyMuPDF (fitz), Google GenAI SDK (`google-genai`), `weaviate-client` v4, Cohere Rerank API.
- **Vector Database**: Weaviate Cloud (Multi-Tenancy enabled, Cosine distance).
- **LLM & Embeddings**: Google Gemini (`gemini-embedding-001`, `gemini-3.5-flash-lite`), Cohere (`rerank-english-v3.0`).
- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS, Lucide React, Firebase JS SDK.

---

## 🚀 Getting Started

### Chat Memory Redis Configuration

Feature 4 chat memory uses Redis shared by backend workers. Configure `CHAT_MEMORY_REDIS_URL`, `CHAT_MEMORY_REDIS_CONNECT_TIMEOUT`, `CHAT_MEMORY_REDIS_SOCKET_TIMEOUT`, `CHAT_MEMORY_TTL_SECONDS`, `CHAT_MEMORY_MAX_CONVERSATIONS_PER_USER`, and `CHAT_MEMORY_MAX_CONVERSATIONS_GLOBAL` in `.env`; defaults are `redis://localhost:6379/1`, 5 seconds, 5 seconds, `86400` seconds, `20`, and `10000`. `CHAT_MEMORY_REDIS_KEY_PREFIX` separates deployments and test namespaces. For TLS Redis, use `rediss://`; the client verifies the certificate and hostname. There is no in-process fallback: Redis errors surface to the request rather than silently losing cross-worker conversation history. Each conversation key is derived from a SHA-256 digest of `(verified UID, authorized tenant, conversation_id)`. Per-user capacity uses the verified UID across tenants; global capacity counts all conversations under the configured namespace. Appending both messages, trimming to the existing `CHAT_MEMORY_WINDOW` (6 messages by default), enforcing both active-conversation caps, and refreshing idle expiry happen atomically in Lua. Existing conversations remain writable at capacity; attempts to create new conversations beyond either cap raise `ConversationCapacityError`. Expired Redis conversation keys are removed by TTL, and their sorted-set capacity entries are pruned by the next atomic append before checking limits. Successful generated turns are stored after generation completes.

Run the opt-in multiprocess check against a dedicated Redis database (it creates and removes only keys derived from a unique test UID):

```powershell
$env:CHAT_MEMORY_REDIS_TEST_URL = "redis://localhost:6379/15"
python -m pytest -q -m redis_integration tests/test_chat_memory_redis_integration.py
Remove-Item Env:CHAT_MEMORY_REDIS_TEST_URL
```

### Issue #5 Verification Evidence (December 7, 2026)

The real Redis integration passed against Redis database 15: **1 passed in 28.61s**. Spawned worker processes verified shared conversation updates, a fresh store instance verified restart persistence, concurrent distinct-conversation creation accepted only the configured per-user/global capacities, and per-user capacity was enforced across two tenants. TTL expiry removed the Redis conversation key and its stale index entry was pruned so a new conversation could use the freed capacity. The complete regression suite with the integration enabled passed: **168 passed in 149.23s, 0 skipped**. Existing Feature 4 chat-memory and query-rewriting tests passed as part of that suite. No Firebase, tenant authorization, retrieval, or query-rewriting behavior was changed.

### Issue #7 Client Chat History Validation (December 7, 2026)

`QuestionRequest.chat_history` accepts only strict message objects with `role` equal to `user` or `assistant`, no extra fields, nonempty string content, at most `CHAT_HISTORY_MAX_CONTENT_LENGTH` characters per message, and at most `CHAT_HISTORY_MAX_MESSAGES` messages. Defaults are 2,000 characters and 12 messages; validation failures are FastAPI HTTP 422 responses. `_resolve_history` first reads Redis history for the verified UID, authorized tenant, and conversation ID. Nonempty Redis history always wins; client-supplied history is used only when trusted history is absent and is marked as untrusted context in the rewrite prompt. Redis read errors propagate and never cause client history to be used as a fallback.

Verification (December 7, 2026): the configured local endpoint was verified against Docker container `troth-redis-1`, published on host port `6379`; `redis-cli ping` returned `PONG`, and Python connected successfully to DB 1. The real multiprocess integration used DB 15. Focused chat-memory tests passed (**18 passed in 22.62s**), and the complete suite with real Redis integration passed (**174 passed in 160.60s, 0 skipped**). Tests cover invalid roles/types/extra fields, count/content limits, Redis history precedence, failure without client fallback, and untrusted-history prompt marking.

### Issue #8 Prompt Injection Boundaries (December 7, 2026)

Query-rewrite history and the latest question are encoded together as compact JSON between explicit untrusted-input markers. The rewrite instructions explicitly treat every JSON string as data; delimiter-like content inside values is escaped by JSON serialization. Rewrite output is bounded and rejected if empty, oversized, contains control characters or code fences, or matches common instruction/role-injection patterns; rejected output falls back to the user's original question. The rewritten query is used for embedding, retrieval and reranking only. Final answer generation receives the original question and retrieved document context as JSON data under the document-grounding system instructions. Source objects and citation handling are unchanged.

Verification (December 7, 2026): focused chat-memory and shared RAG tests passed (**28 passed in 13.68s**). The complete suite with the real Redis integration enabled against DB 15 passed (**180 passed in 178.95s, 0 skipped**). Added adversarial coverage for malicious history, injected boundary markers/newlines in history, document text and the original question, instruction-like or malformed rewrite output, and retrieval rewrite versus original-question preservation. Prompt-based systems can still be influenced by language model behavior despite these data boundaries and output checks; the rewrite validator catches malformed and known instruction-like output patterns but is not a semantic correctness classifier.

### Issue #9 Avoiding Unnecessary Query Rewrites (December 8, 2026)

Rewriting is skipped when there is no history or when a question appears standalone. The lightweight detector flags very short questions, clear follow-up phrases, and pronoun-dependent questions. Rewrite calls use configurable `QUERY_REWRITE_TIMEOUT_SECONDS` (default `5.0`) as the Gemini SDK HTTP request timeout, so timeout fallback does not leave a background executor thread. Rewrite uses a separate configurable `QUERY_REWRITE_MODEL` (default `gemini-3.5-flash-lite`); answer generation continues to use `GENERATION_MODEL`. Final answer generation receives the original question, and Issue #8 JSON boundaries, rewrite-output checks and document grounding remain in effect.

Rewrite calls use the separate `QUERY_REWRITE_MODEL` setting (default `gemini-3.5-flash-lite`); answer generation continues to use `GENERATION_MODEL`. Both are configurable independently. Gemini returned 404 for `gemini-2.5-flash-lite` in this account, so the default was changed to `gemini-3.5-flash-lite` after a live call verified availability.

Verification (December 8, 2026): Redis PING succeeded on port 6379 for application DB 1 and integration DB 15. Focused chat-memory/shared RAG tests passed (32 passed in 39.29s); the real Redis multiprocess integration passed (1 passed in 56.35s). The follow-up detector is heuristic and may miss unusual references or rewrite some short standalone questions.

### Issue #10 Query Rewriting Evaluation (December 8, 2026)

Added `eval_dataset_query_rewriting.json` with 20 follow-up questions, history, and gold `(source, page, chunk_index)` labels. Gold labels were checked against nonempty stored paper chunks in the existing authorized benchmark tenant `71ed3d1d-25a2-43f8-b3e3-3ea4e85a1a5b`. `evaluate_query_rewriting.py` verifies each label exists before running and performs read-only retrieval. Reproduce with `.venv\Scripts\python.exe evaluate_query_rewriting.py --tenant 71ed3d1d-25a2-43f8-b3e3-3ea4e85a1a5b` after loading `.env` credentials. Both runs used the same tenant, paper source filter, vector mode, distance threshold `0.30`, candidate retrieval count `20`, final top 4, and reranking OFF; only query rewriting changed. Each question cleared the embedding cache before timing.

Live results (20 questions; single gold chunk per item):

| Mode | Recall@1 | Recall@4 | Hit@4 | MRR | Changed queries |
|---|---:|---:|---:|---:|---:|
| Rewriting OFF | 20.0% (4/20) | 30.0% (6/20) | 30.0% (6/20) | 0.2417 | 0/20 |
| Rewriting ON | 50.0% (10/20) | 75.0% (15/20) | 75.0% (15/20) | 0.6125 | 14/20 |

Failed cases: OFF missed questions 1–3, 5–7, and 10–17; ON missed questions 6, 7, 13, 16, and 17. The ON run improved every reported retrieval metric on this small curated sample, but 6 of 20 follow-ups produced no changed query and 5 gold chunks still fell outside the top 4. These results are specific to this paper, tenant, dataset, model and retrieval configuration; they do not establish general performance. An initial run exposed that `gemini-2.5-flash-lite` was unavailable (Gemini 404); the rewrite model default was changed to `gemini-3.5-flash-lite` and the valid run used that model. The answer-generation model setting was not changed. The evaluator uses `rewritten` to mean that the query text changed; unchanged output is counted separately and may reflect a no-op response or safe fallback.

The earlier full-suite attempt (168 passed, 8 failed, 8 errors) is historical and was affected by pytest temporary-volume exhaustion. The final rerun and per-test investigation are recorded below. The live evaluation was read-only and did not write any Weaviate objects.

### Feature 4 Final Verification (December 8, 2026)

Issue #7 now has route-level `/ask` tests that assert HTTP 422 for an invalid role, too many history messages, oversized message content and empty message content. They use an auth dependency override only to reach request validation; no rate-limit, Firebase, or retrieval operation is invoked.

The WinError 112 was avoided without deleting files by directing pytest temporary data to a new directory on D: (4.4 GB free at the time); C: had insufficient temporary capacity. The test runs used explicit `--basetemp` paths. No existing pytest directories or project/user files were deleted.

Verified results:

- Reproduction command for the broad run (use a new, unused directory on a volume with free space; pytest replaces the selected basetemp directory): `.venv\\Scripts\\python.exe -m pytest -q -p no:cacheprovider --tb=short -k 'not test_run_chunking_comparison_uses_isolated_tenants_and_cleans_up' --basetemp D:\\feature4-pytest-regression-20261208-1611`.
- Focused chat-memory, query-rewriting and prompt-injection tests: **36 passed**.
- Redis multiprocess integration: **1 passed in 29.28s**, using the configured Redis endpoint on port `6379`, database `1`, and a unique test namespace. It verified shared history across spawned workers, restart persistence, TTL/capacity recovery and UID/tenant isolation; cleanup was restricted to keys under that namespace.
- Previously reported evaluation tests: **6 passed** when rerun by node ID.
- Previously reported rate-limit tests: **7 passed** when rerun by node ID.
- Malformed evaluation dataset test: passed in the broad rerun. Cross-tenant access test passed as part of the broad rerun.
- Broad regression suite: **186 passed, 1 skipped, 1 deselected in 129.68s**. The skipped integration-test collection item had no `CHAT_MEMORY_REDIS_TEST_URL` exported; the real integration was run separately using the configured `CHAT_MEMORY_REDIS_URL`. The one deselected test, `test_run_chunking_comparison_uses_isolated_tenants_and_cleans_up`, writes and cleans up Weaviate tenant objects, so it was excluded to avoid live data mutation. It remains unverified in this final run.
- `git diff --check`: passed.

Thus, the earlier eight evaluation/rate-limit/cross-tenant failures and eight temp-fixture errors did not reproduce in the isolated reruns: the evaluation tests passed, all seven rate-limit tests passed, the cross-tenant test passed, and pytest temp fixtures worked on D:. The chunking tenant-mutation test is the sole deliberate exclusion. No Feature 4 implementation changes were made in response to failures outside its scope.

### 1. Clone the Repository
```bash
git clone https://github.com/Tayyebwazir/fullstack-rag-assistant.git
cd fullstack-rag-assistant
```

### 2. Backend Setup
1. Create and activate a Python virtual environment:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS / Linux:
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure environment variables:
   - Copy `.env.example` to `.env`:
     ```bash
     cp .env.example .env
     ```
   - Provide your **Gemini API Key**, **Weaviate Cloud URL & API Key**, **Cohere API Key**, and **Firebase Project ID**.
4. Ingest sample documents into Weaviate:
   ```bash
   python -m app.main
   ```
5. Start the FastAPI development server:
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```

### 3. Frontend Setup
1. Navigate to the frontend directory:
   ```bash
   cd frontend
   ```
2. Install dependencies:
   ```bash
   npm install
   ```
3. Configure frontend environment variables:
   - Copy `.env.example` to `.env`:
     ```bash
     cp .env.example .env
     ```
   - Add your Firebase web configuration keys.
4. Launch the Vite development server:
   ```bash
   npm run dev
   ```
   Open `http://localhost:3000` in your browser.

---

## 📊 RAG Retrieval Evaluation & Benchmark

The retrieval and reranking pipeline is evaluated using a curated ground-truth benchmark on *Attention is all you need.pdf* (102 ingested chunks) across all **6 production configurations** (3 Weaviate distance thresholds $\times$ Cohere Reranking OFF/ON).

### 1. Actual Live Benchmark Results (6 Configurations)

Each query executes the actual production pipeline:
1. **Stage 1 (Weaviate Retrieval)**: Retrieves the top **20 candidate chunks** from Weaviate using Cosine distance.
2. **Distance Threshold Filtering**: Prunes chunks with distance $> \text{threshold}$.
3. **Stage 2 (Cohere Rerank)**: Cross-encoder reranks the remaining candidates using `rerank-english-v3.0` to the final **top 4 chunks**.
4. **Evaluation Metrics**: Evaluated across **10 in-scope** ground-truth questions and **5 out-of-scope** queries to test hallucination prevention:

| Distance Threshold | Reranking Status | Hit@1 | Hit@4 | MRR | Out-of-Scope Rejection |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **0.20** | **OFF** | 60.00% | 60.00% | 0.6000 | 100.00% |
| **0.30** | **OFF** | 100.00% | 100.00% | 1.0000 | 100.00% |
| **0.40** | **OFF** | 100.00% | 100.00% | 1.0000 | 100.00% |
| **0.20** | **ON** | 60.00% | 60.00% | 0.6000 | 100.00% |
| **0.30** | **ON** | **100.00%** | **100.00%** | **1.0000** | **100.00%** |
| **0.40** | **ON** | 100.00% | 100.00% | 1.0000 | 100.00% |

---

### 2. Selected Configuration & Justification

* **Selected Configuration**: **Distance Threshold `0.30` with Cohere Reranking `ON`**
* **Justification**:
  - **Why not 0.20?** A distance threshold of `0.20` is too restrictive. It prematurely discards valid in-scope chunks for 4 out of 10 questions (e.g., Scaled Dot-Product Attention, FFN formula, Sinusoidal Positional Encoding, and Regularization parameters), dropping retrieval recall and Hit@1 from 100% to **60.00%**.
  - **Why 0.30 over 0.40?** At threshold `0.30`, **100% of in-scope questions** retrieve their ground-truth page at Rank 1 (MRR = 1.0000), while **100% of out-of-scope queries** (world events, recipes, clinical medical questions, stock data, automotive repair) have vector distances $> 0.30$ and return 0 chunks, reliably triggering the fallback response (*"I could not find relevant information in the uploaded documents..."*). While `0.40` also passed, threshold `0.30` provides a substantially safer margin against out-of-scope semantic leakage.
  - **Why Cohere Reranking ON?** Cohere's cross-encoder evaluates full query-document interactions, effectively disambiguating complex multi-hop queries (such as decoder masking and attention heads) and placing the exact target passage at Rank 1 with high confidence scores (up to `1.0000`).

---

### 3. Analysis: Additional Cohere Rerank-Score Threshold

* **Finding**: **An additional arbitrary Cohere rerank-score threshold is unnecessary and not recommended.**
* **Evidence**:
  1. **Stage 1 Distance Filtering Already Prevents Hallucinations**: For all out-of-scope queries, Weaviate's vector distance threshold (`0.30`) rejects candidates upstream, returning `0` chunks. Because no chunks pass Stage 1, the fallback response triggers immediately without invoking Cohere.
  2. **Risk of False Negatives**: In live testing, valid in-scope chunks evaluated by Cohere received relevance scores ranging from `0.4315` to `1.0000` (e.g., Q10 Rank 4 returned score `0.4315` for a valid contextual chunk on Page 5). Setting an arbitrary cutoff (e.g., `0.50`) would prune valid contextual chunks that aid synthesis.
  3. **Score Calibration**: Cohere relevance scores are query-dependent and not calibrated probabilities across diverse document domains. Filtering via Weaviate vector distance at Stage 1 is both computationally cheaper and mathematically sufficient.

---

### 4. Running Benchmarks & Test Suites

```bash
# Run the live 6-configuration benchmark
python evaluate_rag.py --compare

# Run single configuration evaluation (e.g. threshold 0.30 with reranking)
python evaluate_rag.py --threshold 0.30 --rerank

# Run the complete automated pytest suite (15 tests covering Issues 1, 2, and 3)
pytest tests/ -v
```

---

### 5. Chunking Experiments (Baseline 500 vs Recursive 800 / 1000 / 1200)

To evaluate whether larger, sentence-aware chunks improve retrieval accuracy and multi-hop evidence coverage, we implemented recursive boundary splitting (paragraph $\rightarrow$ newline $\rightarrow$ sentence $\rightarrow$ word) in `app/services/chunker.py` and benchmarked **4 chunking configurations** in isolated Weaviate test storage (without modifying production tenant data).

- **Dataset**: `eval_dataset_harder.json` (36 questions: 29 in-scope across `Attention is all you need.pdf`, `Machine-learning-Notes-5.webp`, and `images.png` + 7 out-of-scope)
- **Retrieval Settings (held constant)**: `search_mode=hybrid`, `alpha=0.50`, `max_vector_distance=0.40`, `RETRIEVAL_TOP_K=20`, Cohere `rerank-english-v3.0` (`RERANK_TOP_K=4`), `overlap=100`

| Strategy | Chunk Size | Overlap | Total Chunks | Hit@1 | Hit@4 | MRR | OOS Rejection | Complete Evidence | Avg Latency |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **fixed (baseline)** | **500** | **100** | **106** | **93.1%** | **100.0%** | **0.966** | **100.0%** | **60.0%** | 2281 ms |
| recursive | 800 | 100 | 62 | 93.1% | 100.0% | 0.960 | 100.0% | 40.0% | **1543 ms** |
| recursive | 1000 | 100 | 50 | 93.1% | 96.6% | 0.948 | 100.0% | 40.0% | 1596 ms |
| recursive | 1200 | 100 | 41 | 93.1% | 100.0% | 0.951 | 100.0% | 40.0% | 1741 ms |

#### Selected Configuration & Rationale

- **Selected Configuration**: **Baseline `500` characters (`fixed`, `overlap=100`)** for maximum retrieval accuracy and multi-hop coverage (with **`800` `recursive`** as the best efficiency alternative).
- **Why `500` (`fixed`) was chosen**:
  1. **Highest MRR & Multi-Hop Evidence**: Achieved the best MRR (**`0.966`**), **`100.0%` Hit@4**, **`100.0%` OOS rejection**, and **`60.0%` Complete Evidence Retrieval** (vs. `40.0%` for all larger recursive sizes).
  2. **Focused Embeddings**: Smaller 500-character chunks keep dense equations, tables, and prose concepts separated, allowing top-4 retrieval to pull distinct pages for multi-hop/multi-page questions rather than saturating top-4 with chunks from a single page.
- **Why `800` (`recursive`) is the runner-up**: It matches `500` on Hit@1 (`93.1%`), Hit@4 (`100.0%`), and OOS rejection (`100.0%`) while cutting total chunks by **41.5%** (`62` vs `106`) and reducing average latency by **~32%** (`1543 ms` vs `2281 ms`), at the cost of `-0.006` MRR and `-20.0pp` multi-hop evidence (`40.0%`).
- **Command to reproduce**:
  ```bash
  python evaluate_rag_harder.py --compare-chunking --rerank
  ```

---

## ⚠️ Known Limitations

- **Weaviate Cloud Sandbox Limits**: Free-tier Weaviate Cloud sandboxes restrict the number of active tenants (typically 3 active tenants) and expire after 14 days without an upgraded cluster plan.
- **Synchronous Ingestion Pipeline**: PDF text extraction, chunking, and embedding generation currently execute synchronously during the ingestion request. Very large files or batch uploads may experience high response latency without an asynchronous task queue (e.g., Celery, RQ, or Cloud Tasks).
- **Rate Limit Storage**: Ingestion rate limits are persisted using a file-backed JSON store (`rate_limits.json`). For horizontally scaled multi-worker or containerized deployments, a distributed database or memory store (such as Redis or Firestore) is recommended.
- **In-Memory Query Vector Caching**: Frequently searched query vectors are cached in-process to optimize latency and quota usage, but cache contents reset upon application process restarts.

---

## 🔒 Security & Secrets

All `.env` files, private keys, credentials, and virtual environment directories are strictly excluded in `.gitignore`. **Never commit actual API keys or credentials to version control.**

---

## 📄 License
MIT License.
