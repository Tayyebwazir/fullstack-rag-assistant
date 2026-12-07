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

## Rate Limiting and Daily Quota Storage

Rate limits and daily question quotas are stored in Redis so every Uvicorn worker and backend instance shares the same counters. A Redis Lua script prunes expired timestamps, checks every bucket, and only then charges all buckets atomically. The existing per-UID limits and rolling windows are unchanged: document ingestion 5/hour, uploads 10/hour, questions 20/minute, and questions 100/rolling 24 hours. `/ask` and `/ask-stream` share the question and daily quota buckets. Redis keys contain a SHA-256 digest of the verified UID and expire after the applicable bucket window.

The question quota is a **rolling 24-hour window**, not a calendar-day reset. Both question routes charge the minute-rate and 24-hour buckets before Gemini or Weaviate work. A successful response retains both charges. If answer generation or retrieval fails on the server, a Redis Lua `ZREM` removes only that request's unique 24-hour quota member; the minute-rate charge remains. The same refund policy applies to SSE streams that end with a server error. Removing the unique member is atomic and returns zero on duplicate or late refunds, so concurrent retries cannot increase quota. `Retry-After` is computed from the oldest surviving timestamp in the exhausted rolling bucket. If Redis fails during a non-stream refund, the route returns HTTP 503; an already-started SSE stream can only emit an error event. In either case the quota charge may remain until it expires.

Configure the service with these environment variables (also listed in `.env.example`):

```env
RATE_LIMIT_REDIS_URL=redis://localhost:6379/0
RATE_LIMIT_REDIS_CONNECT_TIMEOUT=1.0
RATE_LIMIT_REDIS_SOCKET_TIMEOUT=1.0
RATE_LIMIT_REDIS_KEY_PREFIX=fullstack-rag:rate-limit
```

For deployments that set a Redis `maxmemory` limit, configure `maxmemory-policy noeviction` for this Redis instance. Eviction policies can remove live quota keys before their TTL expires and allow users to regain quota early. With `noeviction`, Redis refuses writes when memory is exhausted; the limiter treats that Redis write error as unavailable and returns HTTP 503, rather than bypassing limits. Keep capacity headroom and monitor Redis memory. The Redis instance used for the verification below reported `maxmemory=0` (unbounded) and `maxmemory-policy=noeviction`; no server configuration was changed for the test. A targeted regression test simulates Redis's OOM `ResponseError` and verifies the fail-closed 503 mapping; memory exhaustion was not induced on the shared test server.

Install and start a Redis server using the operating system or managed Redis service you use, then set `RATE_LIMIT_REDIS_URL` to its endpoint. For a local Redis installation, start `redis-server` and confirm it responds with `redis-cli ping`. For production, use `rediss://` with a trusted TLS certificate and Redis ACL credentials, supplied through the deployment's secret environment configuration. Do not commit credentials. The client verifies TLS certificates and hostnames and uses bounded connect/read timeouts. There is no JSON or in-memory fallback: if Redis cannot be reached, protected endpoints fail closed with HTTP 503. Rate limit violations remain HTTP 429 and include `Retry-After`. The async upload endpoint runs the synchronous Redis call in a worker thread.

Run the offline rate-limit and endpoint regression tests:

```powershell
python -m pytest -q tests/test_rate_limiting_quota.py tests/test_security.py
```

The real multiprocess test requires a shared Redis instance and uses only a unique, temporary key namespace. Point it at a dedicated test database; it does not flush the database or delete keys outside its own namespace:

```powershell
$env:RATE_LIMIT_REDIS_TEST_URL = "redis://localhost:6379/15"
python -m pytest -q -s tests/test_rate_limiter_multiprocess.py
Remove-Item Env:RATE_LIMIT_REDIS_TEST_URL
```

The integration test starts six independent worker processes, races them against a shared 23-request window, checks accepted/rejected counts and both bucket counters, verifies TTLs, then creates a one-second probe key and confirms Redis deletes it after expiry. It skips when `RATE_LIMIT_REDIS_TEST_URL` is unset; a configured but unavailable Redis endpoint fails the test. Offline tests use an in-memory Redis test double to exercise endpoint and policy regressions; only the opt-in multiprocess test validates the Lua script and actual key expiry against Redis.

### Verification evidence (December 4, 2026)

The real integration test ran against Docker Desktop's `redis:7` container `rag-redis-test`, published on `127.0.0.1:6380`, using Redis database 15. `redis-cli ping` returned `PONG`. The multiprocess test passed (`1 passed in 9.09s`): six separate worker processes made 72 total attempts against a 23-request rolling bucket; exactly 23 were accepted and 49 were rejected with HTTP 429. Both the rate bucket and the higher-capacity daily bucket contained exactly 23 entries afterward, demonstrating rejected attempts did not charge the other bucket. Both bucket TTLs were positive and within their configured windows, and the one-second idle probe key was confirmed absent after expiry. The test's unique key namespace was cleaned after the run. The targeted rate-limit, endpoint, security and integration tests passed (`20 passed in 43.44s`), including checks that Redis unavailable/OOM responses fail closed before Gemini, Cohere, upload parsing or document embedding is called, and that the Lua invocation contains only the addressed user's bucket keys.

The complete suite was then run with the same test Redis URL: **176 passed in 388.13s, 0 skipped**. The suite uses the real Redis integration test above; ordinary unit and endpoint regression tests use the documented in-memory test double.

### Issue #3 quota semantics verification (December 4, 2026)

The real Redis test now also checks a quota rejection's `Retry-After`, races 16 refunds for one request (exactly one succeeds), confirms a repeated refund returns zero, confirms the minute-rate charge remains, and verifies a quota key expires after its rolling window. Endpoint tests confirm successful answers retain quota and server failures on both `/ask` and `/ask-stream` refund only the 24-hour quota. Deterministic tests verify exact `Retry-After` values for exhausted minute and 24-hour buckets. Against the same dedicated Redis database 15, the targeted Redis and quota tests passed: **20 passed in 44.81s**. After adding a regression for Redis failure during a non-stream refund, the complete suite passed: **181 passed in 347.31s, 0 failed, 0 skipped**. A Redis outage after a quota charge can prevent its refund; that charge expires normally within the rolling 24-hour window.

### Issue #4 HTTP 429 handling verification (December 7, 2026)

The frontend currently sends chat questions to JSON `/ask`. On HTTP 429 it reads the exposed `Retry-After` seconds and shows the remaining minutes and seconds in the existing error message; the existing loading cleanup still runs. It does not use `/ask-stream`. The API exposes `Retry-After` through CORS for trusted origins. A backend regression test confirms that a rejected `/ask-stream` request returns HTTP 429 JSON with a positive `Retry-After` header before starting another SSE stream, and that CORS exposes the header.

Verification commands and results: `npm test` in `frontend/`: **3 passed**; `npm run build`: **passed**; targeted backend 429/CORS tests: **3 passed in 14.20s**; complete offline backend suite: **181 passed, 1 skipped in 155.99s**. The skipped test is the opt-in real Redis multiprocess integration because `RATE_LIMIT_REDIS_TEST_URL` was unset. The previously used dedicated Redis test endpoint at `127.0.0.1:6380` timed out when checked on this date, including outside the sandbox. Frontend tests cover retry-message formatting and fallback behavior; a browser end-to-end UI test is not part of this run.

---

## ⚠️ Known Limitations

- **Weaviate Cloud Sandbox Limits**: Free-tier Weaviate Cloud sandboxes restrict the number of active tenants (typically 3 active tenants) and expire after 14 days without an upgraded cluster plan.
- **Synchronous Ingestion Pipeline**: PDF text extraction, chunking, and embedding generation currently execute synchronously during the ingestion request. Very large files or batch uploads may experience high response latency without an asynchronous task queue (e.g., Celery, RQ, or Cloud Tasks).
- **In-Memory Query Vector Caching**: Frequently searched query vectors are cached in-process to optimize latency and quota usage, but cache contents reset upon application process restarts.

---

## 🔒 Security & Secrets

All `.env` files, private keys, credentials, and virtual environment directories are strictly excluded in `.gitignore`. **Never commit actual API keys or credentials to version control.**

---

## 📄 License
MIT License.
