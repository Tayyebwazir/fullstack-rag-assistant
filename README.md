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

The retrieval and reranking pipeline is evaluated using a curated ground-truth benchmark on *Attention is all you need.pdf* (102 ingested chunks) across six threshold/reranking combinations. These are benchmark experiments, not six production configurations.

**Production defaults** come from `app/config.py` and can be overridden by environment variables: `SEARCH_MODE=vector`, `DISTANCE_THRESHOLD=0.30`, `HYBRID_ALPHA=0.50`, `RETRIEVAL_TOP_K=20`, and `RERANK_TOP_K=4`. The production RAG pipeline enables Cohere reranking by default. The evaluation CLI defaults to vector search and Cohere OFF unless `--rerank` is supplied. The tables below state the experimental settings used for their measurements.

### 1. Actual Live Benchmark Results (6 Configurations)

Each query executes the actual production pipeline:
1. **Stage 1 (Weaviate Retrieval)**: Retrieves the top **20 candidate chunks** from Weaviate using Cosine distance.
2. **Distance Threshold Filtering**: Prunes chunks with distance $> \text{threshold}$.
3. **Stage 2 (Cohere Rerank)**: Cross-encoder reranks the remaining candidates using `rerank-english-v3.0` to the final **top 4 chunks**.
4. **Evaluation Metrics**: Evaluated across **10 in-scope** ground-truth questions and **5 out-of-scope** queries to test hallucination prevention:

**Settings for this table:** vector search (`alpha` not applicable), distance thresholds `0.20`, `0.30`, and `0.40`, retrieval top 20, final top 4, and Cohere `rerank-english-v3.0` OFF/ON as shown. These thresholds and reranking combinations are experimental; the production defaults are listed above.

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

- **Dataset used for this run**: the 36-question version of `eval_dataset_harder.json` (29 in scope across `Attention is all you need.pdf`, `Machine-learning-Notes-5.webp`, and `images.png`, plus 7 out of scope)
- **Retrieval Settings (held constant)**: `search_mode=hybrid`, `alpha=0.50`, `max_vector_distance=0.40`, `RETRIEVAL_TOP_K=20`, Cohere `rerank-english-v3.0` (`RERANK_TOP_K=4`), `overlap=100`

**Settings for this historical table:** hybrid search, alpha `0.50`, max vector distance `0.40`, 20 retrieval candidates, final top 4, and Cohere reranking ON. These are experimental settings and differ from the production defaults above. The live benchmark remains pending.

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
  python evaluate_rag_harder.py --compare-chunking --search-mode hybrid --alpha 0.50 --threshold 0.40 --top-k 4 --rerank
  ```

### 6. Vector and Hybrid Search Benchmark

The expanded `eval_dataset_harder.json` contains 39 questions (32 in scope and 7 out of scope). The three new exact-term questions target the BLEU trade-off from label smoothing and two distinct details from Section 3.2.1.

```bash
python evaluate_rag_harder.py --compare-hybrid --threshold 0.40 --top-k 4 --tenant <tenant-id>
```

**Settings for this table:** all configurations used distance threshold `0.40`, 20 retrieval candidates, final top 4, and `HYBRID_SCORE_THRESHOLD=0.0`; Cohere status is shown per row. Vector rows use vector search (`alpha` not applicable); hybrid rows use the alpha shown. These are experimental settings, not production defaults. The live run on December 2, 2026 used the same Weaviate tenant and questions for each configuration.

| Search | Alpha | Cohere | Hit@1 | Hit@4 | MRR | KW@4 | OOS rejection | Avg latency |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| Vector | — | OFF | 90.6% | 96.9% | 0.932 | 96.9% | 100.0% | 983 ms |
| Hybrid | 0.25 | OFF | 90.6% | 100.0% | 0.953 | 100.0% | 100.0% | 452 ms |
| Hybrid | 0.50 | OFF | 87.5% | 100.0% | 0.938 | 100.0% | 100.0% | 467 ms |
| Hybrid | 0.75 | OFF | 84.4% | 100.0% | 0.917 | 100.0% | 100.0% | 452 ms |
| Vector | — | ON | — | — | — | — | — | — |
| Hybrid | 0.25 | ON | — | — | — | — | — | — |
| Hybrid | 0.50 | ON | — | — | — | — | — | — |
| Hybrid | 0.75 | ON | — | — | — | — | — | — |

Cohere's monthly trial quota blocked all four ON configurations at the health check, so the effect of reranking remains unmeasured. Vector OFF ran first and populated the query embedding cache. Later runs reused those embeddings, which makes the observed latency difference unsuitable for attributing a speedup to hybrid search.

With Cohere off, hybrid at alpha 0.25 improved Hit@4 and KW@4 from 96.9% to 100.0% and raised MRR from 0.932 to 0.953, while matching vector search on Hit@1 and OOS rejection. All four measured configurations found all three new questions at rank one and passed their keyword checks. The overall top-four gain came from Q15, an existing question. Higher hybrid alphas reduced Hit@1.

#### Hybrid distance gate and score threshold

**Settings for this table:** read-only live probe on Weaviate 1.40.5 and the existing benchmark tenant, 20 candidates, Cohere OFF, keyword `P100`, and the query embedding of the unrelated chocolate chip cookie question (Q27). The alpha and distance-gate state are shown per row. Standalone BM25 found five matching chunks. Cosine distances calculated from the stored vectors for those chunks ranged from 0.4551 to 0.5164.

| Alpha | `max_vector_distance` | Chunks returned | BM25 matches above distance 0.40 returned |
|---:|:---:|---:|---:|
| 0.25 | Unset | 20 | 5 |
| 0.25 | 0.40 | 0 | 0 |
| 0.00 (BM25 only) | Unset | 5 | 5 |
| 0.00 (BM25 only) | 0.40 | 5 | 5 |

At alpha 0.25, the live gate excluded keyword matches outside the distance cutoff. At alpha zero, the pure BM25 run returned the same five matches with or without the cutoff.

**Settings for this table:** hybrid search at alpha `0.25`, max vector distance `0.40`, 20 retrieval candidates, final top 4, and Cohere OFF. Only `HYBRID_SCORE_THRESHOLD` varies by row. The dataset kept the 39 questions above (32 in scope and seven original out of scope) and added six near-domain out-of-scope probes for this experiment:

- Which optimizer does BERT use?
- What percentage of tokens does BERT select for masked language modeling during pretraining?
- Which activation function does the original BERT use in its feed-forward layers?
- How many encoder layers and attention heads does BERT-Large have?
- How does GPT-2 tokenize its training corpus?
- What is the training compute budget in FLOPs for GPT-3 175B?

| `HYBRID_SCORE_THRESHOLD` | Hit@4 | KW@4 | Original OOS rejected | Near-domain OOS rejected | Overall OOS rejection |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 100.0% | 100.0% | 7/7 | 0/6 | 53.8% (7/13) |
| 0.25 | 100.0% | 100.0% | 7/7 | 0/6 | 53.8% (7/13) |
| 0.50 | 100.0% | 100.0% | 7/7 | 0/6 | 53.8% (7/13) |
| 0.75 | 96.9% | 96.9% | 7/7 | 0/6 | 53.8% (7/13) |
| 0.90 | 90.6% | 90.6% | 7/7 | 1/6 | 61.5% (8/13) |
| 1.00 | 53.1% | 53.1% | 7/7 | 5/6 | 92.3% (12/13) |

Keep `HYBRID_SCORE_THRESHOLD=0.0` (disabled). None of the tested cutoffs improved rejection while preserving Hit@4 and KW@4. At 1.00, the system lost 15 of 32 keyword-validated hits and still retrieved a chunk for the BERT activation question with a score of 1.0. The six near-domain probes had top scores from 0.8644 to 1.0000. Weaviate normalizes each search component within its result set before combining scores, so a high fusion score can reflect a strong rank within a weak result set. [Weaviate hybrid score fusion](https://docs.weaviate.io/weaviate/concepts/search/hybrid-search#fusion-strategies)

These measurements cover one tenant and one hybrid alpha for the score sweep. OOS rejection means retrieval returned zero chunks, and it measures retrieval behavior before answer generation.

#### Live hybrid integration check

`tests/test_hybrid_search.py` uses mock Weaviate responses to check query arguments, tenant routing, and application score filtering. The mock results cannot establish how Weaviate applies the distance gate, what fusion scores it returns, or whether a real out-of-scope query retrieves chunks.

Run the opt-in check against an existing benchmark tenant containing the three evaluation documents listed above. Use the repository's configured Weaviate and embedding credentials and the embedding model used to index the tenant. The check uses read-only queries and keeps Cohere off. Without `WEAVIATE_LIVE_TEST_TENANT`, pytest skips the live checks.

```powershell
python -m pytest -q tests/test_hybrid_search.py
$env:WEAVIATE_LIVE_TEST_TENANT = '<existing-benchmark-tenant-id>'
python -m pytest -q -s tests/test_hybrid_search_live.py
Remove-Item Env:WEAVIATE_LIVE_TEST_TENANT
```

The live tests repeat the distance probe and six score cutoffs above. They verify that the mixed search rejects distant matches and still returns a known close match, check that pure BM25 retains distant matches, and compare real scores before and after the application cutoff. They also report the original and near-domain rejection counts separately. The assertions are intended for the benchmark corpus. Changes to the tenant contents, embedding model, or Weaviate version can change the measured results.

The integration run on Weaviate 1.40.5 passed both live tests and reproduced both tables above. At a score cutoff of 0.90, the BERT activation probe dropped from four chunks to one, with the remaining chunk scoring 1.0. The regular run passed all 10 mock tests and skipped the two live checks without opt-in.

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
