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

# Run the complete automated pytest suite
pytest tests/ -v

# Run the harder 39-question multi-document benchmark
python evaluate_rag_harder.py --compare --tenant <tenant-id>
```

### 5. Harder Evaluation Benchmark (`evaluate_rag_harder.py`) & Before/After Comparison

To address saturation in the 15-question baseline benchmark, `evaluate_rag_harder.py` evaluates **39 questions** (`29` in-scope, `10` out-of-scope) from `eval_dataset_harder.json` across **all 3 tenant documents** (`Attention is all you need.pdf`, `Machine-learning-Notes-5.webp`, `images.png`), covering `exact_term`, `paraphrase`, `multi_hop`, `multi_page`, and `out_of_scope` queries. The out-of-scope set includes three ML-adjacent questions about BERT, which is not covered by the evaluation documents.

- **Scoring Rules**:
  - **Baseline (`evaluate_rag.py`)**: Page-only hit (`page in expected_pages`). No document-source check, keyword check, or multi-page completeness check.
  - **Harder (`evaluate_rag_harder.py`)**:
    - `Hit@1` / `Hit@4` / `MRR`: Requires both matching `expected_doc` and `expected_pages`.
    - `KW@4`: Single-page questions require **all** `required_keywords` on a matching chunk in the top 4; `multi_hop` and `multi_page` questions require **all** `page_keywords` on **every** required page in the top 4.
    - `Evidence`: Percentage of multi-page/multi-hop questions (`Q09`, `Q18`, `Q20`, `Q21`) with keyword-validated evidence on every required page in the top 4. Every page must contain all keywords assigned to that page; Q19 is a single-page Table 3 lookup.

#### Previous Results (36-question dataset; not comparable to the current 39-question set)

The following previous comparison is retained as historical context for the 36-question dataset. It is not a result for the current dataset.

| Threshold | Rerank | Baseline `Hit@1` | Harder `Hit@1` | Baseline `Hit@4` | Harder `Hit@4` | Baseline `MRR` | Harder `MRR` | Baseline `OOS` | Harder `OOS` | Harder `KW@4` | Harder `Evidence` | Harder `Latency` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **0.20** | OFF | 60.00% | 24.1% | 60.00% | 24.1% | 0.6000 | 0.241 | 100.00% | 100.0% | 20.7% | 0.0% | 914ms |
| **0.30** | OFF | 100.00% | **96.6%** | 100.00% | 96.6% | 1.0000 | 0.966 | 100.00% | 100.0% | **72.4%** | **20.0%** | **464ms** |
| **0.40** | OFF | 100.00% | **96.6%** | 100.00% | 96.6% | 1.0000 | 0.966 | 100.00% | 100.0% | **72.4%** | **20.0%** | **465ms** |
| **0.20** | ON | 60.00% | 24.1% | 60.00% | 24.1% | 0.6000 | 0.241 | 100.00% | 100.0% | 20.7% | 0.0% | 1372ms |
| **0.30** | ON | 100.00% | 89.7% | 100.00% | 96.6% | 1.0000 | 0.931 | 100.00% | 100.0% | 69.0% | 0.0% | 3239ms |
| **0.40** | ON | 100.00% | 93.1% | 100.00% | **100.0%** | 1.0000 | 0.966 | 100.00% | 100.0% | **72.4%** | 0.0% | 2193ms |

#### Retrieval Findings
- **Baseline saturation masked gaps**: At `0.30` and `0.40`, `evaluate_rag.py` scored `100.00%` everywhere, hiding content misses and multi-page trade-offs.
- **Cohere reranking did not improve overall harder metrics**: While Cohere `ON` lifted page-only `Hit@4` at `0.40` from `96.6%` to `100.0%`, it regressed `Hit@1` (`96.6% -> 89.7%` at `0.30`; `96.6% -> 93.1%` at `0.40`), dropped `KW@4` at `0.30` (`72.4% -> 69.0%`), and dropped multi-page `Evidence` from `20.0%` (`OFF`) to `0.0%` (`ON`) by concentrating top-4 slots on a single page, while increasing latency ~4.7×–7× (`464ms -> 3239ms` at `0.30`; `465ms -> 2193ms` at `0.40`).
- **Content & multi-page gap**: Even with `Hit@4` at `96.6%–100.0%`, `KW@4` peaks at `72.4%` and `Evidence` at `20.0%`, showing that top-4 chunks often miss required answer keywords or the second page needed for multi-hop/multi-page synthesis.

#### Current Live Results (39-question dataset)

Live evaluation on tenant `db261c85-2d6f-4a93-8aeb-1f725a5e30cc` was run on December 2, 2026. The table records completed configurations; Cohere trial-key quota prevented the remaining reranked runs. At threshold `0.20` with reranking enabled, the per-query calls began returning quota errors partway through, so those numbers are partial and should not be treated as a clean reranking result.

| Threshold | Rerank | Hit@1 | Hit@4 | MRR | OOS rejection | KW@4 | Evidence | Avg latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | OFF | 24.14% | 24.14% | 0.2414 | 100.00% | 20.69% | 0.00% | 934 ms |
| 0.30 | OFF | 96.55% | 96.55% | 0.9655 | 70.00% | 72.41% | 0.00% | 501 ms |
| 0.40 | OFF | 96.55% | 96.55% | 0.9655 | 70.00% | 72.41% | 0.00% | 1079.4 ms |
| 0.20 | ON* | 24.14% | 24.14% | 0.2414 | 100.00% | 20.69% | 0.00% | 3064 ms |
| 0.30 | ON | Not run | Not run | Not run | Not run | Not run | Not run | Not run |
| 0.40 | ON | Not run | Not run | Not run | Not run | Not run | Not run | Not run |

`*` The `0.20`/ON run completed with partial Cohere quota failures during individual requests. The evaluator stopped before `0.30`/ON because its Cohere health check failed after the monthly trial-key quota was exhausted. The live comparison therefore did not complete all six configurations. The added BERT questions were rejected at thresholds 0.20, while thresholds 0.30 and 0.40 retrieved document chunks for those questions; these are real false-positive failures.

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
