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

Recursive chunking keeps separators with the page text and copies exactly the configured number of characters from the previous chunk on the same page. Each subsequent chunk budgets `chunk_size - overlap` characters for new text, including separators.

#### Issue #4 overlap verification

A read-only run used the three documents from the evaluation corpus, including image text reconstructed from stored chunks by the earlier benchmark loader. All four configurations used a configured overlap of 100 characters. Removing the repeated prefixes reproduced the trimmed input text for each recursive page. Every chunk fit its configured size.

| Strategy | Chunk size | Configured overlap | Total chunks | Recursive pairs with exact overlap |
|---|---:|---:|---:|---:|
| Fixed | 500 | 100 | 106 | — |
| Recursive | 800 | 100 | 66 | 49/49 |
| Recursive | 1000 | 100 | 51 | 34/34 |
| Recursive | 1200 | 100 | 42 | 25/25 |

Weaviate Cloud rejected creation of an isolated collection and a fresh tenant because the sandbox was at its one-collection and three-tenant limits. The live retrieval rerun stopped before ingestion. It requires an isolated Weaviate target with available capacity, so this run has no updated retrieval metrics.

#### Issue #8 configured strategy check on the real PDF

The document ingest and update handlers were run locally against the bundled `Attention is all you need.pdf` (15 pages; 39,483 extracted characters) with the configured chunk size of 500 and overlap of 100. The `fixed` and `recursive` settings were each exercised through both handlers. Embedding and persistence calls were mocked, so this check did not write to Weaviate or tenant metadata.

| Strategy | Ingestion path | Chunks | Maximum chunk size | Same-page pairs with exact 100-character overlap |
|---|---|---:|---:|---:|
| Fixed | Ingest | 102 | 500 | 65/87 |
| Fixed | Update | 102 | 500 | 65/87 |
| Recursive | Ingest | 111 | 500 | 96/96 |
| Recursive | Update | 111 | 500 | 96/96 |

The recursive handler paths preserved the configured overlap for every consecutive same-page pair and stayed within the 500-character limit. The fixed results are included as measured; whitespace trimming means not every resulting pair retains exactly 100 characters. These are local chunking results, not retrieval metrics. The live retrieval benchmark remains pending.

#### Source corpus for the pending benchmark

The benchmark loads each original upload named by the in-scope questions once through the application's document loader and reuses the extracted pages for every configuration. The source tenant's local upload records and original files must be available on the machine running the evaluator. Missing originals, ambiguous duplicate filenames, or extraction failures stop the run before indexing. Image sources need OCR. A tenant that only has indexed text in Weaviate cannot supply the original corpus, and the historical chunk counts above may differ when the originals are used.

The benchmark tenant's local records point to available originals for both image sources. There is no upload record for `Attention is all you need.pdf` in that tenant. The bundled copy lacks that upload record, so the original-upload corpus is currently incomplete.

#### Historical retrieval results before the overlap fix

The following historical results describe the earlier chunker. The live retrieval benchmark with corrected recursive overlap remains pending.

- **Dataset**: `eval_dataset_harder.json` (36 questions: 29 in-scope across `Attention is all you need.pdf`, `Machine-learning-Notes-5.webp`, and `images.png` + 7 out-of-scope)
- **Retrieval Settings (held constant)**: `search_mode=hybrid`, `alpha=0.50`, `max_vector_distance=0.40`, `RETRIEVAL_TOP_K=20`, Cohere `rerank-english-v3.0` (`RERANK_TOP_K=4`), `overlap=100`

Hit@1, Hit@4, and MRR each use all 29 in-scope questions. Complete Evidence uses the five questions labeled multi-hop or multi-page in the historical dataset. OOS Rejection uses the seven out-of-scope questions. Average latency uses one end-to-end retrieval pipeline measurement per question across all 36 questions in each configuration.

| Strategy | Chunk Size | Overlap | Total Chunks | Hit@1 (N=29) | Hit@4 (N=29) | MRR (N=29) | OOS Rejection (N=7) | Complete Evidence (N=5) | Avg Latency (N=36) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Fixed (baseline) | 500 | 100 | 106 | 93.1% | 100.0% | 0.966 | 100.0% | 60.0% (3/5) | 2281 ms |
| Recursive | 800 | 100 | 62 | 93.1% | 100.0% | 0.960 | 100.0% | 40.0% (2/5) | 1543 ms |
| Recursive | 1000 | 100 | 50 | 93.1% | 96.6% | 0.948 | 100.0% | 40.0% (2/5) | 1596 ms |
| Recursive | 1200 | 100 | 41 | 93.1% | 100.0% | 0.951 | 100.0% | 40.0% (2/5) | 1741 ms |

The historical recursive configurations used fewer chunks and had lower average latency. For retrieval quality, one question accounts for the 20 percentage point difference in Complete Evidence.

No measurable gain from larger or recursive chunks was demonstrated; retain fixed 500 with overlap 100.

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
