# RAG Document Intelligence Platform (MERN + LangGraph + Gemini)

A production-grade **Retrieval-Augmented Generation (RAG)** web application built with **Node.js, Express, MongoDB, React 18, and Google Gemini**. It ingests PDFs, text files, and web URLs, indexes them into both a dense vector store and an Okapi BM25 keyword index, and executes a **LangGraph-style state machine** (`RETRIEVE -> GRADE_DOCUMENTS -> GENERATE -> GUARDRAIL`) with real-time SSE streaming, per-stage latency/token/groundedness metrics, and an automated retrieval evaluation harness.

---

## Problem Statement

Standard LLMs hallucinate on private or recent documents and cannot cite page-level sources. Naive vector-only RAG fails on exact terms (acronyms, error codes, formulas) and often passes irrelevant chunks to the LLM. This platform solves both with **hybrid retrieval (Semantic + BM25)**, **relevance grading**, **prompt-injection isolation**, and **measurable evaluation**.

---

## Architecture

```mermaid
flowchart LR
  U[React 18 UI] -->|POST /api/ingest/*| L[PDFLoader / WebLoader / TextLoader]
  L --> S[RecursiveCharacterTextSplitter]
  S --> E[GeminiEmbeddings 768-dim]
  S --> B[Okapi BM25 Index]
  E --> DB[(MongoDB / Disk Store)]
  B --> DB

  U -->|POST /api/query SSE| G1[1. RETRIEVE: Semantic / BM25 / RRF + MMR]
  G1 --> G2[2. GRADE_DOCUMENTS: Signal Threshold]
  G2 -->|No relevant chunks| R[Deterministic Refusal]
  G2 -->|Relevant chunks| G3[3. GENERATE: Gemini 2.5 Flash + Citations]
  G3 --> G4[4. GUARDRAIL: Refusal & Groundedness Judge]
  G4 --> U
```

---

## Tech Choices & Why

| Decision | Choice | Why |
|---|---|---|
| **Chunking** | `RecursiveCharacterTextSplitter` (`500` chars, `50` overlap) | Preserves paragraph/sentence boundaries while keeping chunks focused enough for high cosine precision; 10% overlap prevents boundary fact loss. |
| **Embeddings** | `gemini-embedding-001` (768-dim) | High-quality dense semantic vectors with manageable memory footprint (`768 * 4B ≈ 3KB/chunk`). |
| **Hybrid Fusion** | **RRF (`k=60`)** + **Weighted (`alpha`)** | RRF merges unbounded BM25 scores and `[0,1]` cosine scores without calibration; Weighted mode enables explicit domain tuning via min-max normalization. |
| **Re-ranking** | **MMR (`lambda=0.7`)** | Reduces redundant chunks from the same paragraph with zero extra LLM latency. |
| **Persistence** | **MongoDB (Mongoose)** + disk JSON fallback | Survives restarts in Docker/production with MongoDB, and never crashes in local/sandboxed environments without a `mongod` daemon. |

---

## Evaluation Results (`npm run eval`)

Measured on `server/eval/sample_handbook.pdf` (16 pages, 20 chunks, 23 questions: 20 factual + 3 out-of-scope) using `npm run eval`:

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR | nDCG@5 | Refusal Acc | Avg / p95 Latency |
|---|---|---|---|---|---|---|---|
| **Semantic** | 75.0% | 95.0% | 95.0% | 0.850 | 0.876 | 100.0% | 0.54ms / 0.87ms |
| **Keyword (BM25)** | 100.0% | 100.0% | 100.0% | 1.000 | 1.000 | 66.7% | 0.35ms / 0.22ms |
| **Hybrid (RRF k=60)** | 95.0% | 100.0% | 100.0% | 0.975 | 0.982 | 66.7% | 0.92ms / 3.40ms |

*(Note: Measured in offline deterministic-projection retrieval mode without a live `GEMINI_API_KEY`; live Gemini embeddings + LLM guardrail further improve semantic recall and out-of-scope refusal.)*

---

## Quick Start

### Local Development
```powershell
cd server
npm install
copy .env.example .env   # Optional: set GEMINI_API_KEY or configure in UI header
npm run dev              # Starts on http://localhost:8080 (serves UI + /api on same origin)
```

> **API Proxy / Base URL:** Because the Express server serves `server/public/` and mounts `/api` on the same origin (`http://localhost:8080`), relative `/api/*` requests work with zero CORS or proxy issues. If you ever host the frontend separately, set `window.__API_BASE_URL__ = 'http://localhost:8080'` before loading `app.js`, or proxy `/api` to `http://localhost:8080`.

### Manual E2E `curl` Verification

```bash
# 1. Single PDF upload (200 JSON, ok:true)
curl -i -F "file=@tests/fixtures/OS_Lab_Manual_Test.pdf" http://localhost:8080/api/ingest/file

# 2. Multi-file batch upload (up to 10 files, max 20 MB each)
curl -i -F "files=@tests/fixtures/OS_Lab_Manual_Test.pdf" -F "files=@notes.txt" http://localhost:8080/api/ingest/files

# 3. Invalid file type -> 415 JSON
curl -i -F "file=@malware.exe;type=application/x-msdownload" http://localhost:8080/api/ingest/file

# 4. No file -> 400 JSON
curl -i -X POST http://localhost:8080/api/ingest/file

# 5. Unknown API route -> 404 JSON (never HTML)
curl -i http://localhost:8080/api/nope

# 6. Queries & citations
curl -s -X POST http://localhost:8080/api/query -H "Content-Type: application/json" -d '{"question":"What does ERR-4096 mean?"}'
curl -s -X POST http://localhost:8080/api/query -H "Content-Type: application/json" -d '{"question":"What is the average waiting time under SJF?"}'
curl -s -X POST http://localhost:8080/api/query -H "Content-Type: application/json" -d '{"question":"What is the Prime Minister of India?"}'
```

### Run Tests & Evaluation
```powershell
cd server
npm test                 # Vitest unit + integration tests (4 files, 13 tests)
npm run eval             # Benchmark across semantic / keyword / hybrid -> eval/results.json
```

### Docker Compose (App + MongoDB)
```bash
GEMINI_API_KEY=your_key docker compose up --build
```

---

## 2-Minute Demo Script

1. **API Key & Health:** Open `http://localhost:8080`, click **Not connected** in the header, paste your Gemini key, and click **Test Key** -> **Save Key**.
2. **Ingest:** Open **Ingest Data**, drag-and-drop `server/eval/sample_handbook.pdf`, watch `parse -> chunk -> embed -> index`, and verify it appears in the **Document Store** sidebar.
3. **Hybrid Query & Citations:** Ask *"What search latency complexity does HNSW achieve?"*. Watch SSE streaming, click the inline `[sample_handbook.pdf, p.10]` citation chip to open the source drawer with highlighted keywords, and expand **Retrieval Inspector** + **Metrics Bar**.
4. **Compare Modes:** Click **Compare Modes** on the same query to inspect `Semantic`, `Keyword`, and `Hybrid` side-by-side.
5. **Guardrail Refusal:** Ask *"What is the capital of Australia?"* and observe the deterministic refusal badge (`Refused (Guardrail)`).
6. **Evaluation Tab:** Open **Evaluation** to view the computed `Hit@K`, `MRR`, `nDCG@5`, and latency comparison chart.

---

## Limitations & Future Work

- **Limitations:** In-memory vector scan is `O(N)` (best up to ~50k chunks); scanned image PDFs without a text layer are not OCR'd; single-turn queries don't rewrite pronouns from prior turns.
- **Future Work:** Migrate vector index to Qdrant / MongoDB Atlas Vector Search (HNSW), add query-rewriting node in `RAGStateGraph`, and add OCR support for scanned PDFs.
