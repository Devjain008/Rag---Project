# RAG Document Intelligence Platform (MERN + LangGraph + Gemini)

A **Retrieval-Augmented Generation (RAG)** web application built with **Node.js, Express, `@langchain/langgraph`, MongoDB (with zero-setup atomic JSON disk persistence), Vite + React 19, and Google Gemini (`gemini-3.5-flash-lite` + `gemini-embedding-001` 768-D)**. It ingests PDFs, text files, and web URLs, indexes them into both a dense vector store (`MemoryVectorStore` or optional `HNSWStore`) and a Unicode-aware Okapi BM25 keyword index, and executes a **LangGraph `StateGraph`** (`rewrite -> retrieve -> rerank -> grade -> generate -> guardrail`) with SSE streaming, structured JSON citation verification, RAGAS-style evaluation judges, threshold calibration, ablation experiments, request tracing, and HNSW scaling benchmarks.

---

## Problem Statement

Standard LLMs hallucinate on private or recent documents and cannot cite page-level sources. Naive vector-only RAG fails on exact terms (acronyms, error codes, formulas) and multi-turn follow-up queries. This platform solves these with **hybrid retrieval (Semantic + BM25)**, **multi-turn query rewriting**, **Gemini/MMR re-ranking**, **metadata pre-filtering**, **structured citation guardrails**, **prompt-injection isolation**, and **statistically grounded ablation & failure analysis**.

---

## Features Implemented

1. **Multi-File & Multi-Source Ingestion:** Single and batch upload (`POST /api/ingest/files`, up to 10 files, 15 MB each) for `.pdf`, `.txt`, `.md`, plus SSRF-hardened web URL scraping (`WebLoader`) with SHA-256 duplicate detection and batched Gemini REST embeddings (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`, 768-D, L2-normalized) with `429`/`5xx` exponential backoff.
2. **Split Storage & Persistence:** `Document` (metadata + `embeddingModel`/`embeddingDim`) is separated from `Chunk` (one row per chunk, `Float32` embedding buffer) to support 400+ page PDFs without hitting MongoDB 16 MB BSON limits. Default local mode persists to separate debounced (500 ms), atomically renamed JSON files (`server/data/documents.json`, `chunks.json`, `chat_history.json`, `feedback.json`).
3. **Hybrid Retrieval + Fusion:** Supports `semantic`, `keyword` (Unicode Okapi BM25 with English stemming + Devanagari preservation), and `hybrid` (Reciprocal Rank Fusion `k=60` and min-max normalized Weighted Alpha fusion) across `VECTOR_STORE=memory|hnsw`.
4. **LangGraph Pipeline (`@langchain/langgraph`):** `StateGraph` orchestrating `rewrite -> retrieve -> rerank -> grade -> generate -> guardrail` with SSE streaming, client-disconnect abort handling, and post-stream `replace` event if verification revises the answer.
5. **Security & Isolation:** Per-request `x-gemini-key` header (never persisted to `.env`), `ownerId` tenant isolation across documents/chat/traces/feedback, `ADMIN_TOKEN` protection on `/api/traces*`, `/api/benchmarks/results`, and `/api/experiments/apply-config`, `helmet`, strict production CORS, per-route rate limits, and DNS-resolving SSRF checks.
6. **Grounding & Prompt-Injection Defense:** `systemInstruction` isolation, `<document_data>` escaping, structured JSON `{ answerable, answer, citations }` verification against retrieved chunks, calibrated retrieval thresholds (`npm run calibrate`), and optional on-demand RAGAS judge verification (`"Verify answer"` button).
7. **Map-Reduce Whole-Document Summarization:** Groups chunks into ~6k-char page-range sections, summarizes in parallel (concurrency 3, 429 retry), and reduces into a full-document summary with `sectionSummaries`.

---

## Architecture

```mermaid
flowchart LR
  U[Vite + React UI] -->|POST /api/ingest/*| L[PDFLoader / WebLoader / TextLoader]
  L --> S[RecursiveCharacterTextSplitter]
  S --> E[GeminiEmbeddings 768-D L2]
  S --> B[Unicode Okapi BM25]
  E --> DB[(MongoDB or Split JSON Store)]
  B --> DB

  U -->|POST /api/query SSE| C{LRU Answer Cache}
  C -->|Hit| U
  C -->|Miss| RW[1. rewrite: Last 6 turns + Multi-Query]
  RW --> R1[2. retrieve: Pre-filter + Semantic/BM25/RRF]
  R1 --> RR[3. rerank: Gemini Scorer / MMR]
  RR --> G2[4. grade: Calibrated Thresholds]
  G2 -->|No relevant chunks| REF[Deterministic Refusal]
  G2 -->|Relevant chunks| G3[5. generate: Gemini 3.5 Flash Lite + Citations]
  G3 --> G4[6. guardrail: Structured Citations & Faithfulness]
  G4 --> TR[(Trace Store + Cache)]
  G4 --> U
```

---

## Design Decisions & Evidence

### 1. Evaluation & Failure Analysis (`npm run eval`)
Measured with live **Gemini `gemini-embedding-001` (768-D)** + **`gemini-3.5-flash-lite`** on a **3-document, 79-page, 79-chunk corpus** (`sample_handbook.pdf`, `OS_Lab_Manual_Test.pdf`, `distributed_systems_reference.pdf`) and **64 questions** (57 in-scope including 32 paraphrased & 7 multi-page, plus 7 out-of-scope), with 1,000-sample **95% bootstrap confidence intervals**:

| Mode | Hit@1 | Hit@3 (95% CI) | MRR (95% CI) | Faithfulness (15-q sample) | Refusal Acc | Retrieval p95 | E2E p95 |
|---|---|---|---|---|---|---|---|
| **Semantic** | 93.0% | 98.3% `[0.9474, 1]` | 0.9561 `[0.9123, 0.9912]` | — | 100.0% | 1.19 ms | — |
| **Keyword (BM25)** | 94.7% | 100.0% `[1, 1]` | 0.9737 `[0.9386, 1]` | — | 100.0% | 1.58 ms | — |
| **Hybrid (RRF k=60)** | 93.0% | 100.0% `[1, 1]` | 0.9649 `[0.9298, 0.9912]` | 85.9% | 100.0% | 1.19 ms | 3,846 ms |

### 2. Ablation Results (`npm run experiments`)
One-factor-at-a-time ablation on the 57 in-scope questions with live `gemini-embedding-001` (768-D):

| Config | Hit@3 (95% CI) | MRR (95% CI) | Delta MRR | Sig. Gain? | Avg ms |
|---|---|---|---|---|---|
| `baseline (hybrid, c=500, o=50, k=5)` | 1.000 `[1, 1]` | 0.9649 `[0.9298, 0.9912]` | 0.0000 | — | 1.59 |
| `chunkSize=300` | 1.000 `[1, 1]` | 0.9708 `[0.9357, 1]` | +0.0059 | No (CI overlaps) | 1.97 |
| `chunkSize=800` | 1.000 `[1, 1]` | 0.9649 `[0.9298, 0.9912]` | 0.0000 | No (CI overlaps) | 1.59 |
| `overlap=0` | 1.000 `[1, 1]` | 0.9649 `[0.9298, 0.9912]` | 0.0000 | No (CI overlaps) | 0.57 |
| `overlap=100` | 1.000 `[1, 1]` | 0.9649 `[0.9298, 0.9912]` | 0.0000 | No (CI overlaps) | 0.96 |
| `topK=3` | 1.000 `[1, 1]` | 0.9649 `[0.9298, 0.9912]` | 0.0000 | No (CI overlaps) | 0.72 |
| `topK=8` | 1.000 `[1, 1]` | 0.9649 `[0.9298, 0.9912]` | 0.0000 | No (CI overlaps) | 0.74 |
| `mode=keyword` | 1.000 `[1, 1]` | 0.9737 `[0.9386, 1]` | +0.0088 | No (CI overlaps) | 0.30 |
| `mode=semantic` | 0.9825 `[0.9474, 1]` | 0.9561 `[0.9123, 0.9912]` | -0.0088 | No (CI overlaps) | 0.54 |
| `rerank=on (MMR/Gemini)` | 1.000 `[1, 1]` | 0.9649 `[0.9298, 0.9912]` | 0.0000 | No (CI overlaps) | 452.17 |
| `multiQuery=on` | 1.000 `[1, 1]` | 0.9649 `[0.9298, 0.9912]` | 0.0000 | No (CI overlaps) | 823.16 |

- **Statistical finding:** **No statistically significant difference from baseline** (95% bootstrap CIs overlap across all variants). We retain `hybrid` (`RRF k=60`, `chunkSize=500`, `overlap=50`, `topK=5`) as the balanced default.

### 3. Performance & HNSW Scaling (`npm run benchmarks`)
- **50-query LRU cache benchmark (`40/50` hits):** Without cache `p50=0.34ms, p95=1.14ms, 1,495.8 QPS` → With cache `p50=0.01ms, p95=0.27ms, 13,553.1 QPS`.
- **Brute-Force Cosine vs pure-JS HNSW (`dim=768, k=10, M=6, efConstruction=12, efSearch=24`):**
  - `1,000` vectors: `5.236ms` brute vs `3.24ms` HNSW (`48%` recall@10)
  - `10,000` vectors: `59.219ms` brute vs `3.446ms` HNSW (`12%` recall@10)
  - `100,000` vectors: `598.042ms` brute vs `4.301ms` HNSW (`4%` recall@10)

---

## Quick Start

### Local Development (No Docker Required)
```powershell
cd server
npm install
copy .env.example .env   # Configure ADMIN_TOKEN and optional GEMINI_API_KEY
npm run build            # Builds Vite + React UI into server/public/
npm run dev              # Starts Express on http://localhost:8080
```

### Tests, Calibration, Eval & Benchmarks
```powershell
cd server
npm test                 # Vitest unit, integration, and security tests (8 files)
npm run calibrate        # Calibrate retrieval thresholds -> data/settings.json
npm run eval             # 64-question eval + 95% bootstrap CI -> eval/results.json
npm run experiments      # One-factor ablation + CI overlap check -> experiments/results.json
npm run benchmarks       # 50-query cache + 1k/10k/100k 768-D HNSW -> experiments/benchmarks.json
```

### Persistence Modes: JSON File (Default) vs MongoDB
- **Default (zero setup):** When `MONGODB_URI` is unset, data persists atomically to `server/data/documents.json`, `chunks.json`, `chat_history.json`, and `feedback.json` with 500 ms debounced writes.
- **MongoDB mode:** Set `MONGODB_URI` in `server/.env` (or via Docker) to store `Document`, `Chunk`, `ChatHistory`, and `Feedback` collections in MongoDB.

---

## Known Limitations

- **Scanned/Image-Only PDFs:** PDFs without an embedded text layer return `422 EMPTY_CONTENT`; run OCR externally before upload.
- **Pure-JS HNSW Recall at High Dimension:** The built-in `HNSWStore` with low `M=6`/`efSearch=24` exhibits low recall (`4%–48%`) on isotropic 768-D vectors; for >50k production chunks, use `Qdrant` (`QdrantAdapterStub`), `hnswlib-node`, or MongoDB Atlas Vector Search.
- **Free-Tier Gemini Quota:** `eval/runEval.js` runs LLM generation + RAGAS judges on a stratified 15-question sample in `hybrid` mode (rather than all 171 mode-question pairs) to respect the free-tier 15 RPM limit on `gemini-3.5-flash-lite`.
- **In-Memory Trace & Cache State:** `traceStore` (last 200 traces) and `answerCache` are process-local in memory and reset on server restart.
