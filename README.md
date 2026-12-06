# RAG Document Intelligence Platform (MERN + LangGraph + Gemini)

A focused **Retrieval-Augmented Generation (RAG)** application built with **Node.js, Express, `@langchain/langgraph`, MongoDB, Vite + React 19, and Google Gemini (`gemini-3.5-flash-lite` + `gemini-embedding-001` 768-D)**. It ingests PDFs, text files, and web URLs into MongoDB (`Document` metadata + `Chunk` Float32 embedding buffers), indexes them into exact cosine + Unicode Okapi BM25 hybrid retrieval (RRF), and executes a **LangGraph `StateGraph`** (`rewrite -> retrieve -> rerank -> grade -> generate -> guardrail`) with SSE streaming, structured JSON citation verification, and a 64-question evaluation harness.

---

## Architecture

```mermaid
flowchart LR
  U[Vite + React UI] -->|POST /api/ingest/files or /url| L[PDFLoader / WebLoader / TextLoader]
  L --> S[Page-Aware Splitter]
  S --> E[GeminiEmbeddings 768-D L2]
  S --> B[Unicode Okapi BM25]
  E --> DB[(MongoDB: Document + Chunk)]
  B --> DB

  U -->|POST /api/query SSE| RW[1. rewrite: Last 6 turns]
  RW --> R1[2. retrieve: Pre-filter + Cosine/BM25/RRF]
  R1 --> RR[3. rerank: Optional LLM Batch Scorer]
  RR --> G2[4. grade: Static Thresholds]
  G2 -->|No relevant chunks| REF[Deterministic Refusal]
  G2 -->|Relevant chunks| G3[5. generate: Gemini 3.5 Flash Lite + Citations]
  G3 --> G4[6. guardrail: Structured JSON + Optional verify=true]
  G4 --> TR[(Trace Store)]
  G4 --> U
```

---

## Kept & Protected Features

- **Ingestion:** Multi-file upload (`POST /api/ingest/files`, `.pdf`, `.txt`, `.md`) with per-file status (`indexed`/`duplicate`/`failed`) and SSRF-hardened URL/text ingestion (`POST /api/ingest/url`).
- **Storage:** Split MongoDB collections (`Document` metadata-only + `Chunk` with `Float32` embedding `Buffer`), scoped by `ownerId`.
- **Hybrid Retrieval:** Page-aware splitter, Gemini `gemini-embedding-001` (768-D, L2-normalized) with query-embedding LRU cache, Unicode Okapi BM25 (English stemming + Devanagari), `semantic` / `keyword` / `hybrid` (RRF `k=60` default, Weighted Alpha under Advanced), and metadata pre-filtering (`documentIds`, `pageMin`, `pageMax`, `fileTypes`).
- **Generation & Guardrails:** Grounded prompts with `<document_data>` isolation, injection line stripping, SSE streaming with abort + `replace` events, study styles (`simple`, `detailed`, `step-by-step`, `exam`) and languages (`english`, `hindi`, `hinglish`), map-reduce whole-document summary, Compare 3 Modes, and on-demand `verify: true` ("Verify answer" button) + async follow-ups.
- **Evaluation & Observability:** `eval/runEval.js` (Hit@k, MRR, nDCG@5, Refusal Accuracy with 95% bootstrap CIs), `experiments/runExperiments.js` (ablation over `chunkSize`, `topK`, `mode`, `rerank`), and `GET /api/traces` (`ADMIN_TOKEN` protected).

---

## Removed on Purpose (Scope Reduction)

| Removed Item | Why It Was Removed | How to Add It Back |
|---|---|---|
| **HNSWStore, `QdrantAdapterStub`, `runBenchmarks.js`** | Exact cosine over `<10k` chunks takes `~1-5 ms`; pure-JS HNSW (`M=6`) only achieved `4%–48%` recall@10 on 768-D vectors. Archived in [docs/future-work/hnsw/](docs/future-work/hnsw/README.md). | Add MongoDB Atlas `$vectorSearch` on `chunks` or wire `QdrantAdapterStub` behind `vectorStore`. |
| **JSON-file DB fallback & `migrateChunks.js`** | Maintaining dual Mongo/JSON wrappers in every model doubled persistence complexity and risked schema drift. | Run MongoDB locally (`docker compose up -d`) or via Atlas `MONGODB_URI`. |
| **Multi-query expansion** | Added extra LLM + embedding latency (`823 ms` avg) with zero statistically significant MRR gain (`0.9649` vs `0.9649`). | Re-add paraphrase generation in `queryRewriter.js` and fuse per-query lists with RRF. |
| **MMR rerank fallback** | Keeping two rerankers added dead paths; only LLM batch scoring (off by default) is kept. | Restore `mmrRerank` from git history if diversity-weighted reranking is needed. |
| **Answer cache** | Risked stale/unverified answers across changing configs; query-embedding LRU (`embeddingCache`) is kept. | Re-add an answer LRU keyed by `(query, config, verify, docsVersion)` or Redis. |
| **Runtime `settings.json` & `/experiments/apply-config`** | Mutating disk settings at runtime made behavior harder to reason about than static constants in [ragConfig.js](server/src/config/ragConfig.js). | Move `RAG_CONFIG` fields into a MongoDB `Settings` document if live tuning is needed. |
| **Alias routes (`/upload/file`, `/upload/text`, `/ingest/file`) & duplicate params (`top_k`, `document_id`)** | Multiple names for the same action confused clients and tests. | Use `/api/ingest/files`, `/api/ingest/url`, `topK`, and `documentIds`. |
| **Unused packages (`form-data`, `pdf-lib`, `@testing-library/react`, `jsdom`) & `esm.sh` import map** | Dead dependencies and runtime CDN imports replaced with a self-contained Vite production build. | N/A |

---

## Quick Start

### 1. Start MongoDB (Docker Compose or Atlas)
```powershell
# Local MongoDB via Docker Compose:
docker compose up -d

# Or set MONGODB_URI in server/.env to a MongoDB Atlas connection string.
```

### 2. Run Server & UI
```powershell
cd server
npm install
copy .env.example .env   # Set MONGODB_URI, ADMIN_TOKEN, and optional GEMINI_API_KEY
npm run build            # Builds Vite + React UI into server/public/
npm run dev              # Starts Express on http://localhost:8080
```

### 3. Tests & Evaluation
```powershell
cd server
npm test                 # Vitest (8 files, 38 tests) using mongodb-memory-server
npm run eval             # 64-question eval + 95% bootstrap CI -> eval/results.json
npm run experiments      # Ablation (chunkSize, topK, mode, rerank) -> experiments/results.json
```

### 4. API Quick Examples (`curl`)
```bash
# Ingest file(s)
curl -X POST http://localhost:8080/api/ingest/files \
  -H "x-gemini-key: YOUR_KEY" \
  -F "files=@sample.pdf"

# Ingest URL or text
curl -X POST http://localhost:8080/api/ingest/url \
  -H "Content-Type: application/json" \
  -H "x-gemini-key: YOUR_KEY" \
  -d '{"content":"https://example.com/article"}'

# Query (verify=false by default; pass verify=true for RAGAS judge + followUps)
curl -X POST http://localhost:8080/api/query \
  -H "Content-Type: application/json" \
  -H "x-gemini-key: YOUR_KEY" \
  -d '{"question":"What does ERR-4096 mean?","mode":"hybrid","topK":5,"verify":false}'
```
