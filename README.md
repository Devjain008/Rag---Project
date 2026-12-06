# DocAsk — Study Assistant for Documents

## What it is

DocAsk is a retrieval-augmented study assistant built with **Node.js, Express, MongoDB, LangGraph (`@langchain/langgraph`), React/Vite, and Google Gemini (`gemini-3.5-flash-lite` + `gemini-embedding-001`, 768 dimensions)**.

You can upload `.pdf`, `.txt`, or `.md` files (or ingest a web URL), ask questions in English, Hindi, or Hinglish, switch between simple, detailed, step-by-step, or exam-style answers (2, 5, or 10 marks), open the exact source page for any citation, and run side-by-side retrieval comparisons.

---

## Why I built it

I wanted a small, explainable project where I could trace every step between a user's question and the final answer—and measure whether each retrieval or guardrail change actually helped. Instead of adding every possible feature, I kept only the parts I can explain clearly, test automatically, and measure with confidence intervals.

---

## Screenshots

| Empty Chat (1280px, Dark) | Search Settings (1280px, Light) |
|---|---|
| ![Chat empty state](docs/screenshots/chat-empty-1280-dark.png) | ![Search settings popover](docs/screenshots/settings-1280-light.png) |

| Compare Modes (1280px, Dark) | Evaluation Overview (1280px, Dark) |
|---|---|
| ![Compare modes](docs/screenshots/compare-1280-dark.png) | ![Evaluation overview](docs/screenshots/evaluation-1280-dark.png) |

---

## Architecture

```mermaid
flowchart LR
  U[React + Vite UI] -->|POST /api/ingest/files or /url| L[PDFLoader / WebLoader / TextLoader]
  L --> S[Boundary-Aware Page Splitter]
  S --> E[GeminiEmbeddings 768-D L2]
  S --> B[Unicode Okapi BM25]
  E --> DB[(MongoDB: Document + Chunk)]
  B --> DB

  U -->|POST /api/query SSE| RW[1. rewrite: follow-ups only]
  RW --> R1[2. retrieve: Cosine / BM25 / RRF]
  R1 --> RR[3. rerank: optional batch scorer]
  RR --> G2[4. grade: calibrated thresholds]
  G2 -->|No relevant chunks| REF[Deterministic refusal]
  G2 -->|Relevant chunks| G3[5. generate: Gemini + citations]
  G3 --> G4[6. guardrail: JSON + optional verify]
  G4 --> TR[(Trace store)]
  G4 --> U
```

---

## Setup (5 commands)

```bash
git clone https://github.com/Devjain008/Rag---Project.git
cd Rag---Project/server
cp .env.example .env   # add GEMINI_API_KEY and MONGODB_URI
npm install && npm run build
npm start              # http://localhost:8080
```

Or with Docker Compose (runs `app` + private `mongo` without publishing port `27017`):

```bash
docker compose up --build
```

---

## Measured Results

Evaluated on **124 questions** (66 paraphrased / 53.2%, 14 multi-page / 11.3%, 14 out-of-scope / 11.3%, including 5 prompt-injection cases) across **5 PDFs (150 pages, 402 chunks)** including a near-duplicate distractor document (`distributed_systems_notes_distractor.pdf`), using `gemini-embedding-001` (768-D) and `gemini-3.5-flash-lite` on `2026-12-06`:

| Mode | Hit@1 | Hit@3 (95% CI) | MRR (95% CI) | nDCG@5 | Faithfulness | Refusal Acc | Ret p95 | E2E p95 |
|---|---|---|---|---|---|---|---|---|
| **semantic** | 91.8% | 98.2% [95.5%, 100.0%] | 0.951 [0.918, 0.978] | 0.964 | — | 100.0% | 4.08 ms | — |
| **keyword** | 90.0% | 100.0% [100.0%, 100.0%] | 0.946 [0.912, 0.976] | 0.970 | — | 100.0% | 2.97 ms | — |
| **hybrid** | **92.7%** | **100.0% [100.0%, 100.0%]** | **0.964 [0.941, 0.986]** | **0.980** | **98.2%** | **100.0%** | 7.56 ms | 3182 ms |

- **Failure analysis (124-question run):** 0 wrongly refused, 0 unfaithful generations, 0 wrongly answered out-of-scope/injection queries. The only 2 misses occurred in `semantic` mode (`q90` retrieval miss, `q109` ranked below distractor), both resolved by `hybrid` RRF.
- **Fixing `q02`, `q04`, `q21`:** Previously `q02` and `q04` were wrongly refused (`faithfulness: 0.67` and `0.50`) because the faithfulness prompt penalized inline `[file, p.X]` citation brackets, and `q21` missed p.4 in semantic mode. Updating `buildFaithfulnessPrompt` and enriching the Raft log-replication operational guarantee fixed all three (`Hit@3 = 1.0`, `MRR = 1.0`, `faithfulness = 1.0`).
- **How to generate results:** Run `npm run calibrate`, `npm run eval`, and `npm run experiments` inside `server/` with a valid `GEMINI_API_KEY`.
- **Why LLM reranking is off by default:** On our 64-question ablation (`experiments/results.json`), enabling LLM reranking produced `Hit@3 = 1.000, MRR = 0.9649` (identical to baseline `Hit@3 = 1.000, MRR = 0.9649`) while adding an extra LLM round-trip.

---

## Limitations

- **In-memory vector scan:** `vectorStore` loads `Chunk` embeddings from MongoDB into memory at startup. This is fast (~4–8 ms) for `<10k` chunks, but would need an external vector index (such as MongoDB Atlas `$vectorSearch`) for larger corpora.
- **Scanned PDFs:** `pdf-parse` extracts embedded text only; image-only PDFs return a `422 EMPTY_CONTENT` error unless OCR is run beforehand.
- **Free-tier Gemini quotas:** Running full multi-config embedding ablations (`npm run experiments` at `chunkSize=300`) can hit Gemini free-tier embedding rate limits (`429`).

---

## What I would do next

1. Add MongoDB Atlas `$vectorSearch` behind `vectorStore` when chunk count grows beyond `10k`.
2. Add OCR preprocessing (Tesseract) for scanned lecture notes.
3. Persist request traces in a capped MongoDB collection instead of an in-memory ring buffer.
