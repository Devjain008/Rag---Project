# 5-Minute Interview Demo Script

**Goal:** Show an interviewer an end-to-end, evidence-backed RAG system—from ingestion and hybrid retrieval to ablation experiments, failure analysis, and request tracing.

---

### Minute 0:00 – 1:00 | Setup & Multi-File Ingestion
- **Click:** Open `http://localhost:8080`. Point out the **Gemini key: Connected** status in the top bar (loaded from `server/.env`).
- **Click:** Open **Documents** tab, drag-and-drop `server/tests/fixtures/OS_Lab_Manual_Test.pdf` (plus a `.txt` or `.md` file), and click **Upload all**.
- **Talking Point:** *"Each PDF page is extracted individually via `PDFLoader` so every chunk retains its exact page number. Files are hashed (SHA-256) to skip duplicates, split with 500/50 overlap, batched in 20-chunk embedding requests with exponential backoff, and indexed into both our cosine vector store and Okapi BM25 inverted index."*

### Minute 1:00 – 2:15 | Hybrid Query, Citations & Traceability
- **Click:** Switch to **Chat**. Ask: `"What does ERR-4096 mean?"`
- **Click:** Click the `[OS_Lab_Manual_Test.pdf - p. 7]` citation chip to open the **Source passage** drawer, then click **Trace**.
- **Talking Point:** *"Exact error codes like `ERR-4096` are where pure vector search struggles and BM25 shines. RRF (`k=60`) fuses both rankers. The Trace drawer shows every stage timing, semantic/BM25/fused scores, grading decision, and exact prompt sent."*

### Minute 2:15 – 3:15 | Study Mode, Follow-Up Rewrite & Guardrails
- **Click:** Switch the style selector to **Exam answer -> 5 marks**, language to **Hinglish** (or **English**), and ask a follow-up: `"What about its causes?"` -> observe `"Searched for: ..."`.
- **Click:** Ask an out-of-scope question: `"What is the Prime Minister of India?"`
- **Talking Point:** *"The rewrite node resolves pronouns from the last 6 turns before retrieval. For out-of-scope queries, `GRADE_DOCUMENTS` and the faithfulness threshold (`0.7`) trigger a deterministic refusal instead of hallucinating."*

### Minute 3:15 – 4:15 | Experiments & Evaluation (Defending Design Choices)
- **Click:** Open **Experiments** tab -> show the ablation table and **"Set as default config"** button.
- **Click:** Open **Evaluation** tab -> show RAGAS generation metrics, **Failure Analysis** breakdown, 50-query cache benchmark, and 1k/10k/100k HNSW scaling table.
- **Talking Point:** *"Instead of guessing chunk size=500 or RRF, I ran one-factor-at-a-time ablations over chunk size, overlap, topK, mode, reranking, and multi-query, and measured brute-force vs HNSW up to 100k vectors (`130.5ms` brute force vs `3.25ms` HNSW, ~40x speedup)."*

### Minute 4:15 – 5:00 | Live Demo Mode & Pipeline Inspector
- **Click:** Open **Demo** tab -> click **Run query** on #6 (**Prompt-Injection Defense**) and **Compare modes side-by-side**.
- **Talking Point:** *"Retrieved text is sanitized and wrapped in `<document_data>` delimiters so malicious instructions inside a PDF cannot hijack the assistant."*
