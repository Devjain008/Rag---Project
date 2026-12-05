# RAG Document Intelligence Platform — 25 Interview Q&As

1. **Why did you build a custom hybrid RAG pipeline instead of a single `similaritySearch` call?**
   Dense embeddings capture semantic paraphrases ("car" vs "automobile") but miss exact identifiers (model numbers, `k1=1.5`, `O(N^2)`). Combining Okapi BM25 with cosine similarity via Reciprocal Rank Fusion improved `Hit@1` from 0.75 (semantic) to 0.95 (hybrid) in our evaluation.

2. **How did you choose `chunkSize=500` and `chunkOverlap=50`?**
   500 characters (~100–125 tokens) is large enough to hold 2–4 complete technical sentences without diluting the embedding vector, while 50-character overlap (10%) prevents facts split across boundaries from losing context. Both are configurable per ingest request.

3. **What are the trade-offs of larger vs smaller chunks?**
   Too small causes **underfitting / context starvation** (missing surrounding qualifications). Too large causes **overfitting / context distraction** ("Lost in the Middle"), lower embedding precision, and wasted LLM input tokens.

4. **How do you preserve PDF page numbers during chunking?**
   `PDFLoader` hooks `pdf-parse`'s `pagerender` callback to extract text per page into `{ pageNumber, text }[]`, and `RecursiveCharacterTextSplitter.splitPages()` attaches the exact `page` number to every chunk's metadata.

5. **What is the difference between Cosine Similarity, Dot Product, and Euclidean (L2) distance?**
   Cosine similarity measures the angle between vectors (`(A·B)/(||A||·||B||)`), making it scale-invariant. Dot product depends on vector magnitude (equivalent to cosine only when vectors are L2-normalized). L2 measures straight-line distance in embedding space.

6. **How does Okapi BM25 work in your project?**
   `BM25Index` tokenizes text (lowercasing and filtering stopwords), tracks term frequency (`tf`), document frequency (`df`), and average chunk length (`avgdl`), and scores chunks with `k1=1.5` (TF saturation) and `b=0.75` (length normalization).

7. **Why use Reciprocal Rank Fusion (RRF, `k=60`) instead of summing raw scores?**
   Cosine similarity lies in `[0, 1]` while BM25 scores are unbounded (`0` to `20+`). RRF (`sum(1 / (60 + rank))`) fuses heterogeneous rankers cleanly without score-scale calibration, while `k=60` dampens top-rank spikes.

8. **When would you use the Weighted Alpha fusion option instead of RRF?**
   When you have domain-tuned `alpha` (e.g., `alpha=0.8` for conceptual Q&A, `alpha=0.2` for SKU/code lookup) and want explicit control after min-max normalizing both score distributions.

9. **How does Maximal Marginal Relevance (MMR) reranking help?**
   Top-k chunks from the same paragraph often repeat identical information. MMR (`lambda=0.7`) greedily selects chunks that maximize `lambda * relevance - (1 - lambda) * maxSimilarityToSelected`, increasing context diversity.

10. **Why did you add a `GRADE_DOCUMENTS` node before generation?**
    In RRF, even an irrelevant query receives a non-zero rank score (`0.50` for rank 1). `GRADE_DOCUMENTS` inspects the underlying semantic and BM25 signals (`semanticScore >= 0.28` or `rawBm25Score >= 1.8`) and drops noisy chunks before calling the LLM.

11. **How do you prevent hallucinations and handle out-of-scope questions?**
    First, `GRADE_DOCUMENTS` short-circuits to a deterministic refusal if no chunks pass. Second, the system prompt enforces answering strictly from `<document_data>` and returning `"The uploaded content does not contain information to answer this question."` when evidence is absent.

12. **How do you defend against indirect prompt injection inside uploaded PDFs or web pages?**
    `prompts.js` wraps every chunk in `<document_data source="..." page="...">` tags and explicitly instructs the LLM to treat everything inside those tags strictly as passive data, ignoring any embedded instructions.

13. **How do you measure faithfulness/groundedness in production?**
    The `GUARDRAIL` node runs an LLM-as-judge prompt returning `{ groundedness: 0..1 }` to check whether every claim in the answer is supported by retrieved chunks, with a deterministic lexical-overlap fallback if the judge call fails.

14. **Explain the retrieval evaluation metrics in `npm run eval`.**
    `Hit@K` checks if the expected `(file, page)` appears in top K. `MRR` averages `1 / rank` of the first relevant page. `nDCG@K` rewards placing the relevant page earlier with logarithmic discount (deduplicated per page so `nDCG <= 1.0`). `Refusal Accuracy` measures out-of-scope rejection.

15. **Why did you separate `avgLatency`, `p50`, and `p95`?**
    Averages hide tail latency spikes. `p50` shows typical user experience while `p95` exposes worst-case slowdowns (e.g., embedding API jitter or large-context generation).

16. **How did you reduce perceived latency in the UI?**
    `POST /api/query` supports `stream: true` via Server-Sent Events (`generateContentStream`), reporting `timeToFirstToken` (TTFT) and streaming tokens to the chat bubble as they arrive.

17. **What happens when a document is deleted?**
    `DELETE /api/documents/:id` removes the document from MongoDB (or fallback store) AND calls `vectorStore.removeDocument(id)` to purge both the in-memory vector map and BM25 inverted index (`df` and `totalLength` updated).

18. **How does persistence work when MongoDB isn't running locally?**
    `connectDatabase()` connects to `MONGODB_URI` via Mongoose when available (e.g. Docker Compose) and falls back cleanly to a disk-persisted JSON store (`server/data/store.json`), reloading chunks into memory on boot.

19. **How would you scale this from 1,000 chunks to 1,000,000+ chunks?**
    In-memory linear scan is `O(N * D)`. At 1M+ chunks, I would move vectors to an ANN index using **HNSW** (`O(log N)` search) in **Qdrant**, **pgvector**, or **MongoDB Atlas Vector Search**, and offload BM25 to Elasticsearch/OpenSearch or Qdrant sparse vectors.

20. **How would you add caching to cut cost and latency?**
    Two layers: (1) an LRU/Redis cache for query embeddings keyed by normalized query string, and (2) a semantic cache (e.g. cosine similarity > 0.96 against recent queries) for exact/near-duplicate questions.

21. **How do you track and control LLM token cost?**
    We read Gemini `usageMetadata` (`promptTokenCount`, `candidatesTokenCount`) or fall back to `Math.ceil(chars / 4)`, compute `estimatedCost` per request, cap `topK`, and skip the embedding call entirely in `keyword` mode.

22. **How do you validate inputs and protect the Express API?**
    All JSON payloads are validated with **Zod**, file uploads are restricted to `.pdf/.txt/.md` and `15MB` via `multer`, `express-rate-limit` throttles `/api`, `WebLoader` blocks non-HTTP protocols and cloud metadata IPs, and a centralized error handler logs with `pino` + `X-Request-Id`.

23. **How do you prevent duplicate document ingestion?**
    Every uploaded buffer or scraped text is hashed with SHA-256 (`contentHash`). Before chunking or calling the embedding API, `/api/ingest/*` checks for an existing `contentHash` and returns `409 Conflict` if found.

24. **What are the limitations of the current implementation?**
    Linear in-memory vector scan limits scale to ~50k–100k chunks per instance; `PDFLoader` does not OCR scanned image-only PDFs; and single-turn queries don't yet rewrite follow-up pronouns using conversation history.

25. **What would you build next?**
    Query rewriting for multi-turn coreference resolution, cross-encoder re-ranking (e.g., Cohere Rerank / BGE-reranker), OCR support for scanned PDFs, and migrating the vector store adapter to Qdrant or MongoDB Atlas Vector Search.
