# RAG Document Intelligence Platform — 40 Interview Q&As

1. **Why did you build a hybrid RAG pipeline instead of vector-only search?**
   Dense embeddings capture paraphrases but miss exact identifiers (`ERR-4096`, `k1=1.5`). In our 20-question eval, semantic-only got `Hit@1=0.75, MRR=0.850`, whereas hybrid RRF (`k=60`) achieved `Hit@1=0.95, MRR=0.975, Hit@5=1.00`.

2. **How did you choose `chunkSize=500` and `overlap=50`?**
   We ran an ablation in `npm run experiments`: `chunkSize=500, overlap=50` achieved `MRR=0.975, Hit@3=1.00` with ~656 tokens/answer, balancing precision against context cost.

3. **What happened in your ablation when `chunkSize=300` vs `800`?**
   Smaller chunks (`300`) risk splitting multi-sentence answers; larger chunks (`800`) dilute embedding vectors and raise token usage per answer. One-factor-at-a-time ablation quantifies this exact MRR/token/latency trade-off.

4. **Why use `overlap=50` instead of `0`?**
   Zero overlap risks cutting a key fact across two chunks. A 10% (`50`-char) sliding window preserves boundary continuity without inflating index size.

5. **How do you preserve PDF page numbers during chunking?**
   `PDFLoader` hooks `pdf-parse`'s `pagerender` callback to extract `{ pageNumber, text }[]` per page, and `RecursiveCharacterTextSplitter.splitPages()` attaches `page` to every chunk.

6. **Why did `pdf-parse` fail on small PDFs in Node 26 and how did you fix it?**
   `pdf-parse` (`pdf.js v1.10.100`) threw `bad XRef entry` on `<32KB` PDFs when passed a Node `Buffer` directly; wrapping it in `new Uint8Array(buffer)` fixed parsing across all PDF sizes.

7. **What is the difference between Cosine Similarity, Dot Product, and L2 distance?**
   Cosine measures vector angle (`(A·B)/(||A||·||B||)`), making it scale-invariant. Dot product depends on vector magnitude (equal to cosine only for unit vectors). L2 measures Euclidean distance.

8. **How does your Okapi BM25 implementation work?**
   `BM25Index` tokenizes text, strips stopwords, tracks term frequency (`tf`), document frequency (`df`), and average chunk length (`avgdl`), using `k1=1.5` and `b=0.75`.

9. **Why Reciprocal Rank Fusion (`k=60`) vs Weighted linear fusion?**
   Cosine is bounded `[0, 1]` while BM25 is unbounded. RRF (`sum(1 / (60 + rank))`) fuses heterogeneous rankers without score calibration; weighted fusion (`alpha * sem_norm + (1 - alpha) * bm25_norm`) uses min-max normalization for explicit domain tuning.

10. **What is the benefit and cost of re-ranking (`topN=20 -> topK=5`)?**
    Re-ranking improves precision/diversity on top candidates (via batched Gemini scoring or MMR `lambda=0.7` fallback) at the cost of extra latency (in our ablation, `0.35ms` vs `0.26ms` offline; ~300–600ms with an LLM call).

11. **How does Maximal Marginal Relevance (MMR) work?**
    MMR greedily picks chunks maximizing `lambda * relevance - (1 - lambda) * maxSimilarityToSelected`, eliminating near-duplicate passages from the same paragraph.

12. **Why is `GRADE_DOCUMENTS` needed before generation?**
    Even an irrelevant query gets rank-1 RRF score `0.50`. `GRADE_DOCUMENTS` inspects underlying semantic (`>=0.28`) and BM25 (`>=1.8`) signals to block noise before calling the LLM.

13. **How do you measure Faithfulness vs Answer Relevancy (RAGAS-style)?**
    Faithfulness splits the answer into claims and scores `supported / total` against retrieved chunks (temp `0`, JSON judge). Answer Relevancy scores how directly the answer addresses the question (`0–1`).

14. **How do you compute Context Precision and Context Recall?**
    Using the labelled gold `(file, page)` in `eval/dataset.json`: Context Precision is `relevant_retrieved / total_retrieved`, and Context Recall is `1` if the gold page appears in top-k (`0` otherwise).

15. **How can you evaluate a RAG system when you do NOT have labelled ground-truth pages?**
    Use reference-free metrics: LLM-as-judge Faithfulness, Answer Relevancy, and Context Relevance (scoring chunk usefulness), plus synthetic QA generation from random chunks and user thumbs-up/down telemetry.

16. **How do you handle multi-turn follow-up questions?**
    `rewriteFollowUpQuery` takes the last 6 conversation turns and rewrites ambiguous follow-ups (e.g., `"what about its disadvantages?"`) into a standalone query before retrieval, displaying `"Searched for: ..."` in the UI.

17. **What does Multi-Query expansion do?**
    `expandMultiQuery` generates 2–3 paraphrases of the query, retrieves for each, and fuses results via RRF—boosting recall on vocabulary-mismatched queries at the cost of extra retrieval/embedding work.

18. **Why apply metadata filters (`documentIds`, `pageMin`, `pageMax`, `fileTypes`) BEFORE scoring?**
    Pre-filtering shrinks the candidate pool before cosine/BM25 scoring, guaranteeing exact `topK` results within the filter rather than post-filtering and ending up with 0–1 chunks.

19. **How do you control hallucinations in generation?**
    Three layers: (1) `GRADE_DOCUMENTS` drops weak chunks, (2) strict grounding prompt + citation requirement `[file, p.X]`, and (3) post-generation faithfulness check (`< 0.7` triggers one stricter retry, else deterministic refusal).

20. **How do you defend against indirect prompt injection inside PDFs or web pages?**
    `sanitizeChunkText` strips instruction-like lines (`ignore previous instructions`, `override safety`, etc.), and `formatContextExcerpts` isolates chunks in `<document_data>` delimiters treated strictly as untrusted data.

21. **What failure modes did your Failure Analysis uncover?**
    In offline deterministic mode (`eval/results.json`), `wrongly_refused` (9 cases across modes where lexical/projection thresholds were strict) and `wrongly_answered` (2 cases in keyword/hybrid where common words matched out-of-scope queries before LLM guardrail) were the dominant failure types—zero `retrieval_miss` in hybrid/keyword!

22. **Explain your caching strategy and measured speedup.**
    Two LRU caches: query embedding cache (`embeddingCache`) and full-answer cache keyed by `(normalizedQuery, configHash, docsVersion)` (`answerCache`). In our 50-query benchmark (`10` unique queries), caching cut `p50` from `0.45ms` to `0.01ms` and raised throughput from `1,768.5` to `7,173.7 QPS` (~4x).

23. **How do you invalidate the answer cache when documents change?**
    `vectorStore.docsVersion` increments on every `add()` or `delete()`, and `docsVersion` is part of the SHA-256 answer cache key, so stale answers are never served after ingest/delete.

24. **How do you reduce perceived latency for users?**
    `POST /api/query` streams tokens via Server-Sent Events (`generateContentStream`) and reports `timeToFirstToken` (TTFT) separately from total latency.

25. **Compare Brute-Force Cosine vs HNSW in your scaling benchmark.**
    At `1k` vectors: `0.748ms` brute vs `0.906ms` HNSW (`93%` recall@10). At `10k`: `10.621ms` vs `1.377ms` (`83%` recall). At `100k`: `130.465ms` vs `3.254ms` (**40x faster**, `73%` recall).

26. **Why did HNSW recall@10 drop from 93% (1k) to 73% (100k)?**
    We used `M=6, efConstruction=12, efSearch=24` for fast pure-JS construction. Increasing `M` (to `16–32`) and `efSearch` (to `64–128`) trades higher memory/latency for `>95%` recall@10.

27. **How would you swap InMemoryVectorStore for Qdrant or pgvector?**
    Both implement `VectorStoreInterface` (`add(chunks)`, `search(vec, k, filter)`, `delete(docId)`). We already include `QdrantAdapterStub` showing the exact drop-in swap path.

28. **What happens if you change the embedding model (e.g., 768-dim to 3072-dim)?**
    Vectors from different models live in incompatible spaces. You must re-chunk/re-embed all stored documents and rebuild the vector index (our `experiments` script keys its embedding cache by `(chunkHash, model)` to prevent mixing).

29. **How do you handle multilingual (English / Hindi / Hinglish) answers?**
    Prompt templates condition the generation language (`English`, `Hindi` Devanagari, or `Hinglish`) while keeping `[file, p.X]` citations and grounding rules unchanged. For cross-lingual queries, `gemini-embedding-001` maps multilingual semantics into a shared space.

30. **How do you estimate and control API cost?**
    We read Gemini `usageMetadata` (`promptTokenCount`, `candidatesTokenCount`) and compute `estimatedCost` per query (`~$0.10/1M` input, `$0.40/1M` output for `gemini-3.5-flash-lite`), skip embeddings in `keyword` mode, and batch embeddings (`20` chunks/call) with LRU caching.

31. **How do you handle Gemini rate limits (`429`) and transient `5xx` errors?**
    `GeminiEmbeddings._withRetry` batches 20 chunks per request and retries `429`/`5xx` with exponential backoff (`500ms * 2^attempt`, up to 3 retries).

32. **Why did you add Request Traces (`GET /api/traces/:id`)?**
    In production RAG, debugging a bad answer requires seeing whether retrieval missed, grading dropped the right chunk, or the LLM hallucinated. Storing the last 200 traces with `traceId` + `pino` logs makes every answer auditable.

33. **How did you fix the `"Unexpected token '<', <!DOCTYPE"` upload bug?**
    Checked `Content-Type` before `res.json()` in `src/lib/api.js`, mounted `/api` routes and JSON 404 **before** static/SPA fallback, mapped all `MulterError` codes (`413`/`400`/`415`) in global JSON error middleware, and wrapped all async handlers.

34. **How does multi-file upload handle partial failures?**
    `POST /api/ingest/files` (`multer.array('files', 10)`, `20MB` each) processes files sequentially to respect rate limits and isolates each file in `try/catch/finally`, returning per-file `indexed`, `duplicate`, or `failed` statuses.

35. **How do you prevent duplicate document uploads?**
    We compute SHA-256 `contentHash` on the raw buffer/text and check `DocumentModel.findOne({ contentHash })` before chunking or calling the embedding API.

36. **How does persistence work without requiring Docker?**
    `connectDatabase()` connects to `MONGODB_URI` (local MongoDB or Atlas) when set, and otherwise falls back cleanly to `server/data/store.json`, reloading chunks and rebuilding the BM25/vector index on boot.

37. **How does `DELETE /api/documents/:id` keep indexes consistent?**
    It deletes the document from MongoDB/disk store AND calls `vectorStore.removeDocument(id)` to purge both the vector map and BM25 `df`/`totalLength` stats, and bumps `docsVersion` to invalidate cached answers.

38. **What happens in your architecture at 1,000,000 documents?**
    Replace in-memory linear scan with sharded **Qdrant** or **MongoDB Atlas Vector Search** (HNSW), offload ingestion to an async worker queue (**BullMQ + Redis**), use Redis for distributed embedding/answer caching, and stream `pino` logs/traces to OpenTelemetry/Datadog.

39. **Why not use `chunkSize=2000` to fit more context in fewer chunks?**
    Larger chunks mix unrelated topics into one embedding vector, reducing cosine similarity for specific questions and increasing irrelevant tokens sent to the LLM.

40. **What are the main limitations of the current system?**
    No OCR for scanned image-only PDFs, in-memory BM25/vector store is single-node (`~50k–100k` chunks practical ceiling), and HNSW is benchmarked synthetically rather than wired as the live hybrid store when `N > 10k`.
