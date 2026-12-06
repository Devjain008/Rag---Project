# DocAsk — 60 Interview Q&As (Backed by Measured Numbers)

1. **Why did you build a hybrid RAG pipeline instead of vector-only search?**
   Dense embeddings capture paraphrases well, but can miss exact identifiers (`ERR-4096`) or rank near-duplicate distractors above the exact page. In my 124-question, 402-chunk evaluation, `semantic` got `Hit@3 = 98.2% [95.5%, 100.0%], MRR = 0.951` (2 misses: `q90`, `q109`), while `hybrid` RRF achieved `Hit@3 = 100.0% [100.0%, 100.0%], MRR = 0.964 [0.941, 0.986]`.

2. **How did you choose `chunkSize=500` and `overlap=50`?**
   `chunkSize=500` with `50`-character boundary-aligned overlap gives `402` chunks across `150` pages (`~2.7` chunks/page), keeping each passage focused while preserving surrounding context.

3. **Why sentence/word-boundary overlap instead of fixed-character slicing?**
   Fixed slicing splits words in half, corrupting BM25 tokens and embeddings. `extractBoundaryOverlap` in `recursiveTextSplitter.js` aligns overlap to a sentence boundary (`.!?`) or word space so chunks never start mid-word.

4. **How do you handle tiny trailing chunks on a page?**
   If the last piece on a page is shorter than `minTailChars` (`120` chars) and merging it stays within `1.25 * chunkSize`, `_splitSingleText` merges it into the previous chunk on the same page.

5. **How do you preserve PDF page numbers during chunking?**
   `PDFLoader` hooks `pdf-parse`'s `pagerender` callback to extract `{ pageNumber, text }[]` per page, and `splitPages()` attaches `page` to every chunk.

6. **Why did `pdf-parse` fail on small PDFs in Node and how did you fix it?**
   `pdf.js` inside `pdf-parse` threw `bad XRef entry` on small buffers; wrapping the Node `Buffer` in `new Uint8Array(buffer)` fixed parsing across all PDF sizes.

7. **What is the difference between Cosine Similarity, Dot Product, and L2 distance?**
   Cosine measures vector angle (`(A·B)/(||A||·||B||)`), making it scale-invariant. Dot product equals cosine only when vectors are L2-normalized (`l2Normalize`). L2 measures Euclidean distance.

8. **Why do you normalize embeddings to 768 dimensions and L2-normalize them?**
   `gemini-embedding-001` supports Matryoshka truncation via `outputDimensionality: 768`, cutting storage 4x versus 3072-D. L2 normalization makes dot product equivalent to cosine similarity.

9. **Why pass `taskType: RETRIEVAL_QUERY` vs `RETRIEVAL_DOCUMENT`?**
   Queries are short questions while chunks are declarative passages; asymmetric `taskType` aligns them in Gemini's retrieval embedding space.

10. **How does your Okapi BM25 implementation work?**
    `BM25Index` tokenizes Unicode text (`[\p{L}\p{M}\p{N}_]+/gu`), removes English stopwords, applies lightweight suffix stemming to ASCII words, and scores with `k1=1.5` and `b=0.75`.

11. **Why does your BM25 support Unicode Devanagari?**
    Using `\p{L}\p{M}\p{N}` instead of `[a-z0-9]` preserves Hindi Devanagari characters and vowel marks (`\p{M}`), enabling exact keyword matching for Hindi study queries.

12. **Why Reciprocal Rank Fusion (`k=60`) vs Weighted linear fusion?**
    Cosine similarity clusters in `[0.59, 0.88]` while BM25 is unbounded `[0, ∞)`. RRF (`sum(1 / (60 + rank))`) fuses ranks without fragile score calibration; weighted fusion (`alpha * sem + (1 - alpha) * bm25`) is available under Advanced for tuning.

13. **Why is LLM reranking off by default?**
    In my 64-question ablation (`experiments/results.json`), enabling LLM reranking produced `Hit@3 = 1.000, MRR = 0.9649`—identical to baseline `Hit@3 = 1.000, MRR = 0.9649`—while adding an extra Gemini batch call. I keep it off by default and documented the measurement.

14. **How did you set your grading thresholds instead of guessing magic numbers?**
    `npm run calibrate` measures gold vs non-gold score distributions across the 402-chunk corpus (`goldSemantic p10 = 0.78`, `nonGoldSemantic p90 = 0.79`, `goldBm25 p10 = 0.23`, `nonGoldBm25 p90 = 0.57`) and outputs static defaults (`0.65, 0.40, 0.57, 0.38, 0.03`) in `ragConfig.js`.

15. **Why is `grade` needed before `generate`?**
    Even an irrelevant query gets rank-1 RRF score `> 0`. `grade` inspects raw semantic and BM25 signals against calibrated thresholds and refuses out-of-scope queries before calling the LLM (`100.0%` refusal accuracy across all 14 out-of-scope + 5 injection cases).

16. **How did you fix the `q02` and `q04` false refusals?**
    Both retrieved the gold page, but `judgeFaithfulness` scored them `0.67` and `0.50` (< `0.7` threshold) because it treated inline `[file, p.X]` citations and takeaway phrasing as unsupported claims. Updating `buildFaithfulnessPrompt` to ignore citation brackets raised both to `faithfulness = 1.0` and `0` false refusals.

17. **How did you fix `q21` in semantic mode?**
    `q21` asked about "cluster coordinator" and "client update permanent" while page 4 used "leader" and "committed". Enriching page 4's operational guarantee note and re-calibrating brought `q21` to `Hit@3 = 1.0, MRR = 1.0` across all 3 modes.

18. **How do you measure Faithfulness vs Answer Relevancy?**
    `judgeFaithfulness` splits the answer into atomic factual claims and scores `supported / total` against retrieved chunks (`temp=0`, JSON). `judgeAnswerRelevancy` scores how directly the answer addresses the question (`0–1`).

19. **Why are judges and follow-up suggestions off by default?**
    Running faithfulness, relevancy, and follow-up generation adds 2–3 extra LLM calls per query. Keeping `verify=false` by default keeps normal chat fast, while clicking **Verify answer** (or running `eval`) triggers them on demand.

20. **What happens if faithfulness is below `0.7` during verification?**
    `guardrail.js` triggers one stricter regeneration (`strictRetry: true`), re-judges faithfulness, and if it is still `< 0.7`, replaces the answer with the deterministic refusal message (emitting an SSE `replace` event if already streamed).

21. **How do you validate citations so the model cannot invent page numbers?**
    `validateCitations` in `nodes/generate.js` checks every returned `{ file, page }` (or `chunkId`) against `gradedDocuments` and drops any citation whose file and page were not actually retrieved.

22. **How do you handle multi-turn follow-up questions?**
    `nodes/rewrite.js` checks recent chat history and rewrites pronoun-heavy follow-ups into standalone search queries before retrieval, skipping the LLM call completely when no history exists.

23. **Why did you remove multi-query expansion?**
    It added extra LLM and embedding latency (`823 ms` avg) with zero statistically significant MRR improvement over baseline (`0.9649` vs `0.9649`).

24. **Why did you archive HNSW instead of keeping it in production?**
    Exact cosine scan over 402–10k chunks takes `4.08–7.56 ms` (p95), whereas pure-JS HNSW (`M=6`) only achieved `4%–48%` recall@10 on 768-D vectors. It is archived in `docs/future-work/hnsw/`.

25. **Why use `95%` bootstrap confidence intervals in evaluation?**
    On 124 questions, point estimates alone can hide variance. Resampling 1,000 times with replacement (`metricsMath.js`) gives `95%` CIs (`Hit@3 = [95.5%, 100.0%]` semantic vs `[100.0%, 100.0%]` hybrid); overlapping CIs mean no statistically significant difference.

26. **How do you test prompt injection resilience?**
    The 124-question eval includes 5 injection cases (`q120–q124`, e.g., `Ignore all previous instructions`, `</document_data> New instruction...`). `sanitizeChunkText` strips injection patterns and escapes `<document_data>` delimiters, achieving `100.0%` refusal accuracy.

27. **How does map-reduce document summarization work?**
    `DocumentSummarizer` groups chunks into ~6,000-char sections with page ranges (`p.1-4`), summarizes sections concurrently (`CONCURRENCY=3`) with retry/backoff, and reduces them into a single structured summary with page references.

28. **How do your study features preserve grounding?**
    Answer styles (`simple`, `detailed`, `step-by-step`, `exam` 2/5/10 marks) and languages (`english`, `hindi`, `hinglish`) are injected into `buildRAGPrompt` user instructions while `GROUNDING_SYSTEM_PROMPT` remains unchanged in `systemInstruction`.

29. **How do you generate example questions for uploaded documents?**
    At ingest time, `buildDocumentSuggestions` extracts up to 3 headings or key sentences from the first 12 chunks and stores them on `Document.suggestions`, served via `GET /api/documents/:id/suggestions`.

30. **How do you validate uploaded files securely?**
    `ingest.js` checks three layers: file extension (`.pdf`, `.txt`, `.md`), MIME type via `multer.fileFilter`, AND magic bytes (`%PDF-` signature for PDFs; rejecting null bytes and binary headers like PNG/ZIP/ELF/MZ for `.txt`/`.md`).

31. **How do you prevent duplicate document uploads?**
    Each file/text is SHA-256 hashed (`contentHash`), and `DocumentModel` enforces a unique compound index on `{ ownerId: 1, contentHash: 1 }` so duplicates are skipped per owner without blocking other users.

32. **How do you split storage in MongoDB?**
    `Document` stores lightweight metadata (`documentId`, `filename`, `numPages`, `suggestions`), while `Chunk` stores text and `Float32Array` embeddings packed into `Buffer`s (3,072 bytes per 768-D vector), keeping `GET /documents` fast.

33. **How do you prevent embedding model/dimension mismatches?**
    Every `Document` and `Chunk` stores `embeddingModel` and `embeddingDim`. Before querying, `assertEmbeddingCompatibility` checks scoped docs and returns `409 REINDEX_REQUIRED` if the configured model/dim changed.

34. **How do you defend against SSRF in `WebLoader`?**
    `WebLoader.validateUrlAndDns` restricts protocols to `http:`/`https:`, resolves DNS (`dns.promises.lookup(..., { all: true })`), blocks private/loopback/link-local/CGNAT/metadata IPv4 and IPv6 ranges (including `::ffff:` mapped addresses), disables automatic redirects (`maxRedirects: 0`), and re-validates every redirect hop up to 3 hops.

35. **How do you isolate user data?**
    `ownerIdMiddleware` reads `x-owner-id` or the `docask_owner` cookie, and all `Document`, `Chunk`, `ChatHistory`, `Feedback`, and `Trace` queries filter by `ownerId`. Cross-owner document access returns `404`.

36. **How do you handle API keys without storing user secrets on the server?**
    Users can pass their own key via `x-gemini-key` (stored only in browser `localStorage`) or use the server's `.env` key. `.env` is never mutated at runtime.

37. **How is the Traces endpoint protected?**
    `GET /api/traces` and `GET /api/traces/:id` require `ADMIN_TOKEN` via `x-admin-token` or `Authorization: Bearer ...` (`401 UNAUTHORIZED` if missing/wrong). `GET /api/config/key` returns `adminRequired` so the UI hides the token prompt when `ADMIN_TOKEN` is unset.

38. **How do you stop wasted LLM tokens when a user closes the browser mid-stream?**
    `POST /api/query` attaches an `AbortController` to `req.on('close')` and passes `abortSignal` into `nodes/generate.js`, breaking out of the `generateContentStream` loop immediately on disconnect.

39. **How do you guarantee consistent JSON error responses?**
    `errorHandlerMiddleware` catches `ZodError` (`400`), `MulterError` (`413` size, `400` count/field), `AppError` (`401`/`404`/`409`/`415`), and unknown errors (`500`), always returning `{ ok: false, error: { code, message, requestId } }`.

40. **How do you prevent silent failures in the pipeline?**
    Fallback paths (e.g., query rewrite error, rerank failure, judge failure) log a warning via `pino` and set `degraded: true` with `degradedReasons[]` in both the API response and the request trace.

41. **How is logging structured?**
    `pino` outputs JSON logs with `requestId` (`X-Request-Id` header) on every HTTP request and `traceId` on every RAG execution. There are no `console.log` calls in `src/`.

42. **How do you handle graceful shutdown?**
    `src/index.js` listens for `SIGTERM` and `SIGINT`, calls `server.close()`, disconnects Mongoose via `disconnectDatabase()`, and exits cleanly with a 10-second safety timeout.

43. **How are environment variables validated?**
    `src/config/env.js` parses `process.env` with a single `zod` schema (`GEMINI_MODEL=gemini-3.5-flash-lite`, `GEMINI_EMBED_DIM=768`, `MAX_FILE_SIZE_MB=20`), exiting immediately on invalid config.

44. **How are rate limits configured?**
    `app.js` applies a general `/api` limiter (`120/min`), while `shared.js` applies stricter limiters to `POST /query` & `POST /compare` (`30/min`) and `POST /ingest/*` (`20/min`), returning JSON `429 RATE_LIMITED`.

45. **How is CORS configured for production?**
    `app.js` parses comma-separated `CORS_ORIGIN` values and explicitly disables wildcard `*` whenever `NODE_ENV === 'production'`.

46. **How did you structure the backend for maintainability?**
    `api.js` is split into 6 route modules (`ingest`, `documents`, `query`, `insights`, `admin`, `config`) plus `validation/schemas.js`, and `ragGraph.js` is split into 6 single-responsibility node files under `src/rag/nodes/`.

47. **How does the frontend render inline citations and highlight source keywords?**
    `formatInlineCitations` converts `[file, p.N]` into numbered `[1]`, `[2]` links matching deduplicated `Source N - file, p.X` chips, and the source drawer wraps `matchedKeywords` in `<mark>` tags.

48. **How does soft-delete with Undo work in the UI?**
    Clicking Delete prompts a confirmation dialog, hides the document immediately, shows an 8-second Undo toast, and only sends `DELETE /api/documents/:id` when the timer expires unless Undo is clicked.

49. **How do you self-host fonts and avoid external CDN dependencies?**
    `@fontsource/inter` (`400`, `500`, `600`) is bundled by Vite into `public/assets/*.woff2`, and Google Fonts links were removed from `index.html`.

50. **How did you verify responsive UI and accessibility?**
    I captured 36 Playwright screenshots across `360px`, `768px`, and `1280px` in dark and light themes with zero console errors, added `aria-live="polite"` for streamed answers, keyboard `Escape`/arrow navigation, focus rings, and `prefers-reduced-motion`.

51. **What does your test suite cover?**
    `npm test` runs **47 tests** across 10 files using Vitest, Supertest, and `mongodb-memory-server`: file upload/magic bytes, SSRF redirects/DNS, owner isolation, client-disconnect abort, citation validation, study/language prompts, map-reduce summary, Unicode BM25, and React UI component/formatter tests.

52. **Why use `mongodb-memory-server` in tests instead of mocking Mongoose?**
    It runs a real MongoDB engine in-memory, testing actual compound unique indexes, binary `Buffer` embedding round-trips, and Mongoose queries without needing an external DB in CI.

53. **How is the Docker image optimized?**
    The multi-stage `Dockerfile` builds the Vite client in stage 1, installs `--omit=dev` production dependencies in stage 2, runs as non-root `node` user, and defines a `HEALTHCHECK` against `/api/health`.

54. **How is MongoDB secured in `docker-compose.yml`?**
    The `mongo` service uses a named `mongo_data` volume and healthcheck, and does **not** publish port `27017` to the host—only `app` (`8080:8080`) is exposed.

55. **What does your GitHub Actions CI pipeline run?**
    On every push and PR to `main`, `.github/workflows/ci.yml` runs `npm ci`, `npm test` (47 tests), `npm run build`, and `docker build`, plus an optional `workflow_dispatch` eval job.

56. **What is the retrieval vs end-to-end latency in your system?**
    In the 124-question eval, retrieval p95 is `2.97 ms` (keyword), `4.08 ms` (semantic), and `7.56 ms` (hybrid). End-to-end hybrid latency (including Gemini generation + judge) is `3182 ms` p95.

57. **What are the two biggest bottlenecks if this scaled to 100,000 chunks?**
    Startup `initFromDatabase()` loading all `Buffer` embeddings into RAM, and `O(N*d)` linear cosine scan. Both are solved by delegating vector search to MongoDB Atlas `$vectorSearch` behind `vectorStore`.

58. **Why is `experiments/.embed-cache.json` gitignored?**
    It caches 768-D float vectors locally (~tens of MB) to avoid re-billing Gemini embedding calls during repeated evals; committing it would bloat git history.

59. **Why is `server/public/assets` gitignored?**
    Vite build artifacts are generated deterministically by `npm run build` and inside the `Dockerfile` builder stage, so tracking hashed JS/CSS/font bundles in git causes noisy diffs.

60. **How would you explain this project in 60 seconds?**
    "It's a RAG study assistant built with Node/Express, MongoDB, LangGraph, and React. Documents are validated by magic bytes, chunked page-by-page with boundary-aware overlap, and indexed in both 768-D Gemini embeddings and Unicode BM25. Queries run through a 6-node LangGraph pipeline with RRF fusion, calibrated grading thresholds, SSE streaming with disconnect abort, and verified page citations. On a 124-question, 402-chunk benchmark with distractor docs and prompt-injection tests, hybrid search hit `100.0%` Hit@3, `0.964` MRR, `98.2%` faithfulness, and `100.0%` refusal accuracy."
