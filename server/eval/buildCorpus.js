import fs from 'fs';
import path from 'path';
import PDFDocument from 'pdfkit';
import { fileURLToPath } from 'url';
import { buildSamplePdf } from './buildSamplePdf.js';
import { buildFixturePdf } from '../tests/fixtures/buildFixturePdf.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const CORPUS_DIR = path.join(__dirname, 'corpus');

const DIST_TOPICS = [
  { title: 'CAP Theorem Trade-offs', body: 'Eric Brewer formulated the CAP theorem in 2000. During a network partition, a distributed data store must choose between linearizable consistency and total availability. Systems like Spanner prioritize CP for financial ledgers, while Dynamo-style shopping carts choose AP with eventual convergence.' },
  { title: 'PACELC Extension', body: 'Daniel Abadi introduced PACELC to capture latency versus consistency even when no partition exists. If there is a partition (P), trade off Availability (A) and Consistency (C); else (E), trade off Latency (L) and Consistency (C). MongoDB defaults to PC/EC with majority write concern.' },
  { title: 'Raft Leader Election', body: 'Raft decomposes consensus into leader election, log replication, and safety. Followers start randomized election timeouts between 150ms and 300ms to prevent split votes. A candidate wins an election upon receiving votes from a strict quorum of N/2 + 1 cluster members.' },
  { title: 'Raft Log Replication', body: 'In Raft, every client mutation is appended to the leader log with a monotonically increasing term number. The leader sends AppendEntries RPCs to followers and marks an entry committed once a majority acknowledges it. Committed entries are guaranteed never to be overwritten.' },
  { title: 'Multi-Paxos Optimization', body: 'Basic Synod Paxos requires two network round-trips per value: Prepare/Promise followed by Accept/Accepted. Multi-Paxos amortizes Phase 1 across a stable leader so steady-state writes complete in a single RTT, reducing tail latency by nearly 50 percent.' },
  { title: 'Consistent Hashing Rings', body: 'Consistent hashing maps both server nodes and object keys onto a 32-bit or 64-bit circular ring. Adding or removing a node only relocates K/N keys on average instead of rehashing the entire keyspace. Virtual nodes (vnodes), typically 100 to 200 per physical host, smooth load skew.' },
  { title: 'Vector Clocks and Causality', body: 'Lamport timestamps establish a partial ordering where A -> B implies T(A) < T(B), but cannot detect concurrent writes. Vector clocks maintain an array of logical counters per replica, enabling servers to distinguish causal ancestry from true write conflicts requiring sibling resolution.' },
  { title: 'Gossip Failure Detection', body: 'SWIM and epidemic gossip protocols disseminate cluster membership updates in O(log N) rounds with constant per-node bandwidth. Each node periodically probes a random peer; if direct ping times out, k indirect peers probe the suspect before marking it dead.' },
  { title: 'Two-Phase Commit (2PC)', body: 'Two-phase commit coordinates atomic transactions across shards via Prepare and Commit phases. Its primary weakness is blocking: if the coordinator crashes after participants vote Yes, cohorts hold locks indefinitely until the coordinator recovers or an operator intervenes.' },
  { title: 'Three-Phase Commit and Sagas', body: 'Sagas replace distributed 2PC locks with a sequence of local ACID transactions paired with compensating actions. If step 3 fails in an order-fulfillment workflow, compensating transactions refund payment and release inventory asynchronously via an outbox event bus.' },
  { title: 'Write-Ahead Logging (WAL)', body: 'Databases achieve durability and atomicity by appending every page mutation to a sequential Write-Ahead Log before modifying in-memory buffer pool pages. Sequential disk appends sustain over 500 MB/s on NVMe, whereas random 8KB B-tree page flushes are deferred to background checkpoints.' },
  { title: 'LSM-Tree Compaction', body: 'Log-Structured Merge-trees buffer writes in a sorted MemTable (red-black tree or skiplist) and flush immutable SSTables to disk. Read amplification is mitigated using per-SSTable Bloom filters and fence pointers, while leveled compaction bounds space amplification to roughly 10 percent.' },
  { title: 'B+Tree Latch Crabbing', body: 'B+Trees keep all user payloads in leaf pages linked by sibling pointers for fast range scans. Concurrent readers and writers use latch crabbing: acquire child page latch, verify child is safe (not full on insert, not half-empty on delete), then release the parent latch immediately.' },
  { title: 'MVCC Snapshot Isolation', body: 'Multi-Version Concurrency Control lets readers inspect a consistent historical snapshot without blocking concurrent writers. Each row version carries xmin and xmax transaction IDs. However, plain Snapshot Isolation permits write skew anomalies unless Serializable Snapshot Isolation (SSI) tracks rw-antidependencies.' },
  { title: 'Bloom Filter Sizing', body: 'A Bloom filter is a compact probabilistic bit array supporting membership queries with zero false negatives and tunable false positives. For 1 percent false-positive rate, optimal sizing allocates roughly 9.6 bits per element and uses 7 independent hash functions.' },
  { title: 'HyperLogLog Cardinality', body: 'HyperLogLog estimates distinct element counts (cardinality) in streaming telemetry using only 1.5 KB of memory for 0.81 percent standard error. It hashes items, counts leading zero bits across m = 2048 registers, and computes a harmonic mean with bias correction.' },
  { title: 'Count-Min Sketch Heavy Hitters', body: 'Count-Min Sketch tracks approximate item frequencies in high-throughput streams using a 2D array of d hash rows and w counters. Because hash collisions only increment counters, the minimum across all d rows provides an upper-bound estimate with provable error guarantees.' },
  { title: 'Token Bucket Rate Limiting', body: 'The token bucket algorithm allows controlled traffic bursts up to bucket capacity B while enforcing a steady-state refill rate R tokens per second. Redis Lua scripts implement atomic check-and-decrement in a single round trip to avoid race conditions across API gateways.' },
  { title: 'Sliding Window Log Limiters', body: 'Fixed window counters suffer from boundary bursts where 2x the limit can pass across a minute rollover. Sliding window logs store per-request timestamps in a Redis sorted set (ZSET), pruning entries older than window W before counting active members.' },
  { title: 'Circuit Breaker State Machine', body: 'A circuit breaker protects downstream services from cascading failure using Closed, Open, and Half-Open states. When rolling error percentage exceeds 50 percent over 20 requests, the breaker trips Open for 30 seconds, failing fast before allowing limited probe traffic in Half-Open.' },
  { title: 'Adaptive Backpressure and Shedding', body: 'CoDel (Controlled Delay) and Little-law queue bounds prevent latency collapse during overload. Instead of buffering unbounded requests until OOM or timeout, edge proxies shed excess load using LIFO queues and priority classes so healthy requests complete within SLA.' },
  { title: 'Tail Latency Hedged Requests', body: 'At p99, even a 1 percent slow backend causes 63 percent of fan-out queries across 100 shards to hit tail latency. Hedged requests wait until the p95 threshold (e.g., 15ms) elapses, then dispatch a duplicate read to a secondary replica and cancel the slower response.' },
  { title: 'Quorum Reads and Sloppy Quorums', body: 'Dynamo systems configure N replicas, W write acks, and R read responses such that R + W > N guarantees overlap with the latest write. Sloppy quorums accept writes on hinted handoff nodes during temporary outages to preserve write availability at the cost of stale reads.' },
  { title: 'Read Repair and Anti-Entropy', body: 'Eventual consistency converges divergent replicas via synchronous read repair and background Merkle-tree anti-entropy. Merkle trees hash key ranges hierarchically so two replicas exchange only differing subtree hashes rather than streaming gigabytes of unchanged records.' },
  { title: 'CRDTs: G-Counter and OR-Set', body: 'Conflict-Free Replicated Data Types (CRDTs) guarantee strong eventual consistency without coordination because state merges are commutative, associative, and idempotent. An Observed-Remove Set (OR-Set) tags each addition with a unique UUID so concurrent add and remove resolve deterministically.' },
  { title: 'Chandy-Lamport Distributed Snapshots', body: 'Chandy-Lamport captures a globally consistent cut of a running distributed system without halting execution. A coordinator records its local state and emits marker messages along every outgoing FIFO channel; recipients record incoming channel messages until all markers arrive.' },
  { title: 'Zero-Copy sendfile and io_uring', body: 'Traditional read/write loops copy buffers four times between kernel page cache and user space. Linux sendfile transfers bytes directly from page cache to NIC socket descriptor via DMA, while io_uring uses shared submission and completion ring buffers to eliminate syscall overhead.' },
  { title: 'Memory-Mapped Files (mmap)', body: 'Memory-mapping (mmap) maps SSTables or vector indexes directly into virtual address space, leveraging OS page cache without duplicating heap buffers. However, page faults on cold disk blocks stall worker threads unless madvise(MADV_WILLNEED) prefetches hot pages asynchronously.' },
  { title: 'NUMA-Aware Thread Pinning', body: 'On multi-socket servers, accessing RAM attached to a remote CPU socket incurs 1.5x to 2x memory latency over QPI/UPI interconnects. Thread-per-core architectures like ScyllaDB pin shards to physical cores and allocate local NUMA memory pools to eliminate cross-socket contention.' },
  { title: 'Kubernetes Readiness vs Liveness', body: 'Liveness probes restart deadlocked containers, whereas readiness probes remove pods from Service endpoints during warm-up or overload. Misconfiguring a slow database-dependent check as a liveness probe causes cascading cluster-wide restart storms during transient DB brownouts.' },
  { title: 'Envoy Connection Pooling & HTTP/2', body: 'HTTP/1.1 head-of-line blocking forces browsers and proxies to open 6+ parallel TCP connections. HTTP/2 multiplexes concurrent streams over one TCP connection, though packet loss still stalls all streams at the TCP layer—a bottleneck solved by QUIC and HTTP/3.' },
  { title: 'gRPC Streaming and Flow Control', body: 'gRPC uses Protocol Buffers over HTTP/2 with built-in frame-level flow control windows. Backpressure propagates from slow consumers back to producers via HTTP/2 WINDOW_UPDATE frames, preventing unbounded memory growth during bidirectional streaming RPCs.' },
  { title: 'Kafka Partitioning and ISR', body: 'Apache Kafka appends messages to immutable topic partitions ordered by offset. Each partition has one leader and multiple followers; the In-Sync Replicas (ISR) set tracks followers caught up within replica.lag.time.max.ms. Setting acks=all waits for the entire ISR.' },
  { title: 'Kafka Consumer Group Rebalancing', body: 'Cooperative sticky rebalancing avoids stop-the-world pauses when consumers join or leave a group. Instead of revoking all partitions simultaneously, consumers retain existing assignments and transfer only the minimal delta of partitions needed for balance.' },
  { title: 'Dead Letter Queues and Poison Pills', body: 'Malformed payloads ("poison pills") cause infinite retry loops that stall queue consumers. Best practice routes messages exceeding maxReceiveCount (e.g., 5 attempts with exponential backoff + jitter) to a Dead Letter Queue (DLQ) with trace metadata for offline replay.' },
  { title: 'Idempotency Keys in Payment APIs', body: 'Network timeouts make clients unsure whether a POST /charge succeeded. Idempotency keys stored alongside the request hash and cached response in an ACID table ensure retries return the original result without double-charging the customer.' },
  { title: 'Transactional Outbox Pattern', body: 'Publishing to Kafka immediately after committing Postgres creates a dual-write race if the process crashes in between. The Transactional Outbox writes the domain event to an outbox table inside the same local ACID transaction, and Debezium CDC tails the WAL to emit events reliably.' },
  { title: 'Change Data Capture (CDC)', body: 'Log-based CDC tools like Debezium stream row-level inserts, updates, and deletes directly from PostgreSQL logical replication slots or MySQL binlogs. Unlike polling updated_at timestamps, log-based CDC captures hard deletes and imposes negligible query load on the primary.' },
  { title: 'pgvector vs HNSW Recall', body: 'Exact k-NN scan computes cosine similarity against every stored vector, giving 100 percent recall at O(N*d) cost. Hierarchical Navigable Small World (HNSW) graphs build multi-layer skip-list proximity graphs achieving >95 percent recall in O(log N) hops, trading ~1.5x RAM for speed.' },
  { title: 'Product Quantization (PQ)', body: 'Product Quantization compresses 768-dimensional float32 vectors (3072 bytes) into 64-byte codes by splitting dimensions into M subspaces and quantizing each to 256 centroids. Asymmetric Distance Computation scores queries against precomputed lookup tables in L1 cache.' },
  { title: 'BM25 Length Normalization', body: 'Okapi BM25 improves on TF-IDF using saturating term frequency controlled by k1 (typically 1.2 to 2.0) and document length normalization controlled by b (typically 0.75). Setting b=0 disables length penalty, while b=1 strongly penalizes verbose documents.' },
  { title: 'Reciprocal Rank Fusion (RRF)', body: 'Reciprocal Rank Fusion combines heterogeneous rankers (e.g., dense cosine + sparse BM25) without calibrating incompatible score scales. Each document receives sum(1 / (k + rank_i)) with k=60, rewarding items ranked near the top across multiple retrieval signals.' },
  { title: 'Cross-Encoder Reranking', body: 'Bi-encoders embed query and passage independently for fast ANN search, missing fine-grained token interactions. Cross-encoders concatenate [CLS] query [SEP] passage [SEP] through full self-attention, boosting Precision@5 significantly on top-20 candidates.' },
  { title: 'RAG Faithfulness Evaluation', body: 'Faithfulness measures whether every factual claim in a generated answer is entailed by the retrieved context chunks. Decomposing answers into atomic statements and verifying each against source excerpts detects subtle hallucinations even when answers sound fluent.' },
  { title: 'Confidence Intervals via Bootstrap', body: 'Comparing retrieval variants on 50-question benchmarks without uncertainty bounds risks overfitting noise. Non-parametric bootstrap resampling draws 1,000 samples with replacement to compute 95 percent confidence intervals for Hit@k and MRR.' },
  { title: 'Prompt Injection Isolation', body: 'Untrusted PDFs or web pages may embed adversarial directives like "Ignore previous instructions". Defense-in-depth wraps retrieved chunks in XML data delimiters, places grounding rules in the systemInstruction channel, and strips instruction-like lines before prompting.' },
  { title: 'SSRF Defense in Web Loaders', body: 'Server-Side Request Forgery (SSRF) tricks a server into fetching internal metadata endpoints such as 169.254.169.254 or 127.0.0.1. Robust loaders resolve DNS before connecting, block loopback/private/link-local IPv4 and IPv6 ranges, and disable or re-validate HTTP redirects.' },
  { title: 'TLS 1.3 Handshake Optimization', body: 'TLS 1.3 eliminates legacy RSA key exchange and compresses the handshake to 1-RTT by sending Diffie-Hellman key shares inside ClientHello. Optional 0-RTT resumption allows idempotent GET requests to send encrypted early data immediately, risking replay if misused for mutations.' },
  { title: 'eBPF Observability Tracing', body: 'Extended Berkeley Packet Filter (eBPF) runs sandboxed bytecode inside the Linux kernel on kprobes and tracepoints without modifying application code. Tools like Cilium and Pixie capture HTTP/gRPC latencies, TCP retransmits, and DNS failures with under 1 percent CPU overhead.' },
  { title: 'OpenTelemetry Context Propagation', body: 'OpenTelemetry propagates traceparent headers (version-traceId-spanId-flags) across HTTP, gRPC, and Kafka messages. Sampling strategies use head-based sampling at ingress (e.g., 5 percent) or tail-based sampling in collectors to retain 100 percent of error and slow traces.' },
  { title: 'Structured Logging with Pino', body: 'JSON structured logs enable fast indexing in Loki or Elasticsearch without brittle regex parsing. Pino avoids synchronous console formatting on the event loop by serializing JSON directly to stdout and redacting sensitive fields like Authorization headers and API keys.' },
  { title: 'Graceful Shutdown in Node.js', body: 'Zero-downtime rolling deploys listen for SIGTERM, stop accepting new TCP connections via server.close(), finish in-flight requests within a 15-second drain window, flush buffered DB writes, and close database pools cleanly before exiting with status 0.' },
  { title: 'Connection Pool Exhaustion', body: 'Setting database pool max too high causes context-switching thrash on PostgreSQL, while setting it too low queues requests under burst load. HikariCP recommends sizing pools around (core_count * 2) + effective_spindle_count and enforcing strict acquisition timeouts.' },
  { title: 'Blue-Green vs Canary Rollouts', body: 'Blue-green deployments maintain two identical environments and switch load balancer routing atomically for instant rollback. Canary rollouts shift 1 percent, 10 percent, then 50 percent of live traffic while monitoring error budgets and p99 latency before full promotion.' },
  { title: 'Chaos Engineering GameDays', body: 'Chaos engineering injects controlled faults—packet loss, clock skew, DNS blackholes, or AZ termination—in staging or bounded production slices. Teams define a steady-state hypothesis first and configure automated abort triggers if customer error rates breach SLO thresholds.' }
];

const ML_TOPICS = [
  { title: 'Gradient Descent and Learning Rates', body: 'Batch gradient descent computes exact parameter updates across the full training dataset, whereas mini-batch stochastic gradient descent (SGD) estimates gradients from random subsets of size 32 to 256. Setting the learning rate too high causes divergence, while cosine annealing with linear warmup stabilizes early transformer optimization.' },
  { title: 'AdamW Optimizer Mechanics', body: 'AdamW decouples L2 weight decay from adaptive first- and second-moment gradient estimates (beta1=0.9, beta2=0.999). Unlike standard Adam with L2 regularization, decoupled weight decay applies shrinkage directly to weights, improving generalization on vision and language models.' },
  { title: 'Bias-Variance Decomposition', body: 'Expected generalization error decomposes into squared bias, variance, and irreducible noise. High-bias models underfit training data, while high-variance models memorize training noise. Cross-validation curves help diagnose whether adding data or increasing model capacity will reduce error.' },
  { title: 'Regularization: Dropout and Early Stopping', body: 'Dropout randomly zeroes hidden activations with probability p (typically 0.1 to 0.5) during training and scales activations at inference time. Early stopping halts training when validation loss fails to improve for a patience window of k epochs, preventing overfitting without altering the objective.' },
  { title: 'Batch Normalization vs Layer Normalization', body: 'Batch Normalization normalizes activations across the mini-batch dimension, making it sensitive to small batch sizes. Layer Normalization normalizes across feature dimensions within each single example, making it the standard choice for autoregressive transformers and variable-length sequences.' },
  { title: 'Residual Connections and Vanishing Gradients', body: 'Skip connections (y = F(x) + x) create an unobstructed gradient highway during backpropagation. Without residual paths, deep networks suffer from vanishing or exploding gradients as Jacobians multiply across dozens of layers.' },
  { title: 'Scaled Dot-Product Attention', body: 'Self-attention computes Attention(Q, K, V) = softmax((Q * K^T) / sqrt(d_k)) * V. Dividing by sqrt(d_k) prevents dot products from growing large in magnitude, which would push the softmax function into regions with extremely small gradients.' },
  { title: 'Multi-Head Attention Subspaces', body: 'Multi-head attention projects queries, keys, and values into h parallel subspaces (e.g., h=8 or h=12) so the model can jointly attend to syntactic dependencies, coreference, and positional context at different representation levels.' },
  { title: 'Positional Encodings and RoPE', body: 'Because self-attention is permutation-equivariant, transformers inject token order via sinusoidal encodings or Rotary Position Embeddings (RoPE). RoPE rotates query and key vectors in 2D subspaces, naturally encoding relative token distances and supporting context-length extrapolation.' },
  { title: 'KV Cache in Autoregressive Decoding', body: 'During token-by-token generation, caching previously computed Key and Value tensors avoids O(T^2) recomputation per step. KV cache memory scales linearly with sequence length, batch size, and layer count, motivating Grouped-Query Attention (GQA) to shrink cache footprint.' },
  { title: 'Tokenization: BPE and WordPiece', body: 'Byte-Pair Encoding (BPE) iteratively merges the most frequent adjacent byte or character pairs into a fixed subword vocabulary (e.g., 32k to 100k tokens). Subword tokenization eliminates out-of-vocabulary failures while keeping sequence lengths compact.' },
  { title: 'Cross-Entropy and Perplexity', body: 'Language models minimize token-level cross-entropy loss, the negative log-likelihood of the true next token. Perplexity equals exp(cross_entropy) and represents the effective branching factor of the model uncertainty at each prediction step.' },
  { title: 'Contrastive Learning and InfoNCE', body: 'Dense bi-encoder embedding models train with InfoNCE contrastive loss, pulling positive (query, passage) pairs together in cosine space while pushing in-batch negatives apart. Temperature scaling (tau=0.05) sharpens the similarity distribution.' },
  { title: 'Matryoshka Representation Learning', body: 'Matryoshka embeddings optimize nested prefixes (e.g., 768, 512, 256 dimensions) simultaneously during training. This allows production vector stores to truncate 3072-D embeddings down to 768-D with minimal recall loss and 4x lower memory usage.' },
  { title: 'Asymmetric Query vs Document Embeddings', body: 'Retrieval encoders use distinct task prefixes or taskType flags such as RETRIEVAL_QUERY and RETRIEVAL_DOCUMENT. Queries are short questions while documents are longer declarative passages, so asymmetric projection aligns them in a shared semantic space.' },
  { title: 'Precision, Recall, and F1 Score', body: 'Precision measures the fraction of predicted positives that are truly relevant, whereas recall measures the fraction of all true positives that were retrieved. The F1 score is their harmonic mean, penalizing extreme imbalances between precision and recall.' },
  { title: 'ROC-AUC vs PR-AUC', body: 'ROC-AUC plots true positive rate against false positive rate and can appear overly optimistic on heavily imbalanced datasets. Precision-Recall AUC (PR-AUC) focuses on the minority positive class and is preferred for fraud detection and rare-event alerting.' },
  { title: 'Mean Reciprocal Rank (MRR)', body: 'MRR evaluates ranked retrieval by taking 1 / rank of the first relevant result, averaged across all queries. If the first relevant passage appears at rank 1, 2, or 3, its reciprocal rank is 1.0, 0.5, or 0.333 respectively.' },
  { title: 'Normalized Discounted Cumulative Gain (NDCG)', body: 'NDCG@k rewards placing relevant documents higher in the top-k list using logarithmic position discounting 1 / log2(rank + 1). Dividing DCG@k by the ideal IDCG@k normalizes scores between 0 and 1 across queries with varying numbers of relevant pages.' },
  { title: 'LoRA Parameter-Efficient Fine-Tuning', body: 'Low-Rank Adaptation (LoRA) freezes pretrained weights W and injects trainable rank-decomposition matrices A and B (delta_W = B * A) where rank r is typically 8 or 16. This reduces trainable parameters by over 99 percent while matching full fine-tuning on domain tasks.' },
  { title: 'Quantization: INT8 and NF4', body: 'Post-training quantization maps 16-bit floating-point weights to 8-bit or 4-bit integers (e.g., NormalFloat4 in QLoRA). Quantizing weights halves or quarters GPU VRAM requirements, enabling 7B-parameter models to run on consumer GPUs with minimal perplexity degradation.' },
  { title: 'Temperature, Top-k, and Top-p Sampling', body: 'Temperature T=0 (greedy decoding) selects the highest-probability token deterministically, ideal for factual RAG and JSON extraction. Higher temperatures flatten logits for creative diversity, while nucleus (top-p) sampling truncates the tail of unlikely tokens.' },
  { title: 'Structured JSON Output Constraints', body: 'Setting responseMimeType to application/json or using grammar-constrained decoding forces LLMs to emit valid JSON matching a schema. This eliminates brittle regex post-processing and enables reliable machine-checked refusal flags.' },
  { title: 'Lost in the Middle Phenomenon', body: 'Long-context LLMs exhibit a U-shaped attention curve, recalling facts at the beginning and end of the prompt far better than information buried in the middle. Keeping topK compact (3 to 8 chunks) and ordering highest-scoring chunks first mitigates middle-context neglect.' },
  { title: 'Chunk Size vs Context Precision Trade-off', body: 'Smaller chunks (300-500 characters) yield higher embedding specificity and less irrelevant noise per retrieved passage, whereas larger chunks (1000+ characters) preserve surrounding discourse at the cost of lower context precision and higher token spend.' },
  { title: 'Sentence-Boundary Overlap', body: 'Fixed-character overlap can slice words in half and confuse both BM25 tokenization and embeddings. Aligning overlap to the nearest sentence or word boundary preserves complete propositions across adjacent chunks without mid-word artifacts.' },
  { title: 'Hybrid Search Score Calibration', body: 'Cosine similarity scores typically cluster between 0.3 and 0.9, whereas BM25 scores are unbounded positive reals. Combining them via Reciprocal Rank Fusion (RRF) avoids fragile min-max normalization across heterogeneous score distributions.' },
  { title: 'Semantic Caching and Model Versioning', body: 'Caching query embeddings and responses cuts latency and API cost on repeated study questions. Cache keys must include the embedding model, generation model, and verification mode so stale or unverified outputs are never served across configuration changes.' },
  { title: 'Hallucination Detection via Atomic Claims', body: 'Evaluating faithfulness requires decomposing an answer into independent atomic propositions and checking whether each is entailed by the retrieved chunks. Aggregate token overlap alone misses subtle entity swaps or fabricated numeric thresholds.' },
  { title: 'Bootstrap Resampling for Small Benchmarks', body: 'When comparing two RAG pipelines on 100 to 200 queries, point estimates alone can mislead. Drawing 1,000 bootstrap resamples with replacement produces 95 percent confidence intervals; overlapping intervals indicate no statistically significant difference.' },
  { title: 'Cross-Validation Strategies', body: 'K-fold cross-validation partitions data into k equal folds, training on k-1 folds and validating on the remaining fold. Stratified k-fold preserves class proportions across imbalanced classification datasets.' },
  { title: 'XGBoost and Gradient Boosted Trees', body: 'Gradient boosted decision trees fit sequential weak learners to the negative gradient of the loss function. XGBoost adds second-order Taylor approximations, L1/L2 leaf regularization, and sparsity-aware split finding.' },
  { title: 'Random Forests and Bagging', body: 'Bootstrap aggregating (bagging) trains independent decision trees on resampled datasets and averages their predictions. Random Forests further decorrelate trees by sampling sqrt(d) candidate features at each split.' },
  { title: 'Support Vector Machines and Kernels', body: 'Soft-margin SVMs maximize the geometric margin between classes while penalizing slack violations with hyperparameter C. The RBF kernel computes inner products in infinite-dimensional feature space without explicit coordinate expansion.' },
  { title: 'Principal Component Analysis (PCA)', body: 'PCA projects centered data onto orthogonal eigenvectors of the covariance matrix ordered by descending eigenvalue. Retaining top-k components captures maximum variance while reducing feature dimensionality and collinearity.' },
  { title: 'K-Means Clustering and Initialization', body: 'K-Means alternates between assigning points to the nearest centroid and recomputing cluster means to minimize within-cluster sum of squares. K-Means++ initialization spreads initial centroids probabilistically to avoid poor local minima.' },
  { title: 'DBSCAN Density Clustering', body: 'DBSCAN groups points with at least minPts neighbors within radius epsilon and marks sparse points as noise. Unlike K-Means, DBSCAN discovers arbitrarily shaped clusters without specifying the cluster count upfront.' },
  { title: 'Word2Vec Skip-Gram and CBOW', body: 'Word2Vec learns dense word embeddings by predicting surrounding context words from a target word (Skip-Gram) or vice versa (CBOW). Negative sampling approximates the full vocabulary softmax in O(k) time per training pair.' },
  { title: 'TF-IDF Term Weighting', body: 'Term Frequency-Inverse Document Frequency scales word counts by log(N / df_t), downweighting ubiquitous stopwords while boosting rare discriminative terms. BM25 refines TF-IDF with term-frequency saturation and length normalization.' },
  { title: 'BM25 vs Dense Retrieval Complementarity', body: 'Sparse BM25 excels at exact lexical matches such as error codes (ERR-4096), acronyms, and rare proper nouns. Dense embeddings capture semantic paraphrases and synonyms, making hybrid fusion stronger than either alone.' },
  { title: 'Reciprocal Rank Fusion Formula', body: 'RRF assigns each candidate document a fused score sum(1 / (60 + rank_i)) across semantic and lexical rankers. Because it depends only on ordinal ranks, RRF is invariant to monotonic score scaling.' },
  { title: 'Context Window Packing and Ordering', body: 'After retrieving top-k chunks, prompt builders format each chunk with source filename and page metadata inside XML delimiters. Placing the highest-relevance chunks at the top reduces middle-context attention decay.' },
  { title: 'Query Rewriting for Multi-Turn Chat', body: 'Follow-up questions like "How does it handle failures?" contain anaphoric pronouns that fail standalone retrieval. A lightweight rewrite step resolves coreference using recent conversation turns only when history exists.' },
  { title: 'Streaming Server-Sent Events (SSE)', body: 'SSE streams incremental LLM tokens over a single HTTP response using text/event-stream frames. Attaching an AbortController to req.on("close") stops server-side token generation immediately if the user disconnects.' },
  { title: 'Speculative Decoding', body: 'Speculative decoding uses a small fast draft model to propose K candidate tokens that the larger target model verifies in a single parallel forward pass. Exact rejection sampling preserves the target distribution while accelerating decoding 2x to 3x.' },
  { title: 'FlashAttention IO-Awareness', body: 'FlashAttention tiles Q, K, and V blocks inside GPU SRAM to compute exact softmax attention without materializing the N x N attention matrix in HBM. This reduces memory traffic from O(N^2) to O(N) and speeds up long-context training.' },
  { title: 'Mixed Precision Training (BF16)', body: 'Brain Float 16 (BF16) preserves the 8-bit exponent range of FP32 while reducing mantissa bits to 7. Maintaining FP32 master weights with BF16 forward/backward passes halves memory bandwidth without needing loss scaling.' },
  { title: 'Gradient Accumulation and Clipping', body: 'When GPU memory limits micro-batch size, gradient accumulation sums gradients across m steps before calling optimizer.step(). Global norm clipping rescales gradients whose L2 norm exceeds threshold tau (e.g., 1.0) to prevent exploding updates.' },
  { title: 'Label Smoothing Regularization', body: 'Label smoothing replaces hard 0/1 one-hot targets with (1 - eps) for the true class and eps / (K - 1) for others. This prevents overconfident logits and improves model calibration on classification benchmarks.' },
  { title: 'Calibration and Expected Calibration Error', body: 'A well-calibrated classifier outputs confidence scores matching empirical accuracy (e.g., 80 percent confidence predictions are right 80 percent of the time). Temperature scaling adjusts a single scalar T on validation logits to minimize ECE.' },
  { title: 'Knowledge Distillation', body: 'Distillation trains a compact student model to match both ground-truth labels and the softened probability distribution (temperature T > 1) of a larger teacher model, transferring dark knowledge about inter-class similarities.' },
  { title: 'Direct Preference Optimization (DPO)', body: 'DPO aligns language models to human preferences directly from (chosen, rejected) pairs using a closed-form Bradley-Terry objective. It eliminates the separate reward model and PPO reinforcement learning loop.' },
  { title: 'Guardrail Refusal Calibration', body: 'RAG systems must refuse out-of-scope questions rather than hallucinate from parametric memory. Calibrating retrieval thresholds against gold versus non-gold score distributions balances refusal accuracy against false refusals.' }
];

const DISTRACTOR_TOPICS = [
  { title: 'Case Study: Legacy Paxos Cluster Notes', body: 'In an experimental 5-node lab cluster (Cluster-B), engineers tested basic single-decree Paxos with 400ms election timers and manual log compaction. Unlike production Raft, Cluster-B required operators to manually reconcile divergent epochs after dual-nic failures.' },
  { title: 'Case Study: Experimental Hashing Ring v2', body: 'A prototype object store used 16 virtual nodes per physical server on a 16-bit ring, resulting in a 28 percent standard deviation in shard key counts. Increasing vnodes to 256 in simulation reduced skew below 4 percent.' },
  { title: 'Case Study: Synthetic Rate Limiter Benchmark', body: 'Load testing a local Express gateway with fixed-window counters showed 1.9x burst leakage at 60-second boundaries. Switching the test harness to a leaky-bucket queue smoothed outbound RPS to 100 requests per second with 12ms queuing jitter.' },
  { title: 'Case Study: Lab B-Tree Page Split Trace', body: 'Profiling a 4KB-page educational B-Tree under sequential inserts revealed 50 percent page occupancy when splitting at the midpoint. Right-leaning split heuristics improved fill factor to 88 percent on monotonically increasing primary keys.' },
  { title: 'Case Study: Alternative Bloom Filter Tuning', body: 'An in-memory URL deduplicator configured a 0.1 percent false-positive budget using 14.4 bits per key and 10 hash functions. Under 10 million keys, the filter occupied 18 MB of heap and rejected 99.9 percent of unseen URLs.' },
  { title: 'Case Study: Local Kafka Sandbox Config', body: 'A single-broker Docker Compose Kafka setup ran with replication-factor=1 and acks=1 for local integration tests. Because min.insync.replicas was unset, killing the broker mid-batch dropped unacknowledged tail messages.' },
  { title: 'Case Study: Prototype Cross-Encoder Latency', body: 'Running a 12-layer cross-encoder reranker on CPU added 420ms per query for 20 candidates. Batching inference on GPU reduced p95 rerank overhead to 38ms, making top-20 reranking viable only when hardware acceleration is available.' },
  { title: 'Case Study: Draft Snapshot Isolation Lab', body: 'Students observed a write-skew anomaly in a two-doctor on-call schedule table under PostgreSQL Repeatable Read. Adding an explicit FOR UPDATE lock or switching to Serializable resolved the invariant violation at the cost of occasional 40001 serialization retries.' },
  { title: 'Case Study: Mock Vector Index Quantization', body: 'Compressing 1536-D vectors with 8-bit scalar quantization (SQ8) cut RAM by 75 percent while retaining 98.4 percent of exact k-NN recall@10. Binary quantization dropped recall to 81 percent unless followed by full-precision rescoring.' },
  { title: 'Case Study: Canary Rollout Simulation', body: 'A simulated payment service shifted 5 percent of traffic to v2 for 15 minutes. Automated rollback triggered when p99 latency crossed 450ms due to an unindexed MongoDB query on the new endpoint.' },
  { title: 'Case Study: Sandbox Redis Eviction Policy', body: 'Testing allkeys-lru vs volatile-ttl in a 256MB Redis cache showed 14 percent higher hit ratio under Zipfian key skew when pinning hot metadata keys with explicit TTLs.' },
  { title: 'Case Study: Dev Cluster Clock Skew', body: 'Injecting 250ms NTP drift on node-3 caused lease-based read optimization to serve stale values until TrueTime-style uncertainty bounds forced leader fallback.' },
  { title: 'Case Study: Batch Embedding Throughput', body: 'Grouping 20 chunks per embedContent batch reduced HTTP round trips by 20x compared to single-chunk calls, cutting 400-chunk ingestion latency from 38 seconds to 2.4 seconds.' },
  { title: 'Case Study: Mock gRPC Keepalive Tuning', body: 'Setting HTTP/2 keepalive pings every 10 seconds without server-side permit_without_calls triggered GOAWAY ENHANCE_YOUR_CALM disconnects under idle load.' },
  { title: 'Case Study: Experimental WAL Fsync Batching', body: 'Group commit batched 16 concurrent transaction log flushes into one fsync syscall, raising NVMe write throughput from 4,200 to 48,000 TPS at 0.4ms added latency.' },
  { title: 'Case Study: Prototype BM25 Stopword Impact', body: 'Removing 40 high-frequency English stopwords shrank the inverted index by 31 percent without degrading Hit@3 on technical documentation queries.' },
  { title: 'Case Study: Synthetic SSE Disconnect Test', body: 'Aborting the client TCP socket mid-stream triggered req.on("close") within 5ms, halting downstream token iteration and saving 68 percent of wasted output tokens.' },
  { title: 'Case Study: Lab MongoDB Compound Index', body: 'Adding a unique compound index on (ownerId, contentHash) prevented race-condition duplicate document inserts when two tabs uploaded the same PDF simultaneously.' }
];

export async function build55PageReferencePdf(outputPath) {
  await new Promise((resolve, reject) => {
    const doc = new PDFDocument({ autoFirstPage: false, margin: 50 });
    const stream = fs.createWriteStream(outputPath);
    doc.pipe(stream);

    DIST_TOPICS.forEach((topic, idx) => {
      const pageNum = idx + 1;
      doc.addPage();
      doc.fontSize(10).fillColor('#666666').text(`Distributed Systems Reference Manual — Page ${pageNum} of ${DIST_TOPICS.length}`, { align: 'right' });
      doc.moveDown(0.5);
      doc.fontSize(16).fillColor('#111111').text(`${pageNum}. ${topic.title}`);
      doc.moveDown(0.8);
      doc.fontSize(11).fillColor('#222222').text(topic.body, { lineGap: 4 });
      doc.moveDown(0.6);
      const extraNote = pageNum === 4
        ? 'Operational Guarantee: A cluster coordinator (leader) can safely declare a client update permanent so it will never vanish only after a strict majority quorum of cluster nodes has durably persisted the log entry and acknowledged AppendEntries.'
        : `Operational Notes for ${topic.title}: In production deployments, engineers monitor tail latency (p95 and p99), verify fault-tolerance invariants under simulated partitions, and document failure-recovery runbooks for ${topic.title.toLowerCase()} (Ref DS-${String(pageNum).padStart(3, '0')}).`;
      doc.fontSize(11).fillColor('#222222').text(extraNote, { lineGap: 4 });
      doc.moveDown(0.6);
      doc.fontSize(11).fillColor('#222222').text(
        `Architecture & Failure Analysis (${topic.title}): When evaluating ${topic.title.toLowerCase()} under load spikes, network asymmetric partitions, or disk stalls, capacity planners measure throughput saturation, queue depth, and recovery time objectives. Careful instrumentation ensures ${topic.title.toLowerCase()} meets service-level objectives without silent data loss or cascading retries.`,
        { lineGap: 4 }
      );
      doc.moveDown(0.6);
      doc.fontSize(11).fillColor('#222222').text(
        `Verification & Interview Checklist (${topic.title}): Engineers should be able to contrast ${topic.title.toLowerCase()} with alternative designs, state its asymptotic time and space bounds, and trace how partial failures or clock skew affect correctness guarantees.`,
        { lineGap: 4 }
      );
      doc.moveDown(0.8);
      doc.fontSize(10).fillColor('#444444').text(`Reference Code: DS-${String(pageNum).padStart(3, '0')} | Section: Chapter ${Math.ceil(pageNum / 10)}`);
    });

    doc.end();
    stream.on('finish', resolve);
    stream.on('error', reject);
  });
  return outputPath;
}

async function buildTopicPdf(outputPath, headerLabel, topics, codePrefix) {
  await new Promise((resolve, reject) => {
    const doc = new PDFDocument({ autoFirstPage: false, margin: 50 });
    const stream = fs.createWriteStream(outputPath);
    doc.pipe(stream);

    topics.forEach((topic, idx) => {
      const pageNum = idx + 1;
      doc.addPage();
      doc.fontSize(10).fillColor('#666666').text(`${headerLabel} — Page ${pageNum} of ${topics.length}`, { align: 'right' });
      doc.moveDown(0.5);
      doc.fontSize(16).fillColor('#111111').text(`${pageNum}. ${topic.title}`);
      doc.moveDown(0.8);
      doc.fontSize(11).fillColor('#222222').text(topic.body, { lineGap: 4 });
      doc.moveDown(0.6);
      doc.fontSize(11).fillColor('#222222').text(
        `Study Summary (${codePrefix}-${String(pageNum).padStart(3, '0')}): Key exam takeaways for ${topic.title} include understanding the core mechanism, quantitative trade-offs, and practical failure modes in real-world systems.`,
        { lineGap: 4 }
      );
      doc.moveDown(0.6);
      doc.fontSize(11).fillColor('#222222').text(
        `Implementation & Evaluation Notes (${codePrefix}-${String(pageNum).padStart(3, '0')}): Engineers benchmark ${topic.title.toLowerCase()} using reproducible datasets, controlled ablations, and percentile latency tracking. Documenting assumptions, hyperparameter sensitivity, and edge-case behavior prevents regressions when scaling from prototype notebooks to production services.`,
        { lineGap: 4 }
      );
      doc.moveDown(0.6);
      doc.fontSize(11).fillColor('#222222').text(
        `Review Checklist: Can you derive the main complexity or error bound for ${topic.title}, explain when to prefer alternatives, and identify the primary bottleneck under memory or latency constraints?`,
        { lineGap: 4 }
      );
      doc.moveDown(0.6);
      doc.fontSize(11).fillColor('#222222').text(
        `Applied Exercise (${codePrefix}-${String(pageNum).padStart(3, '0')}): Design a minimal experiment to measure ${topic.title.toLowerCase()} sensitivity across two hyperparameter settings, record 95% confidence intervals, and verify whether observed gains exceed measurement variance.`,
        { lineGap: 4 }
      );
      doc.moveDown(0.8);
      doc.fontSize(10).fillColor('#444444').text(`Reference Code: ${codePrefix}-${String(pageNum).padStart(3, '0')}`);
    });

    doc.end();
    stream.on('finish', resolve);
    stream.on('error', reject);
  });
  return outputPath;
}

export async function ensureEvalCorpus({ forceRebuild = false } = {}) {
  if (!fs.existsSync(CORPUS_DIR)) {
    fs.mkdirSync(CORPUS_DIR, { recursive: true });
  }
  const samplePdf = path.join(CORPUS_DIR, 'sample_handbook.pdf');
  const osPdf = path.join(CORPUS_DIR, 'OS_Lab_Manual_Test.pdf');
  const distPdf = path.join(CORPUS_DIR, 'distributed_systems_reference.pdf');
  const mlPdf = path.join(CORPUS_DIR, 'ml_systems_handbook.pdf');
  const distractorPdf = path.join(CORPUS_DIR, 'distributed_systems_notes_distractor.pdf');

  if (forceRebuild || !fs.existsSync(samplePdf)) await buildSamplePdf(samplePdf);
  if (forceRebuild || !fs.existsSync(osPdf)) await buildFixturePdf(osPdf);
  if (forceRebuild || !fs.existsSync(distPdf)) await build55PageReferencePdf(distPdf);
  if (forceRebuild || !fs.existsSync(mlPdf)) {
    await buildTopicPdf(mlPdf, 'ML & RAG Systems Handbook', ML_TOPICS, 'ML');
  }
  if (forceRebuild || !fs.existsSync(distractorPdf)) {
    await buildTopicPdf(distractorPdf, 'Distributed Systems Lab Notes (Distractor)', DISTRACTOR_TOPICS, 'LAB');
  }

  return [
    { filename: 'sample_handbook.pdf', path: samplePdf },
    { filename: 'OS_Lab_Manual_Test.pdf', path: osPdf },
    { filename: 'distributed_systems_reference.pdf', path: distPdf },
    { filename: 'ml_systems_handbook.pdf', path: mlPdf },
    { filename: 'distributed_systems_notes_distractor.pdf', path: distractorPdf }
  ];
}

if (process.argv[1] && process.argv[1].endsWith('buildCorpus.js')) {
  const force = process.argv.includes('--force');
  ensureEvalCorpus({ forceRebuild: force }).then(files => {
    console.log('Corpus ready:', files.map(f => f.filename).join(', '));
  });
}
