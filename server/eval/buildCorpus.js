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
      doc.moveDown(1);
      doc.fontSize(10).fillColor('#444444').text(`Reference Code: DS-${String(pageNum).padStart(3, '0')} | Section: Chapter ${Math.ceil(pageNum / 10)}`);
    });

    doc.end();
    stream.on('finish', resolve);
    stream.on('error', reject);
  });
  return outputPath;
}

export async function ensureEvalCorpus() {
  if (!fs.existsSync(CORPUS_DIR)) {
    fs.mkdirSync(CORPUS_DIR, { recursive: true });
  }
  const samplePdf = path.join(CORPUS_DIR, 'sample_handbook.pdf');
  const osPdf = path.join(CORPUS_DIR, 'OS_Lab_Manual_Test.pdf');
  const distPdf = path.join(CORPUS_DIR, 'distributed_systems_reference.pdf');

  if (!fs.existsSync(samplePdf)) await buildSamplePdf(samplePdf);
  if (!fs.existsSync(osPdf)) await buildFixturePdf(osPdf);
  if (!fs.existsSync(distPdf)) await build55PageReferencePdf(distPdf);

  return [
    { filename: 'sample_handbook.pdf', path: samplePdf },
    { filename: 'OS_Lab_Manual_Test.pdf', path: osPdf },
    { filename: 'distributed_systems_reference.pdf', path: distPdf }
  ];
}

if (process.argv[1] && process.argv[1].endsWith('buildCorpus.js')) {
  ensureEvalCorpus().then(files => {
    console.log('Corpus ready:', files.map(f => f.filename).join(', '));
  });
}
