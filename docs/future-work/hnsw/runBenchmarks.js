import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { performance } from 'perf_hooks';
import { vectorStore, cosineSimilarity } from '../src/vectorstore/vectorStore.js';
import { HNSWStore } from '../src/vectorstore/hnswStore.js';
import { answerCache, buildAnswerCacheKey } from '../src/cache/queryCache.js';
import { computePercentile } from '../eval/metricsMath.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const BENCHMARK_OUT = path.join(__dirname, 'benchmarks.json');

function randomUnitVec(dim = 768) {
  const vec = new Float32Array(dim);
  let norm = 0;
  for (let i = 0; i < dim; i++) {
    const v = Math.random() * 2 - 1;
    vec[i] = v;
    norm += v * v;
  }
  const s = Math.sqrt(norm) || 1;
  for (let i = 0; i < dim; i++) vec[i] /= s;
  return vec;
}

async function runCacheBenchmark() {
  vectorStore.chunks.clear();
  vectorStore.bm25.clear();
  const sampleChunks = [];
  for (let i = 0; i < 40; i++) {
    sampleChunks.push({
      chunkId: `bench_${i}`,
      chunkIndex: i,
      documentId: 'bench_doc',
      file: 'bench.pdf',
      page: (i % 16) + 1,
      text: `Benchmark chunk ${i} discussing HNSW logarithmic search O(log N) and hybrid BM25 RRF fusion.`,
      embedding: randomUnitVec(64)
    });
  }
  vectorStore.add(sampleChunks);

  const queries = [];
  for (let i = 0; i < 50; i++) {
    // 10 unique queries repeated across 50 requests
    queries.push(`Query topic ${i % 10} HNSW hybrid search`);
  }

  // 1. Without cache
  const uncachedLatencies = [];
  const tUncachedStart = performance.now();
  for (const q of queries) {
    const t0 = performance.now();
    await vectorStore.search({
      queryEmbedding: randomUnitVec(64),
      queryText: q,
      mode: 'hybrid',
      topK: 5
    });
    uncachedLatencies.push(performance.now() - t0);
  }
  const uncachedTotalMs = performance.now() - tUncachedStart;

  // 2. With cache
  answerCache.clear();
  const cachedLatencies = [];
  let cacheHits = 0;
  const tCachedStart = performance.now();
  for (const q of queries) {
    const t0 = performance.now();
    const key = buildAnswerCacheKey({ question: q, config: { mode: 'hybrid', topK: 5 }, docsVersion: vectorStore.docsVersion });
    let hit = answerCache.get(key);
    if (hit) {
      cacheHits++;
    } else {
      const res = await vectorStore.search({
        queryEmbedding: randomUnitVec(64),
        queryText: q,
        mode: 'hybrid',
        topK: 5
      });
      answerCache.set(key, res);
    }
    cachedLatencies.push(performance.now() - t0);
  }
  const cachedTotalMs = performance.now() - tCachedStart;

  return {
    totalQueries: 50,
    uniqueQueries: 10,
    cacheHits,
    withoutCache: {
      p50Ms: computePercentile(uncachedLatencies, 50),
      p95Ms: computePercentile(uncachedLatencies, 95),
      throughputQps: Number((50 / (uncachedTotalMs / 1000)).toFixed(1))
    },
    withCache: {
      p50Ms: computePercentile(cachedLatencies, 50),
      p95Ms: computePercentile(cachedLatencies, 95),
      throughputQps: Number((50 / (cachedTotalMs / 1000)).toFixed(1))
    }
  };
}

function runScalingBenchmark() {
  const sizes = [1000, 10000, 100000];
  const dim = 768;
  const k = 10;
  const numQueries = 5;
  const results = [];

  for (const n of sizes) {
    const vectors = new Array(n);
    for (let i = 0; i < n; i++) {
      vectors[i] = { chunkId: `v_${i}`, documentId: 'syn', page: 1, embedding: randomUnitVec(dim) };
    }

    const hnsw = new HNSWStore({ M: 6, efConstruction: 12, efSearch: 24 });
    const buildStart = performance.now();
    hnsw.add(vectors);
    const hnswBuildMs = Number((performance.now() - buildStart).toFixed(1));

    const bruteLatencies = [];
    const hnswLatencies = [];
    let recallSum = 0;

    for (let q = 0; q < numQueries; q++) {
      const qVec = randomUnitVec(dim);

      const tb0 = performance.now();
      const bruteTop = vectors
        .map(v => ({ id: v.chunkId, sim: cosineSimilarity(qVec, v.embedding) }))
        .sort((a, b) => b.sim - a.sim)
        .slice(0, k);
      bruteLatencies.push(performance.now() - tb0);

      const th0 = performance.now();
      const hnswTop = hnsw.search(qVec, k);
      hnswLatencies.push(performance.now() - th0);

      const truthSet = new Set(bruteTop.map(x => x.id));
      const matched = hnswTop.filter(x => truthSet.has(x.chunkId)).length;
      recallSum += matched / k;
    }

    results.push({
      vectorCount: n,
      dim,
      k,
      hnswBuildMs,
      bruteForceAvgMs: Number((bruteLatencies.reduce((a, b) => a + b, 0) / numQueries).toFixed(3)),
      hnswAvgMs: Number((hnswLatencies.reduce((a, b) => a + b, 0) / numQueries).toFixed(3)),
      hnswRecallAt10: Number((recallSum / numQueries).toFixed(4))
    });
  }

  return results;
}

async function main() {
  console.log('=== Running 50-Query Cache Benchmark & HNSW Scaling Benchmark ===');
  const cacheBench = await runCacheBenchmark();
  console.log('Cache benchmark:', cacheBench);

  const scaleBench = runScalingBenchmark();
  console.table(scaleBench);

  const output = {
    generatedAt: new Date().toISOString(),
    cacheBenchmark: cacheBench,
    scalingBenchmark: scaleBench
  };
  fs.writeFileSync(BENCHMARK_OUT, JSON.stringify(output, null, 2));
  console.log('Saved benchmarks to', BENCHMARK_OUT);
}

main().catch(err => {
  console.error('Benchmarks failed:', err);
  process.exit(1);
});
