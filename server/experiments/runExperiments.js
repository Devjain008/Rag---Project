import fs from 'fs';
import path from 'path';
import crypto from 'crypto';
import { fileURLToPath } from 'url';
import dotenv from 'dotenv';
import { ensureEvalCorpus } from '../eval/buildCorpus.js';
import { PDFLoader } from '../src/loaders/pdfLoader.js';
import { RecursiveCharacterTextSplitter } from '../src/splitters/recursiveTextSplitter.js';
import { GeminiEmbeddings } from '../src/embeddings/geminiEmbeddings.js';
import { vectorStore } from '../src/vectorstore/vectorStore.js';
import { rerankCandidates } from '../src/rag/reranker.js';
import { env } from '../src/config/env.js';
import {
  computeContextPrecision,
  computeContextRecall
} from '../src/eval/judges/ragasJudges.js';
import {
  computeHitAtK,
  computeReciprocalRank,
  computePercentile,
  computeBootstrapCI,
  intervalsOverlap
} from '../eval/metricsMath.js';

dotenv.config();

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DATASET_PATH = path.resolve(__dirname, '../eval/dataset.json');
const OUTPUT_PATH = path.join(__dirname, 'results.json');
const EMBED_CACHE_PATH = path.join(__dirname, '.embed-cache.json');

const BASELINE = {
  name: 'baseline (hybrid, c=500, o=50, k=5)',
  factor: 'baseline',
  chunkSize: 500,
  overlap: 50,
  topK: 5,
  mode: 'hybrid',
  rerank: false,
  multiQuery: false
};

const ABLATION_CONFIGS = [
  BASELINE,
  { ...BASELINE, name: 'chunkSize=300', factor: 'chunkSize', chunkSize: 300 },
  { ...BASELINE, name: 'chunkSize=800', factor: 'chunkSize', chunkSize: 800 },
  { ...BASELINE, name: 'overlap=0', factor: 'overlap', overlap: 0 },
  { ...BASELINE, name: 'overlap=100', factor: 'overlap', overlap: 100 },
  { ...BASELINE, name: 'topK=3', factor: 'topK', topK: 3 },
  { ...BASELINE, name: 'topK=8', factor: 'topK', topK: 8 },
  { ...BASELINE, name: 'mode=keyword', factor: 'mode', mode: 'keyword' },
  { ...BASELINE, name: 'mode=semantic', factor: 'mode', mode: 'semantic' },
  { ...BASELINE, name: 'rerank=on (MMR/Gemini)', factor: 'rerank', rerank: true },
  { ...BASELINE, name: 'multiQuery=on', factor: 'multiQuery', multiQuery: true }
];

function loadEmbedCache() {
  try {
    if (fs.existsSync(EMBED_CACHE_PATH)) {
      return JSON.parse(fs.readFileSync(EMBED_CACHE_PATH, 'utf-8'));
    }
  } catch {
    // Ignore corrupt cache
  }
  return {};
}

function saveEmbedCache(cache) {
  try {
    fs.writeFileSync(EMBED_CACHE_PATH, JSON.stringify(cache));
  } catch {
    // Ignore write failure
  }
}

function hashText(text, model) {
  return crypto.createHash('sha256').update(`${model}::${text}`).digest('hex');
}

async function getCachedQueryEmbedding(query, embeddings, embedCache, modelTag) {
  const key = hashText(`QUERY::${query}`, modelTag);
  if (embedCache[key]) return embedCache[key];
  const vec = await embeddings.embedQuery(query);
  embedCache[key] = vec;
  return vec;
}

async function runSingleConfig(cfg, parsedCorpus, dataset, embeddings, embedCache, modelTag, apiKey) {
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: cfg.chunkSize,
    chunkOverlap: cfg.overlap
  });

  vectorStore.chunks.clear();
  vectorStore.bm25.clear();

  let totalChunks = 0;

  for (const docItem of parsedCorpus) {
    const docId = `exp_${docItem.filename}_${cfg.chunkSize}_${cfg.overlap}`;
    const rawChunks = splitter.splitPages(docItem.parsed.pages, {
      source: docItem.filename,
      filename: docItem.filename,
      documentId: docId
    });

    const missingTexts = [];
    const missingIndices = [];
    const vectors = new Array(rawChunks.length);

    rawChunks.forEach((c, idx) => {
      const key = hashText(c.content, modelTag);
      if (embedCache[key]) {
        vectors[idx] = embedCache[key];
      } else {
        missingIndices.push(idx);
        missingTexts.push(c.content);
      }
    });

    if (missingTexts.length > 0) {
      const computed = await embeddings.embedDocuments(missingTexts);
      missingIndices.forEach((origIdx, i) => {
        const key = hashText(rawChunks[origIdx].content, modelTag);
        embedCache[key] = computed[i];
        vectors[origIdx] = computed[i];
      });
    }

    totalChunks += rawChunks.length;
    vectorStore.indexDocument({
      documentId: docId,
      ownerId: 'default',
      filename: docItem.filename,
      documentType: 'pdf',
      numPages: docItem.parsed.numPages,
      numChunks: rawChunks.length,
      chunks: rawChunks.map((c, i) => ({ ...c, ownerId: 'default', embedding: vectors[i] }))
    });
  }

  const inScope = dataset.filter(d => !d.outOfScope);
  const hit3Arr = [];
  const mrrArr = [];
  let recallSum = 0;
  let precisionSum = 0;
  let totalTokens = 0;
  const latencies = [];

  for (const item of inScope) {
    const t0 = performance.now();
    const queries = cfg.multiQuery
      ? [item.question, `${item.question} explanation`]
      : [item.question];

    let retrieved = [];
    if (queries.length === 1) {
      const qVec = cfg.mode !== 'keyword'
        ? await getCachedQueryEmbedding(queries[0], embeddings, embedCache, modelTag)
        : null;
      retrieved = await vectorStore.search({
        queryEmbedding: qVec,
        queryText: queries[0],
        mode: cfg.mode,
        topK: cfg.rerank ? Math.max(15, cfg.topK * 3) : cfg.topK,
        ownerId: 'default'
      });
    } else {
      const lists = await Promise.all(
        queries.map(async q => {
          const qVec = cfg.mode !== 'keyword'
            ? await getCachedQueryEmbedding(q, embeddings, embedCache, modelTag)
            : null;
          return vectorStore.search({
            queryEmbedding: qVec,
            queryText: q,
            mode: cfg.mode,
            topK: cfg.topK * 2,
            ownerId: 'default'
          });
        })
      );
      const rrfScores = new Map();
      const byId = new Map();
      for (const l of lists) {
        l.forEach((c, idx) => {
          rrfScores.set(c.chunkId, (rrfScores.get(c.chunkId) || 0) + 1 / (60 + idx + 1));
          if (!byId.has(c.chunkId)) byId.set(c.chunkId, c);
        });
      }
      retrieved = Array.from(byId.values())
        .map(c => ({ ...c, fusedScore: rrfScores.get(c.chunkId) || 0 }))
        .sort((a, b) => b.fusedScore - a.fusedScore)
        .slice(0, cfg.rerank ? Math.max(15, cfg.topK * 3) : cfg.topK);
    }

    if (cfg.rerank && retrieved.length > 0) {
      retrieved = await rerankCandidates({
        question: item.question,
        candidates: retrieved,
        topK: cfg.topK,
        apiKey
      });
    } else {
      retrieved = retrieved.slice(0, cfg.topK);
    }

    const elapsed = Number((performance.now() - t0).toFixed(2));
    latencies.push(elapsed);

    const targetPage = item.expectedPages || item.expectedPage;
    const h3 = computeHitAtK(retrieved, item.expectedFile, targetPage, Math.min(3, cfg.topK));
    const rr = computeReciprocalRank(retrieved, item.expectedFile, targetPage);
    const rec = computeContextRecall(retrieved, item.expectedFile, Array.isArray(targetPage) ? targetPage[0] : targetPage);
    const prec = computeContextPrecision(retrieved, item.expectedFile, Array.isArray(targetPage) ? targetPage[0] : targetPage);

    const ctxChars = retrieved.reduce((s, c) => s + (c.text?.length || 0), 0);
    totalTokens += Math.ceil(ctxChars / 4) + 120;

    hit3Arr.push(h3);
    mrrArr.push(rr);
    recallSum += rec;
    precisionSum += prec;
  }

  const n = inScope.length || 1;
  const hitAt3CI = computeBootstrapCI(hit3Arr, 1000, 0.95, 42);
  const mrrCI = computeBootstrapCI(mrrArr, 1000, 0.95, 42);

  return {
    name: cfg.name,
    factor: cfg.factor,
    config: {
      chunkSize: cfg.chunkSize,
      overlap: cfg.overlap,
      topK: cfg.topK,
      mode: cfg.mode,
      rerank: cfg.rerank,
      multiQuery: cfg.multiQuery
    },
    numChunks: totalChunks,
    hitAt3: hitAt3CI.mean,
    hitAt3CI,
    mrr: mrrCI.mean,
    mrrCI,
    recallAtK: Number((recallSum / n).toFixed(4)),
    contextPrecision: Number((precisionSum / n).toFixed(4)),
    avgLatencyMs: Number((latencies.reduce((a, b) => a + b, 0) / latencies.length).toFixed(2)),
    p95LatencyMs: computePercentile(latencies, 95),
    avgTokensPerAnswer: Math.round(totalTokens / n)
  };
}

async function main() {
  console.log('=== Running One-Factor-At-A-Time Ablation Experiments (Real Gemini + 95% CI) ===');
  const apiKey = (process.env.GEMINI_API_KEY || '').trim();
  if (!apiKey) {
    console.error('ERROR: GEMINI_API_KEY is required to run ablation experiments.');
    process.exit(1);
  }

  const corpusFiles = await ensureEvalCorpus();
  const parsedCorpus = [];
  for (const item of corpusFiles) {
    const parsed = await PDFLoader.load(fs.readFileSync(item.path), { filename: item.filename });
    parsedCorpus.push({ filename: item.filename, parsed });
  }

  const dataset = JSON.parse(fs.readFileSync(DATASET_PATH, 'utf-8'));
  const embeddings = new GeminiEmbeddings({ apiKey, modelName: env.GEMINI_EMBED_MODEL, outputDimensionality: env.GEMINI_EMBED_DIM });
  const modelTag = `${embeddings.modelName}-${env.GEMINI_EMBED_DIM}`;
  const embedCache = loadEmbedCache();

  const runs = [];
  for (const cfg of ABLATION_CONFIGS) {
    console.log(`Running ${cfg.name}...`);
    const res = await runSingleConfig(cfg, parsedCorpus, dataset, embeddings, embedCache, modelTag, apiKey);
    runs.push(res);
  }
  saveEmbedCache(embedCache);

  const baseline = runs[0];
  const runsWithDelta = runs.map(r => {
    const mrrSignificant = !intervalsOverlap(r.mrrCI, baseline.mrrCI);
    const hit3Significant = !intervalsOverlap(r.hitAt3CI, baseline.hitAt3CI);
    return {
      ...r,
      deltaMrr: Number((r.mrr - baseline.mrr).toFixed(4)),
      deltaHit3: Number((r.hitAt3 - baseline.hitAt3).toFixed(4)),
      deltaLatencyMs: Number((r.avgLatencyMs - baseline.avgLatencyMs).toFixed(2)),
      significantVsBaseline: (mrrSignificant || hit3Significant) && r.mrr > baseline.mrr
    };
  });

  const significantCandidates = runsWithDelta
    .filter(r => r.factor !== 'baseline' && r.significantVsBaseline)
    .sort((a, b) => b.mrr - a.mrr);

  let winner = null;
  let recommendation = 'No statistically significant difference from baseline (95% bootstrap CIs overlap across all variants).';

  if (significantCandidates.length > 0) {
    const best = significantCandidates[0];
    winner = {
      name: best.name,
      config: best.config,
      mrr: best.mrr,
      mrrCI: best.mrrCI,
      hitAt3: best.hitAt3,
      hitAt3CI: best.hitAt3CI,
      recallAtK: best.recallAtK,
      avgLatencyMs: best.avgLatencyMs
    };
    recommendation = `Statistically significant winner: "${best.name}" with MRR ${best.mrr} [${best.mrrCI.lower}, ${best.mrrCI.upper}] vs baseline ${baseline.mrr} [${baseline.mrrCI.lower}, ${baseline.mrrCI.upper}].`;
  }

  const output = {
    generatedAt: new Date().toISOString(),
    embeddingProvider: 'gemini-rest',
    embeddingModel: embeddings.modelName,
    embeddingDim: env.GEMINI_EMBED_DIM,
    dataset: 'eval/dataset.json',
    datasetSize: dataset.length,
    inScopeQuestions: dataset.filter(d => !d.outOfScope).length,
    baseline: baseline.config,
    significantWinner: Boolean(winner),
    winner,
    recommendation,
    runs: runsWithDelta
  };

  fs.writeFileSync(OUTPUT_PATH, JSON.stringify(output, null, 2));
  console.table(runsWithDelta.map(r => ({
    name: r.name,
    'hitAt3 (95% CI)': `${r.hitAt3} [${r.hitAt3CI.lower}, ${r.hitAt3CI.upper}]`,
    'mrr (95% CI)': `${r.mrr} [${r.mrrCI.lower}, ${r.mrrCI.upper}]`,
    deltaMrr: r.deltaMrr,
    sigGain: r.significantVsBaseline,
    avgMs: r.avgLatencyMs
  })));
  console.log('\n' + recommendation);
  console.log('Saved to', OUTPUT_PATH);
}

main().catch(err => {
  console.error('Experiments failed:', err);
  process.exit(1);
});
