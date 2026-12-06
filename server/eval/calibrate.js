import fs from 'fs';
import path from 'path';
import crypto from 'crypto';
import { fileURLToPath } from 'url';
import dotenv from 'dotenv';
import { ensureEvalCorpus } from './buildCorpus.js';
import { PDFLoader } from '../src/loaders/pdfLoader.js';
import { RecursiveCharacterTextSplitter } from '../src/splitters/recursiveTextSplitter.js';
import { GeminiEmbeddings } from '../src/embeddings/geminiEmbeddings.js';
import { vectorStore } from '../src/vectorstore/vectorStore.js';
import { updateRuntimeSettings } from '../src/config/runtimeConfig.js';
import { env } from '../src/config/env.js';
import { computePercentile } from './metricsMath.js';

dotenv.config();

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DATASET_PATH = path.join(__dirname, 'dataset.json');
const EMBED_CACHE_PATH = path.resolve(__dirname, '../experiments/.embed-cache.json');

function loadCache() {
  try {
    if (fs.existsSync(EMBED_CACHE_PATH)) {
      return JSON.parse(fs.readFileSync(EMBED_CACHE_PATH, 'utf-8'));
    }
  } catch {}
  return {};
}

function saveCache(cache) {
  try {
    fs.writeFileSync(EMBED_CACHE_PATH, JSON.stringify(cache));
  } catch {}
}

function cacheKey(text, modelTag) {
  return crypto.createHash('sha256').update(`${modelTag}::${text}`).digest('hex');
}

async function embedWithCache(texts, embeddings, cache, modelTag) {
  const out = new Array(texts.length);
  const missingTexts = [];
  const missingIdx = [];
  texts.forEach((t, i) => {
    const k = cacheKey(t, modelTag);
    if (cache[k]) {
      out[i] = cache[k];
    } else {
      missingTexts.push(t);
      missingIdx.push(i);
    }
  });
  if (missingTexts.length > 0) {
    const vecs = await embeddings.embedDocuments(missingTexts);
    missingIdx.forEach((origI, j) => {
      const k = cacheKey(texts[origI], modelTag);
      cache[k] = vecs[j];
      out[origI] = vecs[j];
    });
    saveCache(cache);
  }
  return out;
}

function summarizeDist(arr) {
  if (!arr.length) return { count: 0, min: 0, p10: 0, p50: 0, p90: 0, max: 0 };
  const sorted = [...arr].sort((a, b) => a - b);
  return {
    count: sorted.length,
    min: Number(sorted[0].toFixed(4)),
    p10: computePercentile(sorted, 10),
    p50: computePercentile(sorted, 50),
    p90: computePercentile(sorted, 90),
    max: Number(sorted[sorted.length - 1].toFixed(4))
  };
}

async function runCalibration() {
  const apiKey = (process.env.GEMINI_API_KEY || '').trim();
  if (!apiKey) {
    console.error('ERROR: GEMINI_API_KEY is required for threshold calibration.');
    process.exit(1);
  }

  const corpusFiles = await ensureEvalCorpus();
  const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 500, chunkOverlap: 50 });
  const embeddings = new GeminiEmbeddings({ apiKey, modelName: env.GEMINI_EMBED_MODEL, outputDimensionality: env.GEMINI_EMBED_DIM });
  const modelTag = `${embeddings.modelName}-${env.GEMINI_EMBED_DIM}`;
  const cache = loadCache();

  vectorStore.chunks.clear();
  vectorStore.bm25.clear();

  for (const item of corpusFiles) {
    const pdfBuffer = fs.readFileSync(item.path);
    const parsed = await PDFLoader.load(pdfBuffer, { filename: item.filename });
    const documentId = `cal_${crypto.randomUUID().slice(0, 8)}`;
    const rawChunks = splitter.splitPages(parsed.pages, {
      source: item.filename,
      filename: item.filename,
      documentId
    });
    const vectors = await embedWithCache(rawChunks.map(c => c.content), embeddings, cache, modelTag);
    vectorStore.indexDocument({
      documentId,
      ownerId: 'default',
      filename: item.filename,
      documentType: 'pdf',
      numPages: parsed.numPages,
      numChunks: rawChunks.length,
      chunks: rawChunks.map((c, i) => ({ ...c, ownerId: 'default', embedding: vectors[i] }))
    });
  }

  const dataset = JSON.parse(fs.readFileSync(DATASET_PATH, 'utf-8'));
  const queryVectors = await embedWithCache(
    dataset.map(q => `QUERY::${q.question}`),
    embeddings,
    cache,
    modelTag
  );

  const goldSem = [];
  const nonGoldSem = [];
  const goldBm25 = [];
  const nonGoldBm25 = [];
  const goldFused = [];
  const nonGoldFused = [];

  for (let qi = 0; qi < dataset.length; qi++) {
    const q = dataset[qi];
    const results = await vectorStore.search({
      queryEmbedding: queryVectors[qi],
      queryText: q.question,
      mode: 'hybrid',
      topK: 10,
      ownerId: 'default'
    });

    const targetPages = q.expectedPages || (q.expectedPage ? [q.expectedPage] : []);
    for (const r of results) {
      const isGold = !q.outOfScope && r.file === q.expectedFile && targetPages.map(Number).includes(Number(r.page));
      if (isGold) {
        goldSem.push(r.semanticScore || 0);
        goldBm25.push(r.bm25Score || 0);
        goldFused.push(r.fusedScore || 0);
      } else {
        nonGoldSem.push(r.semanticScore || 0);
        nonGoldBm25.push(r.bm25Score || 0);
        nonGoldFused.push(r.fusedScore || 0);
      }
    }
  }

  const dist = {
    goldSemantic: summarizeDist(goldSem),
    nonGoldSemantic: summarizeDist(nonGoldSem),
    goldBm25: summarizeDist(goldBm25),
    nonGoldBm25: summarizeDist(nonGoldBm25),
    goldFused: summarizeDist(goldFused),
    nonGoldFused: summarizeDist(nonGoldFused)
  };

  console.log('\n=== Score Distributions (Gold vs Non-Gold) ===');
  console.table(dist);

  const semanticThreshold = Number(
    Math.max(0.25, Math.min(0.65, (dist.goldSemantic.p10 + dist.nonGoldSemantic.p90) / 2)).toFixed(3)
  );
  const keywordBm25Threshold = Number(
    Math.max(0.08, Math.min(0.4, (dist.goldBm25.p10 + dist.nonGoldBm25.p90) / 2)).toFixed(3)
  );
  const hybridMinSemantic = Number(Math.max(0.2, semanticThreshold - 0.08).toFixed(3));
  const hybridMinBm25 = Number(Math.max(0.08, keywordBm25Threshold - 0.02).toFixed(3));
  const hybridMinFused = Number(
    Math.max(0.005, Math.min(0.25, (dist.goldFused.p10 + dist.nonGoldFused.p90) / 2)).toFixed(4)
  );

  const recommended = {
    semanticThreshold,
    keywordBm25Threshold,
    hybridMinSemantic,
    hybridMinBm25,
    hybridMinFused
  };

  const saved = updateRuntimeSettings(recommended);
  console.log('\n=== Calibrated Thresholds Written to data/settings.json ===');
  console.log(JSON.stringify(recommended, null, 2));
  return saved;
}

runCalibration().catch(err => {
  console.error('Calibration failed:', err);
  process.exit(1);
});
