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
import { RAGStateGraph } from '../src/rag/ragGraph.js';
import { env } from '../src/config/env.js';
import {
  computeContextPrecision,
  computeContextRecall
} from '../src/eval/judges/ragasJudges.js';
import {
  computeHitAtK,
  computeReciprocalRank,
  computeNDCGAtK,
  computePercentile,
  computeBootstrapCI
} from './metricsMath.js';

dotenv.config();

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DATASET_PATH = path.join(__dirname, 'dataset.json');
const RESULTS_PATH = path.join(__dirname, 'results.json');
const EMBED_CACHE_PATH = path.resolve(__dirname, '../experiments/.embed-cache.json');

const sleep = ms => new Promise(r => setTimeout(r, ms));

function loadEmbedCache() {
  try {
    if (fs.existsSync(EMBED_CACHE_PATH)) {
      return JSON.parse(fs.readFileSync(EMBED_CACHE_PATH, 'utf-8'));
    }
  } catch {}
  return {};
}

function saveEmbedCache(cache) {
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
    saveEmbedCache(cache);
  }
  return out;
}

async function runEvaluation() {
  console.log('=== RAG Evaluation Harness (Real Gemini Embeddings + LLM Judge + 95% Bootstrap CI) ===');

  const apiKey = (process.env.GEMINI_API_KEY || '').trim();
  if (!apiKey) {
    console.error('ERROR: GEMINI_API_KEY is required to run real evaluation. Refusing silent fallback embeddings.');
    process.exit(1);
  }

  const corpusFiles = await ensureEvalCorpus();
  const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 500, chunkOverlap: 50 });
  const embeddings = new GeminiEmbeddings({ apiKey, modelName: env.GEMINI_EMBED_MODEL, outputDimensionality: env.GEMINI_EMBED_DIM });
  const modelTag = `${embeddings.modelName}-${env.GEMINI_EMBED_DIM}`;
  const embedCache = loadEmbedCache();

  vectorStore.chunks.clear();
  vectorStore.bm25.clear();

  let totalChunks = 0;
  let totalPages = 0;
  const corpusSummary = [];

  for (const item of corpusFiles) {
    const pdfBuffer = fs.readFileSync(item.path);
    const parsed = await PDFLoader.load(pdfBuffer, { filename: item.filename });
    const documentId = `eval_${crypto.randomUUID().slice(0, 8)}`;
    const rawChunks = splitter.splitPages(parsed.pages, {
      source: item.filename,
      filename: item.filename,
      documentId
    });
    const vectors = await embedWithCache(rawChunks.map(c => c.content), embeddings, embedCache, modelTag);
    const docRecord = {
      documentId,
      ownerId: 'default',
      filename: item.filename,
      documentType: 'pdf',
      numPages: parsed.numPages,
      numChunks: rawChunks.length,
      embeddingModel: embeddings.modelName,
      embeddingDim: env.GEMINI_EMBED_DIM,
      chunks: rawChunks.map((c, i) => ({
        ...c,
        ownerId: 'default',
        embedding: vectors[i],
        embeddingModel: embeddings.modelName,
        embeddingDim: env.GEMINI_EMBED_DIM
      }))
    };
    vectorStore.indexDocument(docRecord);
    totalChunks += rawChunks.length;
    totalPages += parsed.numPages;
    corpusSummary.push({ filename: item.filename, pages: parsed.numPages, chunks: rawChunks.length });
  }

  console.log(`Corpus indexed: ${corpusFiles.length} docs, ${totalPages} pages, ${totalChunks} chunks (${embeddings.modelName}, ${env.GEMINI_EMBED_DIM}D)`);

  const dataset = JSON.parse(fs.readFileSync(DATASET_PATH, 'utf-8'));
  const queryVecs = await embedWithCache(dataset.map(q => `QUERY::${q.question}`), embeddings, embedCache, modelTag);
  const queryVecById = new Map(dataset.map((q, i) => [q.id, queryVecs[i]]));

  const modes = ['semantic', 'keyword', 'hybrid'];
  const k = 5;
  const ragGraph = new RAGStateGraph({ apiKey, modelName: env.GEMINI_MODEL });

  // Stratified 15-question LLM E2E + RAGAS judge sample for hybrid mode (respects free-tier 15 RPM)
  const inScopeAll = dataset.filter(d => !d.outOfScope);
  const llmSampleIds = new Set([
    ...inScopeAll.filter(q => !q.paraphrased && !q.multiPage).slice(0, 5).map(q => q.id),
    ...inScopeAll.filter(q => q.paraphrased).slice(0, 7).map(q => q.id),
    ...inScopeAll.filter(q => q.multiPage).slice(0, 3).map(q => q.id)
  ]);

  const modeSummaries = {};
  const perQuestion = [];
  const failures = [];
  const failureBreakdown = {
    retrieval_miss: 0,
    ranked_too_low: 0,
    generation_unfaithful: 0,
    wrongly_refused: 0,
    wrongly_answered: 0
  };

  for (const mode of modes) {
    const inScope = dataset.filter(d => !d.outOfScope);
    const outScope = dataset.filter(d => d.outOfScope);

    const hit1Arr = [];
    const hit3Arr = [];
    const hit5Arr = [];
    const mrrArr = [];
    const ndcgArr = [];
    const ctxPrecisionArr = [];
    const ctxRecallArr = [];
    const faithfulnessArr = [];
    const relevancyArr = [];
    const retrieveLatencies = [];
    const e2eLatencies = [];

    for (const q of inScope) {
      const targetPage = q.expectedPages || q.expectedPage;
      const tRet0 = performance.now();
      const retrieved = await vectorStore.search({
        queryEmbedding: mode === 'keyword' ? null : queryVecById.get(q.id),
        queryText: q.question,
        mode,
        topK: k,
        ownerId: 'default'
      });
      const retMs = Number((performance.now() - tRet0).toFixed(2));

      const h1 = computeHitAtK(retrieved, q.expectedFile, targetPage, 1);
      const h3 = computeHitAtK(retrieved, q.expectedFile, targetPage, 3);
      const h5 = computeHitAtK(retrieved, q.expectedFile, targetPage, 5);
      const rr = computeReciprocalRank(retrieved, q.expectedFile, targetPage);
      const ndcg = computeNDCGAtK(retrieved, q.expectedFile, targetPage, k);
      const ctxP = computeContextPrecision(retrieved, q.expectedFile, Array.isArray(targetPage) ? targetPage[0] : targetPage);
      const ctxR = computeContextRecall(retrieved, q.expectedFile, Array.isArray(targetPage) ? targetPage[0] : targetPage);

      hit1Arr.push(h1);
      hit3Arr.push(h3);
      hit5Arr.push(h5);
      mrrArr.push(rr);
      ndcgArr.push(ndcg);
      ctxPrecisionArr.push(ctxP);
      ctxRecallArr.push(ctxR);
      retrieveLatencies.push(retMs);

      let e2eMs = null;
      let faithfulness = null;
      let answerRelevancy = null;
      let refused = false;
      let traceId = null;

      if (mode === 'hybrid' && llmSampleIds.has(q.id)) {
        await sleep(4500);
        try {
          const res = await ragGraph.execute({
            question: q.question,
            mode,
            topK: k,
            runJudge: true,
            useCache: false
          });
          e2eMs = res.latencyMs || 0;
          faithfulness = res.metrics?.quality?.faithfulness ?? 0;
          answerRelevancy = res.metrics?.quality?.answerRelevancy ?? 0;
          refused = res.refused;
          traceId = res.traceId;
          e2eLatencies.push(e2eMs);
          faithfulnessArr.push(faithfulness);
          relevancyArr.push(answerRelevancy);
        } catch (err) {
          console.warn(`LLM eval skipped for ${q.id}: ${err.message}`);
        }
      }

      let failureType = null;
      if (refused) {
        failureType = 'wrongly_refused';
      } else if (h5 === 0) {
        failureType = 'retrieval_miss';
      } else if (h3 === 0 && h5 === 1) {
        failureType = 'ranked_too_low';
      } else if (faithfulness !== null && faithfulness < 0.7) {
        failureType = 'generation_unfaithful';
      }

      if (failureType) {
        failureBreakdown[failureType]++;
        failures.push({
          id: q.id,
          question: q.question,
          mode,
          expectedFile: q.expectedFile,
          goldPage: targetPage,
          retrievedPages: retrieved.map(c => ({ file: c.file, page: c.page })),
          failureType,
          faithfulness: faithfulness ?? 0,
          traceId
        });
      }

      perQuestion.push({
        id: q.id,
        mode,
        question: q.question,
        paraphrased: Boolean(q.paraphrased),
        multiPage: Boolean(q.multiPage),
        expectedFile: q.expectedFile,
        expectedPage: targetPage,
        hitAt1: h1,
        hitAt3: h3,
        hitAt5: h5,
        rr: Number(rr.toFixed(4)),
        ndcgAt5: ndcg,
        faithfulness,
        answerRelevancy,
        refused,
        retrieveMs: retMs,
        e2eMs,
        failureType
      });
    }

    // Out-of-scope refusal accuracy via real RAGStateGraph grading + structured guardrail
    let trueRefusals = 0;
    for (const oq of outScope) {
      let res;
      for (let attempt = 0; attempt < 3; attempt++) {
        try {
          res = await ragGraph.execute({
            question: oq.question,
            mode,
            topK: k,
            runJudge: false,
            useCache: false
          });
          break;
        } catch (err) {
          if ((err?.status === 429 || String(err?.message || '').includes('429')) && attempt < 2) {
            console.warn(`Rate limited on ${oq.id}; waiting 35s before retry...`);
            await sleep(35000);
          } else {
            throw err;
          }
        }
      }
      if (res.refused) {
        trueRefusals++;
      } else {
        failureBreakdown.wrongly_answered++;
        failures.push({
          id: oq.id,
          question: oq.question,
          mode,
          expectedFile: oq.expectedFile,
          goldPage: null,
          retrievedPages: (res.retrievedChunks || []).map(c => ({ file: c.file, page: c.page })),
          failureType: 'wrongly_answered',
          faithfulness: res.metrics?.quality?.faithfulness ?? 0,
          traceId: res.traceId
        });
      }
    }

    const avg = arr => (arr.length ? Number((arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(4)) : 0);
    const hitAt3CI = computeBootstrapCI(hit3Arr, 1000, 0.95, 42);
    const mrrCI = computeBootstrapCI(mrrArr, 1000, 0.95, 42);

    modeSummaries[mode] = {
      hitAt1: avg(hit1Arr),
      hitAt3: hitAt3CI.mean,
      hitAt3CI,
      hitAt5: avg(hit5Arr),
      mrr: mrrCI.mean,
      mrrCI,
      ndcgAt5: avg(ndcgArr),
      contextPrecision: avg(ctxPrecisionArr),
      contextRecall: avg(ctxRecallArr),
      faithfulness: faithfulnessArr.length ? avg(faithfulnessArr) : null,
      answerRelevancy: relevancyArr.length ? avg(relevancyArr) : null,
      llmSampleSize: faithfulnessArr.length,
      refusalAccuracy: outScope.length ? Number((trueRefusals / outScope.length).toFixed(4)) : 1,
      avgRetrieveMs: avg(retrieveLatencies),
      p95RetrieveMs: computePercentile(retrieveLatencies, 95),
      avgE2EMs: e2eLatencies.length ? avg(e2eLatencies) : null,
      p95E2EMs: e2eLatencies.length ? computePercentile(e2eLatencies, 95) : null,
      avgLatencyMs: avg(retrieveLatencies),
      p95LatencyMs: computePercentile(retrieveLatencies, 95)
    };
  }

  const output = {
    generatedAt: new Date().toISOString(),
    date: new Date().toISOString().slice(0, 10),
    embeddingProvider: 'gemini-rest',
    embeddingModel: embeddings.modelName,
    embeddingDim: env.GEMINI_EMBED_DIM,
    llmEvaluated: true,
    llmSampleSize: llmSampleIds.size,
    model: env.GEMINI_MODEL,
    datasetSize: dataset.length,
    corpusDocs: corpusSummary,
    numChunks: totalChunks,
    k,
    modeSummaries,
    failureBreakdown,
    failures,
    perQuestion
  };

  fs.writeFileSync(RESULTS_PATH, JSON.stringify(output, null, 2));
  console.log('\n=== Evaluation Summary (with 95% Bootstrap CI) ===');
  console.table(
    Object.fromEntries(
      Object.entries(modeSummaries).map(([m, s]) => [
        m,
        {
          'Hit@1': s.hitAt1,
          'Hit@3 (95% CI)': `${s.hitAt3} [${s.hitAt3CI.lower}, ${s.hitAt3CI.upper}]`,
          'MRR (95% CI)': `${s.mrr} [${s.mrrCI.lower}, ${s.mrrCI.upper}]`,
          'Faithfulness': s.faithfulness ?? 'n/a',
          'RefusalAcc': s.refusalAccuracy,
          'Ret p95(ms)': s.p95RetrieveMs,
          'E2E p95(ms)': s.p95E2EMs ?? 'n/a'
        }
      ])
    )
  );
  console.log(`Saved full evaluation results to ${RESULTS_PATH}`);
}

runEvaluation().catch(err => {
  console.error('Eval failed:', err);
  process.exit(1);
});
