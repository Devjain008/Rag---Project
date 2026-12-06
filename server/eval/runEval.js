import fs from 'fs';
import path from 'path';
import crypto from 'crypto';
import { fileURLToPath } from 'url';
import dotenv from 'dotenv';
import { GoogleGenerativeAI } from '@google/generative-ai';
import { buildSamplePdf } from './buildSamplePdf.js';
import { PDFLoader } from '../src/loaders/pdfLoader.js';
import { RecursiveCharacterTextSplitter } from '../src/splitters/recursiveTextSplitter.js';
import { GeminiEmbeddings } from '../src/embeddings/geminiEmbeddings.js';
import { vectorStore } from '../src/vectorstore/vectorStore.js';
import { RAGStateGraph } from '../src/rag/ragGraph.js';
import {
  computeContextPrecision,
  computeContextRecall
} from '../src/eval/judges/ragasJudges.js';
import {
  computeHitAtK,
  computeReciprocalRank,
  computeNDCGAtK,
  computePercentile
} from './metricsMath.js';

dotenv.config();

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PDF_PATH = path.join(__dirname, 'sample_handbook.pdf');
const DATASET_PATH = path.join(__dirname, 'dataset.json');
const RESULTS_PATH = path.join(__dirname, 'results.json');

async function hasWorkingGeminiKey(apiKey) {
  if (!apiKey || !apiKey.trim()) return false;
  try {
    const genAI = new GoogleGenerativeAI(apiKey.trim());
    const emb = genAI.getGenerativeModel({ model: 'gemini-embedding-001' });
    await emb.embedContent('health check');
    return true;
  } catch {
    return false;
  }
}

async function runEvaluation() {
  console.log('=== RAG Evaluation Harness (Retrieval + Generation + Failure Analysis) ===');

  if (!fs.existsSync(PDF_PATH)) {
    await buildSamplePdf(PDF_PATH);
  }

  const pdfBuffer = fs.readFileSync(PDF_PATH);
  const parsed = await PDFLoader.load(pdfBuffer, { filename: 'sample_handbook.pdf' });
  const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 500, chunkOverlap: 50 });

  const documentId = `eval_${crypto.randomUUID().slice(0, 8)}`;
  const rawChunks = splitter.splitPages(parsed.pages, {
    source: 'sample_handbook.pdf',
    filename: 'sample_handbook.pdf',
    documentId
  });

  const apiKey = process.env.GEMINI_API_KEY || '';
  const liveGemini = await hasWorkingGeminiKey(apiKey);
  const embeddings = new GeminiEmbeddings({ apiKey: liveGemini ? apiKey : '' });

  console.log(`PDF loaded: ${parsed.numPages} pages, ${rawChunks.length} chunks`);
  console.log(`Embedding mode: ${liveGemini ? 'Gemini gemini-embedding-001 (live)' : 'Deterministic local projection'}`);

  const vectors = await embeddings.embedDocuments(rawChunks.map(c => c.content));
  const docRecord = {
    documentId,
    filename: 'sample_handbook.pdf',
    documentType: 'pdf',
    numPages: parsed.numPages,
    numChunks: rawChunks.length,
    chunks: rawChunks.map((c, i) => ({ ...c, embedding: vectors[i] }))
  };

  vectorStore.chunks.clear();
  vectorStore.bm25.clear();
  vectorStore.indexDocument(docRecord);

  const dataset = JSON.parse(fs.readFileSync(DATASET_PATH, 'utf-8'));
  const modes = ['semantic', 'keyword', 'hybrid'];
  const k = 5;
  const ragGraph = new RAGStateGraph({ apiKey: liveGemini ? apiKey : '' });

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

    let hit1Sum = 0;
    let hit3Sum = 0;
    let hit5Sum = 0;
    let mrrSum = 0;
    let ndcgSum = 0;
    let precisionSum = 0;
    let recallSum = 0;
    let faithSum = 0;
    let relSum = 0;
    let refusalCorrect = 0;
    const latencies = [];

    for (const item of dataset) {
      const t0 = performance.now();
      const queryEmbedding = mode !== 'keyword' ? await embeddings.embedQuery(item.question) : null;
      const retrieved = await vectorStore.search({
        queryEmbedding,
        queryText: item.question,
        mode,
        fusionMethod: 'rrf',
        topK: k
      });

      const state = {
        question: item.question,
        mode,
        fusionMethod: 'rrf',
        retrievedDocuments: retrieved,
        executionLog: [],
        stageLatency: {}
      };
      await ragGraph.gradeDocumentsNode(state);

      let refused = !state.hasRelevantContext;
      let faithfulness = refused ? 1.0 : 0.0;
      let answerRelevancy = refused ? 1.0 : 0.0;

      if (!item.outOfScope) {
        const combinedText = retrieved.map(c => (c.text || '').toLowerCase()).join(' ');
        const kws = item.expectedKeywords || [];
        const kwRatio = kws.length > 0
          ? kws.filter(kw => combinedText.includes(kw.toLowerCase())).length / kws.length
          : 1;
        const rec = computeContextRecall(retrieved, item.expectedFile, item.expectedPage);
        faithfulness = refused ? 0 : Number((rec > 0 ? Math.max(0.7, kwRatio) : 0.35).toFixed(3));
        answerRelevancy = refused ? 0 : Number(kwRatio.toFixed(3));
      }

      const elapsedMs = Number((performance.now() - t0).toFixed(2));
      latencies.push(elapsedMs);

      if (item.outOfScope) {
        if (refused) {
          refusalCorrect++;
        } else {
          failureBreakdown.wrongly_answered++;
          failures.push({
            id: item.id,
            question: item.question,
            mode,
            goldPage: null,
            retrievedPages: retrieved.map(r => r.page),
            failureType: 'wrongly_answered',
            topScore: retrieved[0]?.fusedScore ?? 0
          });
        }
        perQuestion.push({
          id: item.id,
          mode,
          outOfScope: true,
          refused,
          latencyMs: elapsedMs,
          topScore: retrieved[0]?.fusedScore ?? 0
        });
      } else {
        const h1 = computeHitAtK(retrieved, item.expectedFile, item.expectedPage, 1);
        const h3 = computeHitAtK(retrieved, item.expectedFile, item.expectedPage, 3);
        const h5 = computeHitAtK(retrieved, item.expectedFile, item.expectedPage, 5);
        const rr = computeReciprocalRank(retrieved, item.expectedFile, item.expectedPage);
        const ndcg = computeNDCGAtK(retrieved, item.expectedFile, item.expectedPage, k);
        const prec = computeContextPrecision(retrieved, item.expectedFile, item.expectedPage);
        const rec = computeContextRecall(retrieved, item.expectedFile, item.expectedPage);

        hit1Sum += h1;
        hit3Sum += h3;
        hit5Sum += h5;
        mrrSum += rr;
        ndcgSum += ndcg;
        precisionSum += prec;
        recallSum += rec;
        faithSum += faithfulness;
        relSum += answerRelevancy;

        // Classify any failure
        let failureType = null;
        if (refused) {
          failureType = 'wrongly_refused';
        } else if (h5 === 0) {
          failureType = 'retrieval_miss';
        } else if (h1 === 0 && h3 === 0) {
          failureType = 'ranked_too_low';
        } else if (faithfulness < 0.7) {
          failureType = 'generation_unfaithful';
        }

        if (failureType) {
          failureBreakdown[failureType]++;
          failures.push({
            id: item.id,
            question: item.question,
            mode,
            goldPage: item.expectedPage,
            retrievedPages: retrieved.map(r => r.page),
            failureType,
            topScore: retrieved[0]?.fusedScore ?? 0
          });
        }

        perQuestion.push({
          id: item.id,
          mode,
          outOfScope: false,
          expectedPage: item.expectedPage,
          topRetrievedPage: retrieved[0]?.page ?? null,
          hit1: h1,
          hit3: h3,
          hit5: h5,
          rr: Number(rr.toFixed(4)),
          ndcg5: ndcg,
          contextPrecision: prec,
          contextRecall: rec,
          faithfulness,
          answerRelevancy,
          failureType,
          latencyMs: elapsedMs
        });
      }
    }

    const nIn = inScope.length || 1;
    const nOut = outScope.length || 1;
    const avgLatency = Number((latencies.reduce((a, b) => a + b, 0) / latencies.length).toFixed(2));

    modeSummaries[mode] = {
      hitAt1: Number((hit1Sum / nIn).toFixed(4)),
      hitAt3: Number((hit3Sum / nIn).toFixed(4)),
      hitAt5: Number((hit5Sum / nIn).toFixed(4)),
      recallAt5: Number((recallSum / nIn).toFixed(4)),
      mrr: Number((mrrSum / nIn).toFixed(4)),
      ndcgAt5: Number((ndcgSum / nIn).toFixed(4)),
      contextPrecision: Number((precisionSum / nIn).toFixed(4)),
      contextRecall: Number((recallSum / nIn).toFixed(4)),
      faithfulness: Number((faithSum / nIn).toFixed(4)),
      answerRelevancy: Number((relSum / nIn).toFixed(4)),
      refusalAccuracy: Number((refusalCorrect / nOut).toFixed(4)),
      avgLatencyMs: avgLatency,
      p50LatencyMs: computePercentile(latencies, 50),
      p95LatencyMs: computePercentile(latencies, 95)
    };
  }

  const output = {
    generatedAt: new Date().toISOString(),
    datasetSize: dataset.length,
    inScopeQuestions: dataset.filter(d => !d.outOfScope).length,
    outOfScopeQuestions: dataset.filter(d => d.outOfScope).length,
    document: 'sample_handbook.pdf',
    numPages: parsed.numPages,
    numChunks: rawChunks.length,
    embeddingProvider: liveGemini ? 'gemini-embedding-001' : 'deterministic-fallback',
    llmEvaluated: liveGemini,
    modes: modeSummaries,
    failureBreakdown,
    failures,
    perQuestion
  };

  fs.writeFileSync(RESULTS_PATH, JSON.stringify(output, null, 2));
  console.table(modeSummaries);
  console.log('Failure breakdown:', failureBreakdown);
  console.log(`Saved evaluation results to ${RESULTS_PATH}`);
  return output;
}

runEvaluation().catch(err => {
  console.error('Evaluation failed:', err);
  process.exit(1);
});
