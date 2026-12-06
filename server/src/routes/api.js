import express from 'express';
import multer from 'multer';
import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { z } from 'zod';
import { GoogleGenerativeAI } from '@google/generative-ai';
import { PDFLoader, WebLoader, TextLoader } from '../loaders/index.js';
import { RecursiveCharacterTextSplitter } from '../splitters/index.js';
import { GeminiEmbeddings } from '../embeddings/index.js';
import { vectorStore } from '../vectorstore/index.js';
import { RAGStateGraph, DocumentSummarizer } from '../rag/index.js';
import { DocumentModel } from '../models/Document.js';
import { ChatHistoryModel } from '../models/ChatHistory.js';
import { FeedbackModel } from '../models/Feedback.js';
import { AppError, asyncHandler } from '../middleware/errorHandler.js';
import { env } from '../config/env.js';
import { dbState } from '../db/connection.js';
import { getRuntimeSettings, updateRuntimeSettings } from '../config/runtimeConfig.js';
import { getTraceById, listTraces } from '../observability/traceStore.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const EVAL_RESULTS_PATH = path.resolve(__dirname, '../../eval/results.json');
const EXP_RESULTS_PATH = path.resolve(__dirname, '../../experiments/results.json');
const BENCH_RESULTS_PATH = path.resolve(__dirname, '../../experiments/benchmarks.json');

const router = express.Router();

const ALLOWED_MIME_BY_EXT = {
  '.pdf': ['application/pdf'],
  '.txt': ['text/plain'],
  '.md': ['text/markdown', 'text/x-markdown', 'text/plain', 'application/octet-stream']
};

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: env.MAX_FILE_SIZE_MB * 1024 * 1024,
    files: env.MAX_FILES_PER_BATCH
  },
  fileFilter: (_req, file, cb) => {
    const ext = path.extname(file.originalname || '').toLowerCase();
    const allowedMimes = ALLOWED_MIME_BY_EXT[ext];
    const mime = (file.mimetype || '').toLowerCase();
    if (!allowedMimes || !allowedMimes.includes(mime)) {
      return cb(
        new AppError(
          `Unsupported file type "${file.originalname}". Allowed: .pdf, .txt, .md`,
          415,
          'UNSUPPORTED_MEDIA_TYPE'
        )
      );
    }
    cb(null, true);
  }
});

// Shared RAG singletons
export const embeddings = new GeminiEmbeddings({ batchSize: env.EMBED_BATCH_SIZE });
export const ragGraph = new RAGStateGraph();
export const summarizer = new DocumentSummarizer();

const ingestUrlSchema = z.object({
  content: z.string().min(1, 'Content or URL is required').max(500000),
  source_type: z.enum(['url', 'text']).optional(),
  title: z.string().max(200).optional(),
  chunkSize: z.coerce.number().int().min(100).max(4000).default(500),
  overlap: z.coerce.number().int().min(0).max(1000).default(50)
});

const querySchema = z.object({
  question: z.string().trim().min(1, 'Question is required').max(2000),
  mode: z.enum(['semantic', 'keyword', 'hybrid']).optional(),
  fusionMethod: z.enum(['rrf', 'weighted']).optional(),
  alpha: z.coerce.number().min(0).max(1).optional(),
  topK: z.coerce.number().int().min(1).max(20).optional(),
  top_k: z.coerce.number().int().min(1).max(20).optional(),
  rerank: z.boolean().optional(),
  multiQuery: z.boolean().optional(),
  style: z.enum(['simple', 'detailed', 'step-by-step', 'exam']).default('simple'),
  marks: z.coerce.number().int().min(2).max(10).default(5),
  language: z.enum(['english', 'hindi', 'hinglish']).default('english'),
  documentIds: z.array(z.string()).optional(),
  document_id: z.string().nullable().optional(),
  pageMin: z.coerce.number().int().min(1).nullable().optional(),
  pageMax: z.coerce.number().int().min(1).nullable().optional(),
  fileTypes: z.array(z.string()).optional(),
  session_id: z.string().default('default'),
  stream: z.boolean().default(false),
  runJudge: z.boolean().default(true),
  useCache: z.boolean().default(true)
});

const compareSchema = z.object({
  question: z.string().trim().min(1, 'Question is required').max(2000),
  topK: z.coerce.number().int().min(1).max(20).default(4),
  alpha: z.coerce.number().min(0).max(1).default(0.5),
  fusionMethod: z.enum(['rrf', 'weighted']).default('rrf'),
  rerank: z.boolean().default(false),
  documentIds: z.array(z.string()).optional()
});

const feedbackSchema = z.object({
  sessionId: z.string().default('default'),
  messageId: z.string().min(1),
  question: z.string().optional().default(''),
  rating: z.enum(['up', 'down']),
  comment: z.string().max(1000).optional().default(''),
  mode: z.string().optional().default('hybrid')
});

function sha256(input) {
  return crypto.createHash('sha256').update(input).digest('hex');
}

function requireGeminiKey() {
  const key = (process.env.GEMINI_API_KEY || '').trim();
  if (!key) {
    throw new AppError('Add your Gemini API key', 401, 'MISSING_API_KEY');
  }
  embeddings.setApiKey(key);
  return key;
}

async function cleanupTempFile(file) {
  if (file?.path) {
    try {
      await fs.promises.unlink(file.path);
    } catch {
      // Ignore cleanup errors
    }
  }
}

async function processSingleUploadedFile(file, { chunkSize = 500, overlap = 50 } = {}) {
  const started = Date.now();
  try {
    if (!file || !file.buffer || file.buffer.length === 0) {
      throw new AppError('Uploaded file is empty', 400, 'EMPTY_FILE');
    }

    const filename = file.originalname;
    const isPdf = filename.toLowerCase().endsWith('.pdf');
    const contentHash = sha256(file.buffer);

    const existing = await DocumentModel.findOne({ contentHash });
    if (existing) {
      return {
        status: 'duplicate',
        document: existing,
        ms: Date.now() - started
      };
    }

    let pages = [];
    let text = '';
    let numPages = 1;

    if (isPdf) {
      const parsed = await PDFLoader.load(file.buffer, { filename });
      text = parsed.text;
      pages = parsed.pages;
      numPages = parsed.numPages || 1;
    } else {
      const parsed = TextLoader.load(file.buffer, { filename });
      text = parsed.text;
      pages = [{ pageNumber: 1, text }];
    }

    if (!text || !text.trim()) {
      throw new AppError(
        'No readable text found in file (scanned or image-only PDFs are not supported)',
        422,
        'EMPTY_CONTENT'
      );
    }

    const splitter = new RecursiveCharacterTextSplitter({ chunkSize, chunkOverlap: overlap });
    const documentId = `doc_${crypto.randomUUID().slice(0, 10)}`;

    const rawChunks = splitter.splitPages(pages, {
      source: filename,
      filename,
      documentId,
      isPdf,
      numPages
    });

    const embedStart = Date.now();
    const chunkVectors = await embeddings.embedDocuments(rawChunks.map(c => c.content));
    const embeddingTimeMs = Date.now() - embedStart;

    const chunks = rawChunks.map((c, i) => ({
      chunkId: c.chunkId,
      chunkIndex: c.chunkIndex,
      page: c.page,
      content: c.content,
      charCount: c.charCount,
      embedding: chunkVectors[i],
      metadata: c.metadata
    }));

    const totalIngestTimeMs = Date.now() - started;
    const metrics = {
      pages: numPages,
      chunksCreated: chunks.length,
      embeddingTimeMs,
      totalIngestTimeMs
    };

    const docRecord = await DocumentModel.create({
      documentId,
      filename,
      documentType: isPdf ? 'pdf' : 'text',
      contentHash,
      numPages,
      charCount: text.length,
      numChunks: chunks.length,
      ingestionMetrics: metrics,
      chunks
    });

    vectorStore.indexDocument(docRecord);

    return {
      status: 'indexed',
      document: docRecord,
      metrics,
      ms: totalIngestTimeMs
    };
  } finally {
    await cleanupTempFile(file);
  }
}

const handleSingleFileIngest = asyncHandler(async (req, res) => {
  requireGeminiKey();
  if (!req.file) {
    throw new AppError('No file uploaded (field name must be "file")', 400, 'NO_FILE');
  }

  const chunkSize = Number(req.body?.chunkSize || 500);
  const overlap = Number(req.body?.overlap || 50);
  if (overlap >= chunkSize) {
    throw new AppError('chunkOverlap must be less than chunkSize', 400, 'INVALID_SPLITTER_PARAMS');
  }

  const outcome = await processSingleUploadedFile(req.file, { chunkSize, overlap });
  if (outcome.status === 'duplicate') {
    throw new AppError(
      `Duplicate document detected: "${outcome.document.filename}" has identical content`,
      409,
      'DUPLICATE_DOCUMENT',
      { existingDocumentId: outcome.document.documentId }
    );
  }

  const doc = outcome.document;
  res.status(200).json({
    ok: true,
    data: {
      document_id: doc.documentId,
      filename: doc.filename,
      document_type: doc.documentType,
      num_pages: doc.numPages,
      num_chunks: doc.numChunks,
      chunks: doc.numChunks,
      file_size_kb: Number((req.file.size / 1024).toFixed(2)),
      metrics: outcome.metrics,
      chunks_overview: (doc.chunks || []).slice(0, 8).map(c => ({
        chunk_id: c.chunkId,
        index: c.chunkIndex,
        page: c.page,
        preview: c.content.slice(0, 100) + '...',
        char_count: c.charCount
      }))
    }
  });
});

const handleMultiFileIngest = asyncHandler(async (req, res) => {
  requireGeminiKey();
  const files = req.files;
  if (!Array.isArray(files) || files.length === 0) {
    throw new AppError('No files uploaded (field name must be "files")', 400, 'NO_FILES');
  }

  const chunkSize = Number(req.body?.chunkSize || 500);
  const overlap = Number(req.body?.overlap || 50);
  if (overlap >= chunkSize) {
    throw new AppError('chunkOverlap must be less than chunkSize', 400, 'INVALID_SPLITTER_PARAMS');
  }

  const results = [];
  let indexed = 0;
  let duplicate = 0;
  let failed = 0;

  for (const file of files) {
    const fileStart = Date.now();
    try {
      const outcome = await processSingleUploadedFile(file, { chunkSize, overlap });
      if (outcome.status === 'duplicate') {
        duplicate++;
        results.push({
          fileName: file.originalname,
          status: 'duplicate',
          documentId: outcome.document.documentId,
          pages: outcome.document.numPages,
          chunks: outcome.document.numChunks,
          ms: outcome.ms
        });
      } else {
        indexed++;
        results.push({
          fileName: file.originalname,
          status: 'indexed',
          documentId: outcome.document.documentId,
          pages: outcome.document.numPages,
          chunks: outcome.document.numChunks,
          ms: outcome.ms
        });
      }
    } catch (err) {
      failed++;
      results.push({
        fileName: file.originalname,
        status: 'failed',
        pages: 0,
        chunks: 0,
        ms: Date.now() - fileStart,
        error: err.message
      });
    }
  }

  res.status(200).json({
    ok: true,
    data: {
      results,
      summary: {
        total: files.length,
        indexed,
        duplicate,
        failed
      }
    }
  });
});

const handleUrlOrTextIngest = asyncHandler(async (req, res) => {
  requireGeminiKey();
  const ingestStart = Date.now();
  const parsedBody = ingestUrlSchema.parse(req.body);
  if (parsedBody.overlap >= parsedBody.chunkSize) {
    throw new AppError('overlap must be less than chunkSize', 400, 'INVALID_SPLITTER_PARAMS');
  }

  const isUrl =
    parsedBody.source_type === 'url' ||
    parsedBody.content.startsWith('http://') ||
    parsedBody.content.startsWith('https://');

  let text = parsedBody.content;
  let filename = parsedBody.title || 'Direct Text Input';
  let docType = 'text';
  let url = null;
  let pages = [{ pageNumber: 1, text }];

  if (isUrl) {
    const scraped = await WebLoader.load(parsedBody.content);
    text = scraped.text;
    filename = parsedBody.title || scraped.title;
    docType = 'url';
    url = scraped.url;
    pages = scraped.pages;
  }

  const contentHash = sha256(text);
  const existing = await DocumentModel.findOne({ contentHash });
  if (existing) {
    throw new AppError(
      `Duplicate content detected: matches "${existing.filename}"`,
      409,
      'DUPLICATE_DOCUMENT',
      { existingDocumentId: existing.documentId }
    );
  }

  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: parsedBody.chunkSize,
    chunkOverlap: parsedBody.overlap
  });
  const documentId = `doc_${crypto.randomUUID().slice(0, 10)}`;

  const rawChunks = splitter.splitPages(pages, {
    source: filename,
    filename,
    documentId,
    url,
    docType
  });

  const embedStart = Date.now();
  const chunkVectors = await embeddings.embedDocuments(rawChunks.map(c => c.content));
  const embeddingTimeMs = Date.now() - embedStart;

  const chunks = rawChunks.map((c, i) => ({
    chunkId: c.chunkId,
    chunkIndex: c.chunkIndex,
    page: c.page,
    content: c.content,
    charCount: c.charCount,
    embedding: chunkVectors[i],
    metadata: c.metadata
  }));

  const totalIngestTimeMs = Date.now() - ingestStart;
  const metrics = {
    pages: 1,
    chunksCreated: chunks.length,
    embeddingTimeMs,
    totalIngestTimeMs
  };

  const docRecord = await DocumentModel.create({
    documentId,
    filename,
    documentType: docType,
    sourceUrl: url,
    contentHash,
    numPages: 1,
    charCount: text.length,
    numChunks: chunks.length,
    ingestionMetrics: metrics,
    chunks
  });

  vectorStore.indexDocument(docRecord);

  res.status(201).json({
    ok: true,
    data: {
      document_id: documentId,
      filename,
      document_type: docType,
      num_pages: 1,
      num_chunks: chunks.length,
      chunks: chunks.length,
      metrics
    }
  });
});

// Upload & Ingest routes
router.post('/ingest/file', upload.single('file'), handleSingleFileIngest);
router.post('/upload/file', upload.single('file'), handleSingleFileIngest);
router.post('/ingest/files', upload.array('files', env.MAX_FILES_PER_BATCH), handleMultiFileIngest);
router.post('/ingest/url', handleUrlOrTextIngest);
router.post('/upload/text', handleUrlOrTextIngest);

// Query endpoint (JSON or SSE stream)
router.post('/query', asyncHandler(async (req, res) => {
  requireGeminiKey();
  const params = querySchema.parse(req.body);
  const defaults = getRuntimeSettings();
  const topK = params.topK ?? params.top_k ?? defaults.topK;
  const mode = params.mode ?? defaults.mode;
  const fusionMethod = params.fusionMethod ?? defaults.fusionMethod;
  const alpha = params.alpha ?? defaults.alpha;
  const rerank = params.rerank ?? defaults.rerank;
  const multiQuery = params.multiQuery ?? defaults.multiQuery;
  const documentIds =
    params.documentIds && params.documentIds.length > 0
      ? params.documentIds
      : params.document_id
        ? [params.document_id]
        : null;

  const existingHistory = await ChatHistoryModel.findOne({ sessionId: params.session_id });
  const history = (existingHistory?.messages || []).slice(-6);

  const execInput = {
    question: params.question,
    history,
    mode,
    fusionMethod,
    alpha,
    topK,
    rerank,
    multiQuery,
    style: params.style,
    marks: params.marks,
    language: params.language,
    documentIds,
    pageMin: params.pageMin ?? null,
    pageMax: params.pageMax ?? null,
    fileTypes: params.fileTypes || null,
    runJudge: params.runJudge,
    useCache: params.useCache
  };

  if (params.stream) {
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders?.();

    const sendEvent = (event, data) => {
      res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
    };

    try {
      const result = await ragGraph.execute({
        ...execInput,
        onToken: token => sendEvent('token', { token })
      });

      const messageId = `msg_${crypto.randomUUID().slice(0, 10)}`;
      await ChatHistoryModel.findOneAndUpdate(
        { sessionId: params.session_id },
        {
          $push: {
            messages: [
              { messageId: `usr_${crypto.randomUUID().slice(0, 8)}`, role: 'user', content: params.question },
              {
                messageId,
                role: 'assistant',
                content: result.answer,
                sources: result.retrievedChunks,
                metrics: result.metrics,
                executionLog: result.executionLog
              }
            ]
          }
        }
      );

      sendEvent('done', {
        messageId,
        traceId: result.traceId,
        cached: result.cached,
        latencySavedMs: result.latencySavedMs,
        question: result.question,
        rewrittenQuery: result.rewrittenQuery,
        wasRewritten: result.wasRewritten,
        answer: result.answer,
        followUps: result.followUps,
        is_found: result.isFound,
        refused: result.refused,
        retrieved_chunks: result.retrievedChunks,
        execution_log: result.executionLog,
        metrics: result.metrics
      });
      res.end();
    } catch (streamErr) {
      sendEvent('error', { ok: false, error: { code: streamErr.code || 'STREAM_ERROR', message: streamErr.message } });
      res.end();
    }
    return;
  }

  const result = await ragGraph.execute(execInput);

  const messageId = `msg_${crypto.randomUUID().slice(0, 10)}`;
  await ChatHistoryModel.findOneAndUpdate(
    { sessionId: params.session_id },
    {
      $push: {
        messages: [
          { messageId: `usr_${crypto.randomUUID().slice(0, 8)}`, role: 'user', content: params.question },
          {
            messageId,
            role: 'assistant',
            content: result.answer,
            sources: result.retrievedChunks,
            metrics: result.metrics,
            executionLog: result.executionLog
          }
        ]
      }
    }
  );

  res.json({
    ok: true,
    data: {
      messageId,
      traceId: result.traceId,
      cached: result.cached,
      latencySavedMs: result.latencySavedMs,
      question: result.question,
      rewrittenQuery: result.rewrittenQuery,
      wasRewritten: result.wasRewritten,
      answer: result.answer,
      followUps: result.followUps,
      is_found: result.isFound,
      refused: result.refused,
      retrieved_chunks: result.retrievedChunks,
      execution_log: result.executionLog,
      metrics: result.metrics,
      latency_ms: result.latencyMs,
      model_used: result.modelUsed,
      embedding_model_used: result.embeddingModelUsed
    }
  });
}));

// Compare all 3 modes
router.post('/compare', asyncHandler(async (req, res) => {
  requireGeminiKey();
  const params = compareSchema.parse(req.body);
  const modes = ['semantic', 'keyword', 'hybrid'];

  const results = await Promise.all(
    modes.map(mode =>
      ragGraph.execute({
        question: params.question,
        mode,
        fusionMethod: params.fusionMethod,
        alpha: params.alpha,
        topK: params.topK,
        rerank: params.rerank,
        documentIds: params.documentIds || null,
        runJudge: false
      })
    )
  );

  res.json({
    ok: true,
    data: {
      question: params.question,
      comparisons: {
        semantic: results[0],
        keyword: results[1],
        hybrid: results[2]
      }
    }
  });
}));

// Summarize document
router.post('/summarize/:documentId', asyncHandler(async (req, res) => {
  requireGeminiKey();
  const { documentId } = req.params;
  const doc = await DocumentModel.findOne({ documentId });
  if (!doc) {
    throw new AppError('Document not found', 404, 'DOCUMENT_NOT_FOUND');
  }
  const fullText = (doc.chunks || []).map(c => c.content).join('\n\n');
  const summaryResult = await summarizer.summarize(fullText, doc.filename);
  res.json({
    ok: true,
    data: {
      document_id: documentId,
      filename: doc.filename,
      summary: summaryResult.summary,
      word_count: summaryResult.wordCount,
      chunk_count: doc.numChunks || 0,
      latency_ms: summaryResult.latencyMs
    }
  });
}));

// Documents list & delete
router.get('/documents', asyncHandler(async (_req, res) => {
  const docs = await DocumentModel.find({});
  res.json({
    ok: true,
    data: {
      documents: docs.map(d => ({
        document_id: d.documentId,
        filename: d.filename,
        document_type: d.documentType,
        num_pages: d.numPages || 1,
        chunk_count: d.numChunks,
        ingestion_metrics: d.ingestionMetrics || null,
        uploaded_at: d.createdAt ? new Date(d.createdAt).toISOString() : new Date().toISOString()
      })),
      total_count: docs.length
    }
  });
}));

router.delete('/documents/:documentId', asyncHandler(async (req, res) => {
  const { documentId } = req.params;
  const result = await DocumentModel.deleteOne({ documentId });
  if (result.deletedCount === 0) {
    throw new AppError(`Document ${documentId} not found`, 404, 'DOCUMENT_NOT_FOUND');
  }
  const removedIndexEntries = vectorStore.removeDocument(documentId);
  res.json({
    ok: true,
    data: {
      document_id: documentId,
      removed_index_entries: removedIndexEntries
    }
  });
}));

// Chat history & feedback
router.get('/chat-history/:sessionId?', asyncHandler(async (req, res) => {
  const sessionId = req.params.sessionId || 'default';
  const history = await ChatHistoryModel.findOne({ sessionId });
  res.json({ ok: true, data: history ? history.messages : [] });
}));

router.delete('/chat-history/:sessionId?', asyncHandler(async (req, res) => {
  const sessionId = req.params.sessionId || 'default';
  await ChatHistoryModel.clearSession(sessionId);
  res.json({ ok: true, data: { cleared: true, sessionId } });
}));

router.post('/feedback', asyncHandler(async (req, res) => {
  const parsed = feedbackSchema.parse(req.body);
  const saved = await FeedbackModel.create({
    feedbackId: `fb_${crypto.randomUUID().slice(0, 10)}`,
    ...parsed
  });
  res.status(201).json({ ok: true, data: { feedback: saved } });
}));

// Eval results
router.get('/eval/results', asyncHandler(async (_req, res) => {
  if (!fs.existsSync(EVAL_RESULTS_PATH)) {
    return res.json({ ok: true, data: { available: false, results: null } });
  }
  const raw = fs.readFileSync(EVAL_RESULTS_PATH, 'utf-8');
  res.json({ ok: true, data: { available: true, results: JSON.parse(raw) } });
}));

// Experiments / Ablation results & apply default config
router.get('/experiments/results', asyncHandler(async (_req, res) => {
  if (!fs.existsSync(EXP_RESULTS_PATH)) {
    return res.json({ ok: true, data: { available: false, results: null } });
  }
  const raw = fs.readFileSync(EXP_RESULTS_PATH, 'utf-8');
  res.json({ ok: true, data: { available: true, results: JSON.parse(raw) } });
}));

router.post('/experiments/apply-config', asyncHandler(async (req, res) => {
  const { config } = req.body || {};
  if (!config || typeof config !== 'object') {
    throw new AppError('Config object is required', 400, 'INVALID_CONFIG');
  }
  const updated = updateRuntimeSettings(config);
  res.json({ ok: true, data: { settings: updated } });
}));

router.get('/benchmarks/results', asyncHandler(async (_req, res) => {
  if (!fs.existsSync(BENCH_RESULTS_PATH)) {
    return res.json({ ok: true, data: { available: false, results: null } });
  }
  const raw = fs.readFileSync(BENCH_RESULTS_PATH, 'utf-8');
  res.json({ ok: true, data: { available: true, results: JSON.parse(raw) } });
}));

router.get('/config/settings', (_req, res) => {
  res.json({ ok: true, data: { settings: getRuntimeSettings() } });
});

// Observability: Request Traces (last 200)
router.get('/traces', (_req, res) => {
  res.json({ ok: true, data: { traces: listTraces(50) } });
});

router.get('/traces/:id', asyncHandler(async (req, res) => {
  const trace = getTraceById(req.params.id);
  if (!trace) {
    throw new AppError(`Trace ${req.params.id} not found`, 404, 'TRACE_NOT_FOUND');
  }
  res.json({ ok: true, data: { trace } });
}));

// API key config & live test
router.post('/config/key', asyncHandler(async (req, res) => {
  const { apiKey } = req.body || {};
  if (!apiKey || typeof apiKey !== 'string' || !apiKey.trim()) {
    throw new AppError('API key is required', 400, 'INVALID_KEY');
  }
  const cleanKey = apiKey.trim();
  process.env.GEMINI_API_KEY = cleanKey;
  embeddings.setApiKey(cleanKey);

  try {
    const envPath = path.resolve(__dirname, '../../.env');
    fs.writeFileSync(
      envPath,
      `GEMINI_API_KEY=${cleanKey}\nGEMINI_MODEL=${env.GEMINI_MODEL}\nPORT=${env.PORT}\n`
    );
  } catch {
    // Ignore read-only filesystem
  }

  res.json({
    ok: true,
    data: {
      configured: true,
      preview: `${cleanKey.slice(0, 6)}...${cleanKey.slice(-4)}`
    }
  });
}));

router.get('/config/key', (_req, res) => {
  const key = (process.env.GEMINI_API_KEY || '').trim();
  res.json({
    ok: true,
    data: {
      configured: Boolean(key),
      preview: key ? `${key.slice(0, 6)}...${key.slice(-4)}` : null
    }
  });
});

router.post('/config/test', asyncHandler(async (req, res) => {
  const key = (req.body?.apiKey || process.env.GEMINI_API_KEY || '').trim();
  if (!key) {
    throw new AppError('Add your Gemini API key', 401, 'MISSING_API_KEY');
  }
  const genAI = new GoogleGenerativeAI(key);
  const model = genAI.getGenerativeModel({ model: env.GEMINI_MODEL });
  const start = Date.now();
  await model.generateContent('Reply with OK');
  res.json({ ok: true, data: { valid: true, model: env.GEMINI_MODEL, latencyMs: Date.now() - start } });
}));

// Health
router.get('/health', asyncHandler(async (_req, res) => {
  const count = await DocumentModel.countDocuments();
  res.json({
    ok: true,
    data: {
      status: 'healthy',
      backend: 'Node.js + Express (MERN Stack RAG)',
      database: dbState.mode,
      indexedChunks: vectorStore.chunks.size,
      documentsCount: count,
      llm: env.GEMINI_MODEL,
      embeddingModel: env.GEMINI_EMBED_MODEL,
      maxFileSizeMb: env.MAX_FILE_SIZE_MB,
      maxFilesPerBatch: env.MAX_FILES_PER_BATCH,
      timestamp: new Date().toISOString()
    }
  });
}));

export default router;
