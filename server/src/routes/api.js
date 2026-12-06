import express from 'express';
import multer from 'multer';
import rateLimit from 'express-rate-limit';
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
import { ChunkModel } from '../models/Chunk.js';
import { ChatHistoryModel } from '../models/ChatHistory.js';
import { FeedbackModel } from '../models/Feedback.js';
import { AppError, asyncHandler } from '../middleware/errorHandler.js';
import { env } from '../config/env.js';
import { RAG_CONFIG } from '../config/ragConfig.js';
import { dbState } from '../db/connection.js';
import { getTraceById, listTraces, getTraceTimingStats } from '../observability/traceStore.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const EVAL_RESULTS_PATH = path.resolve(__dirname, '../../eval/results.json');
const EXP_RESULTS_PATH = path.resolve(__dirname, '../../experiments/results.json');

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

const queryLimiter = rateLimit({
  windowMs: env.RATE_LIMIT_WINDOW_MS,
  max: env.QUERY_RATE_LIMIT_MAX,
  standardHeaders: true,
  legacyHeaders: false,
  message: { ok: false, error: { code: 'RATE_LIMITED', message: 'Query rate limit exceeded. Try again shortly.' } }
});

const ingestLimiter = rateLimit({
  windowMs: env.RATE_LIMIT_WINDOW_MS,
  max: env.INGEST_RATE_LIMIT_MAX,
  standardHeaders: true,
  legacyHeaders: false,
  message: { ok: false, error: { code: 'RATE_LIMITED', message: 'Ingest rate limit exceeded. Try again shortly.' } }
});

function parseCookies(header = '') {
  const out = {};
  for (const part of String(header).split(';')) {
    const idx = part.indexOf('=');
    if (idx > 0) {
      out[part.slice(0, idx).trim()] = decodeURIComponent(part.slice(idx + 1).trim());
    }
  }
  return out;
}

function ownerIdMiddleware(req, _res, next) {
  const headerOwner = typeof req.headers['x-owner-id'] === 'string' ? req.headers['x-owner-id'].trim() : '';
  const cookies = parseCookies(req.headers.cookie || '');
  const cookieOwner = cookies.docask_owner || '';
  req.ownerId = headerOwner || cookieOwner || 'default';
  next();
}

function requireAdminToken(req, _res, next) {
  const configured = (env.ADMIN_TOKEN || '').trim();
  const headerToken = typeof req.headers['x-admin-token'] === 'string' ? req.headers['x-admin-token'].trim() : '';
  const authHeader = typeof req.headers.authorization === 'string' ? req.headers.authorization.trim() : '';
  const bearerToken = authHeader.toLowerCase().startsWith('bearer ') ? authHeader.slice(7).trim() : '';
  const provided = headerToken || bearerToken;

  if (!configured || !provided || provided !== configured) {
    return next(new AppError('Admin token required', 401, 'UNAUTHORIZED'));
  }
  return next();
}

router.use(ownerIdMiddleware);

export const embeddings = new GeminiEmbeddings({ batchSize: env.EMBED_BATCH_SIZE });
export const ragGraph = new RAGStateGraph();
export const summarizer = new DocumentSummarizer();

const ingestUrlSchema = z.object({
  content: z.string().min(1, 'Content or URL is required').max(500000),
  source_type: z.enum(['url', 'text']).optional(),
  title: z.string().max(200).optional(),
  chunkSize: z.coerce.number().int().min(100).max(4000).default(RAG_CONFIG.chunkSize),
  overlap: z.coerce.number().int().min(0).max(1000).default(RAG_CONFIG.overlap)
});

const querySchema = z.object({
  question: z.string().trim().min(1, 'Question is required').max(2000),
  mode: z.enum(['semantic', 'keyword', 'hybrid']).optional(),
  fusionMethod: z.enum(['rrf', 'weighted']).optional(),
  alpha: z.coerce.number().min(0).max(1).optional(),
  topK: z.coerce.number().int().min(1).max(20).optional(),
  rerank: z.boolean().optional(),
  style: z.enum(['simple', 'detailed', 'step-by-step', 'exam']).default('simple'),
  marks: z.coerce.number().int().min(2).max(10).default(5),
  language: z.enum(['english', 'hindi', 'hinglish']).default('english'),
  documentIds: z.array(z.string()).optional(),
  pageMin: z.coerce.number().int().min(1).nullable().optional(),
  pageMax: z.coerce.number().int().min(1).nullable().optional(),
  fileTypes: z.array(z.string()).optional(),
  session_id: z.string().default('default'),
  stream: z.boolean().default(false),
  verify: z.boolean().default(false)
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

function getRequestGeminiKey(req) {
  const headerKey = typeof req.headers['x-gemini-key'] === 'string' ? req.headers['x-gemini-key'].trim() : '';
  const envKey = process.env.GEMINI_API_KEY !== undefined ? process.env.GEMINI_API_KEY : (env.GEMINI_API_KEY || '');
  return headerKey || String(envKey).trim();
}

function requireGeminiKey(req) {
  const key = getRequestGeminiKey(req);
  if (!key) {
    throw new AppError('Add your Gemini API key', 401, 'MISSING_API_KEY');
  }
  return key;
}

async function assertEmbeddingCompatibility(ownerId, documentIds = null) {
  const docs = await DocumentModel.find({ ownerId }).lean();
  const scoped = Array.isArray(documentIds) && documentIds.length > 0
    ? docs.filter(d => documentIds.includes(d.documentId))
    : docs;

  for (const doc of scoped) {
    if (
      (doc.embeddingModel && doc.embeddingModel !== embeddings.modelName) ||
      (doc.embeddingDim && doc.embeddingDim !== env.GEMINI_EMBED_DIM)
    ) {
      throw new AppError(
        `Document "${doc.filename}" was indexed with ${doc.embeddingModel || 'unknown'}/${doc.embeddingDim || 'unknown'}D, current is ${embeddings.modelName}/${env.GEMINI_EMBED_DIM}D: re-index required`,
        409,
        'REINDEX_REQUIRED'
      );
    }
  }
}

async function processSingleUploadedFile(file, { chunkSize = RAG_CONFIG.chunkSize, overlap = RAG_CONFIG.overlap, ownerId = 'default', apiKey = '' } = {}) {
  const started = Date.now();
  if (!file || !file.buffer || file.buffer.length === 0) {
    throw new AppError('Uploaded file is empty', 400, 'EMPTY_FILE');
  }

  const filename = file.originalname;
  const isPdf = filename.toLowerCase().endsWith('.pdf');
  const contentHash = sha256(file.buffer);

  const existing = await DocumentModel.findOne({ contentHash, ownerId }).lean();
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
      'No readable text found in file (scanned or image-only PDFs are not supported; run OCR before upload)',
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
  const chunkVectors = await embeddings.embedDocuments(rawChunks.map(c => c.content), { apiKeyOverride: apiKey });
  const embeddingTimeMs = Date.now() - embedStart;

  const chunkRows = rawChunks.map((c, i) => ({
    chunkId: c.chunkId,
    documentId,
    ownerId,
    chunkIndex: c.chunkIndex,
    page: c.page,
    section: c.metadata?.section || 'general',
    type: c.metadata?.type || (isPdf ? 'pdf' : 'text'),
    content: c.content,
    charCount: c.charCount,
    embedding: chunkVectors[i],
    embeddingModel: embeddings.modelName,
    embeddingDim: env.GEMINI_EMBED_DIM,
    metadata: c.metadata
  }));

  const totalIngestTimeMs = Date.now() - started;
  const metrics = {
    pages: numPages,
    chunksCreated: chunkRows.length,
    embeddingTimeMs,
    totalIngestTimeMs
  };

  const docRecord = (
    await DocumentModel.create({
      documentId,
      ownerId,
      filename,
      documentType: isPdf ? 'pdf' : 'text',
      contentHash,
      numPages,
      charCount: text.length,
      numChunks: chunkRows.length,
      embeddingModel: embeddings.modelName,
      embeddingDim: env.GEMINI_EMBED_DIM,
      ingestionMetrics: metrics
    })
  ).toObject();

  await ChunkModel.insertMany(chunkRows);
  vectorStore.indexDocument({ ...docRecord, chunks: chunkRows });

  return {
    status: 'indexed',
    document: docRecord,
    chunks: chunkRows,
    metrics,
    ms: totalIngestTimeMs
  };
}

// Single route per ingestion action: POST /ingest/files and POST /ingest/url
router.post('/ingest/files', ingestLimiter, upload.array('files', env.MAX_FILES_PER_BATCH), asyncHandler(async (req, res) => {
  const apiKey = requireGeminiKey(req);
  const files = req.files;
  if (!Array.isArray(files) || files.length === 0) {
    throw new AppError('No files uploaded (field name must be "files")', 400, 'NO_FILES');
  }

  const chunkSize = Number(req.body?.chunkSize || RAG_CONFIG.chunkSize);
  const overlap = Number(req.body?.overlap || RAG_CONFIG.overlap);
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
      const outcome = await processSingleUploadedFile(file, {
        chunkSize,
        overlap,
        ownerId: req.ownerId,
        apiKey
      });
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
}));

router.post('/ingest/url', ingestLimiter, asyncHandler(async (req, res) => {
  const apiKey = requireGeminiKey(req);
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
  const existing = await DocumentModel.findOne({ contentHash, ownerId: req.ownerId }).lean();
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
  const chunkVectors = await embeddings.embedDocuments(rawChunks.map(c => c.content), { apiKeyOverride: apiKey });
  const embeddingTimeMs = Date.now() - embedStart;

  const chunkRows = rawChunks.map((c, i) => ({
    chunkId: c.chunkId,
    documentId,
    ownerId: req.ownerId,
    chunkIndex: c.chunkIndex,
    page: c.page,
    section: c.metadata?.section || 'general',
    type: c.metadata?.type || docType,
    content: c.content,
    charCount: c.charCount,
    embedding: chunkVectors[i],
    embeddingModel: embeddings.modelName,
    embeddingDim: env.GEMINI_EMBED_DIM,
    metadata: c.metadata
  }));

  const totalIngestTimeMs = Date.now() - ingestStart;
  const metrics = {
    pages: 1,
    chunksCreated: chunkRows.length,
    embeddingTimeMs,
    totalIngestTimeMs
  };

  const docRecord = (
    await DocumentModel.create({
      documentId,
      ownerId: req.ownerId,
      filename,
      documentType: docType,
      sourceUrl: url,
      contentHash,
      numPages: 1,
      charCount: text.length,
      numChunks: chunkRows.length,
      embeddingModel: embeddings.modelName,
      embeddingDim: env.GEMINI_EMBED_DIM,
      ingestionMetrics: metrics
    })
  ).toObject();

  await ChunkModel.insertMany(chunkRows);
  vectorStore.indexDocument({ ...docRecord, chunks: chunkRows });

  res.status(201).json({
    ok: true,
    data: {
      document_id: documentId,
      filename,
      document_type: docType,
      num_pages: 1,
      num_chunks: chunkRows.length,
      chunks: chunkRows.length,
      embedding_model: docRecord.embeddingModel,
      embedding_dim: docRecord.embeddingDim,
      metrics
    }
  });
}));

// Query endpoint (JSON or SSE stream)
router.post('/query', queryLimiter, asyncHandler(async (req, res) => {
  const apiKey = requireGeminiKey(req);
  const params = querySchema.parse(req.body);
  const topK = params.topK ?? RAG_CONFIG.topK;
  const mode = params.mode ?? RAG_CONFIG.mode;
  const fusionMethod = params.fusionMethod ?? RAG_CONFIG.fusionMethod;
  const alpha = params.alpha ?? RAG_CONFIG.alpha;
  const rerank = params.rerank ?? RAG_CONFIG.rerank;
  const documentIds = params.documentIds && params.documentIds.length > 0 ? params.documentIds : null;

  await assertEmbeddingCompatibility(req.ownerId, documentIds);

  const existingHistory = await ChatHistoryModel.findOne({ sessionId: params.session_id, ownerId: req.ownerId });
  const history = (existingHistory?.messages || []).slice(-12);

  const execInput = {
    question: params.question,
    history,
    ownerId: req.ownerId,
    apiKey,
    mode,
    fusionMethod,
    alpha,
    topK,
    rerank,
    style: params.style,
    marks: params.marks,
    language: params.language,
    documentIds,
    pageMin: params.pageMin ?? null,
    pageMax: params.pageMax ?? null,
    fileTypes: params.fileTypes || null,
    verify: params.verify
  };

  if (params.stream) {
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders?.();

    const abortController = new AbortController();
    req.on('close', () => abortController.abort());

    const sendEvent = (event, data) => {
      if (!abortController.signal.aborted) {
        res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
      }
    };

    try {
      const result = await ragGraph.execute({
        ...execInput,
        abortSignal: abortController.signal,
        onToken: token => sendEvent('token', { token }),
        onReplace: newAnswer => sendEvent('replace', { answer: newAnswer, reason: 'revised after verification' })
      });

      const messageId = `msg_${crypto.randomUUID().slice(0, 10)}`;
      const sourceRefs = (result.retrievedChunks || []).map(c => ({
        chunkId: c.chunkId,
        file: c.file,
        page: c.page
      }));

      await ChatHistoryModel.appendMessages(params.session_id, req.ownerId, [
        { messageId: `usr_${crypto.randomUUID().slice(0, 8)}`, role: 'user', content: params.question },
        { messageId, role: 'assistant', content: result.answer, sourceRefs }
      ]);

      // Follow-up suggestions run async after answer is generated when verify=true
      let followUps = [];
      if (params.verify && !result.refused && !abortController.signal.aborted) {
        followUps = await ragGraph.generateFollowUps({
          question: result.question,
          answer: result.answer,
          chunks: result.gradedChunks,
          apiKey
        });
      }

      sendEvent('done', {
        messageId,
        traceId: result.traceId,
        degraded: result.degraded,
        degradedReasons: result.degradedReasons,
        replacedAfterStream: result.replacedAfterStream,
        citations: result.citations,
        question: result.question,
        rewrittenQuery: result.rewrittenQuery,
        wasRewritten: result.wasRewritten,
        answer: result.answer,
        followUps,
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
  const sourceRefs = (result.retrievedChunks || []).map(c => ({
    chunkId: c.chunkId,
    file: c.file,
    page: c.page
  }));

  await ChatHistoryModel.appendMessages(params.session_id, req.ownerId, [
    { messageId: `usr_${crypto.randomUUID().slice(0, 8)}`, role: 'user', content: params.question },
    { messageId, role: 'assistant', content: result.answer, sourceRefs }
  ]);

  let followUps = [];
  if (params.verify && !result.refused) {
    followUps = await ragGraph.generateFollowUps({
      question: result.question,
      answer: result.answer,
      chunks: result.gradedChunks,
      apiKey
    });
  }

  res.json({
    ok: true,
    data: {
      messageId,
      traceId: result.traceId,
      degraded: result.degraded,
      degradedReasons: result.degradedReasons,
      citations: result.citations,
      question: result.question,
      rewrittenQuery: result.rewrittenQuery,
      wasRewritten: result.wasRewritten,
      answer: result.answer,
      followUps,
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
router.post('/compare', queryLimiter, asyncHandler(async (req, res) => {
  const apiKey = requireGeminiKey(req);
  const params = compareSchema.parse(req.body);
  await assertEmbeddingCompatibility(req.ownerId, params.documentIds || null);
  const modes = ['semantic', 'keyword', 'hybrid'];

  const results = await Promise.all(
    modes.map(mode =>
      ragGraph.execute({
        question: params.question,
        ownerId: req.ownerId,
        apiKey,
        mode,
        fusionMethod: params.fusionMethod,
        alpha: params.alpha,
        topK: params.topK,
        rerank: params.rerank,
        documentIds: params.documentIds || null,
        verify: false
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

// Summarize document (map-reduce over all chunks)
router.post('/summarize/:documentId', queryLimiter, asyncHandler(async (req, res) => {
  const apiKey = requireGeminiKey(req);
  const { documentId } = req.params;
  const doc = await DocumentModel.findOne({ documentId, ownerId: req.ownerId }).lean();
  if (!doc) {
    throw new AppError('Document not found', 404, 'DOCUMENT_NOT_FOUND');
  }
  const chunks = await ChunkModel.findByQuery({ documentId, ownerId: req.ownerId });
  const summaryResult = await summarizer.summarize(chunks, doc.filename, { apiKey });
  res.json({
    ok: true,
    data: {
      document_id: documentId,
      filename: doc.filename,
      summary: summaryResult.summary,
      section_summaries: summaryResult.sectionSummaries,
      sections_processed: summaryResult.sectionsProcessed,
      word_count: summaryResult.wordCount,
      chunk_count: doc.numChunks || chunks.length,
      latency_ms: summaryResult.latencyMs
    }
  });
}));

// Documents list & delete
router.get('/documents', asyncHandler(async (req, res) => {
  const docs = await DocumentModel.find({ ownerId: req.ownerId }).sort({ createdAt: -1 }).lean();
  res.json({
    ok: true,
    data: {
      documents: docs.map(d => ({
        document_id: d.documentId,
        filename: d.filename,
        document_type: d.documentType,
        num_pages: d.numPages || 1,
        chunk_count: d.numChunks,
        embedding_model: d.embeddingModel || null,
        embedding_dim: d.embeddingDim || null,
        ingestion_metrics: d.ingestionMetrics || null,
        uploaded_at: d.createdAt ? new Date(d.createdAt).toISOString() : new Date().toISOString()
      })),
      total_count: docs.length
    }
  });
}));

router.delete('/documents/:documentId', asyncHandler(async (req, res) => {
  const { documentId } = req.params;
  const result = await DocumentModel.deleteOne({ documentId, ownerId: req.ownerId });
  if (result.deletedCount === 0) {
    throw new AppError(`Document ${documentId} not found`, 404, 'DOCUMENT_NOT_FOUND');
  }
  await ChunkModel.deleteByDocumentId(documentId, req.ownerId);
  const removedIndexEntries = vectorStore.removeDocument(documentId);
  res.json({
    ok: true,
    data: {
      document_id: documentId,
      removed_index_entries: removedIndexEntries
    }
  });
}));

// Chat history & feedback (scoped by ownerId)
router.get('/chat-history/:sessionId?', asyncHandler(async (req, res) => {
  const sessionId = req.params.sessionId || 'default';
  const history = await ChatHistoryModel.findOne({ sessionId, ownerId: req.ownerId });
  res.json({ ok: true, data: history ? history.messages : [] });
}));

router.delete('/chat-history/:sessionId?', asyncHandler(async (req, res) => {
  const sessionId = req.params.sessionId || 'default';
  await ChatHistoryModel.clearSession(sessionId, req.ownerId);
  res.json({ ok: true, data: { cleared: true, sessionId } });
}));

router.post('/feedback', asyncHandler(async (req, res) => {
  const parsed = feedbackSchema.parse(req.body);
  const saved = await FeedbackModel.create({
    feedbackId: `fb_${crypto.randomUUID().slice(0, 10)}`,
    ownerId: req.ownerId,
    ...parsed
  });
  res.status(201).json({ ok: true, data: { feedback: saved } });
}));

// Eval & Experiments results (shown in Evaluation tab)
router.get('/eval/results', asyncHandler(async (_req, res) => {
  if (!fs.existsSync(EVAL_RESULTS_PATH)) {
    return res.json({ ok: true, data: { available: false, results: null } });
  }
  const raw = fs.readFileSync(EVAL_RESULTS_PATH, 'utf-8');
  res.json({ ok: true, data: { available: true, results: JSON.parse(raw) } });
}));

router.get('/experiments/results', asyncHandler(async (_req, res) => {
  if (!fs.existsSync(EXP_RESULTS_PATH)) {
    return res.json({ ok: true, data: { available: false, results: null } });
  }
  const raw = fs.readFileSync(EXP_RESULTS_PATH, 'utf-8');
  res.json({ ok: true, data: { available: true, results: JSON.parse(raw) } });
}));

// Observability: Request Traces (protected by ADMIN_TOKEN & scoped by ownerId)
router.get('/traces', requireAdminToken, (req, res) => {
  res.json({
    ok: true,
    data: {
      traces: listTraces(50, req.ownerId),
      timingStats: getTraceTimingStats(req.ownerId)
    }
  });
});

router.get('/traces/:id', requireAdminToken, asyncHandler(async (req, res) => {
  const trace = getTraceById(req.params.id, req.ownerId);
  if (!trace) {
    throw new AppError(`Trace ${req.params.id} not found`, 404, 'TRACE_NOT_FOUND');
  }
  res.json({ ok: true, data: { trace } });
}));

// API key status & live test (per-request header x-gemini-key or server env; never mutates .env)
router.get('/config/key', (req, res) => {
  const key = getRequestGeminiKey(req);
  res.json({
    ok: true,
    data: {
      configured: Boolean(key),
      preview: key ? `${key.slice(0, 6)}...${key.slice(-4)}` : null
    }
  });
});

router.post('/config/test', asyncHandler(async (req, res) => {
  const key = (req.body?.apiKey || getRequestGeminiKey(req)).trim();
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
router.get('/health', asyncHandler(async (req, res) => {
  const count = await DocumentModel.countDocuments({ ownerId: req.ownerId });
  res.json({
    ok: true,
    data: {
      status: 'healthy',
      backend: 'Node.js + Express + LangGraph (MERN Stack RAG)',
      database: dbState.mode,
      indexedChunks: vectorStore.chunks.size,
      documentsCount: count,
      llm: env.GEMINI_MODEL,
      embeddingModel: env.GEMINI_EMBED_MODEL,
      embeddingDim: env.GEMINI_EMBED_DIM,
      maxFileSizeMb: env.MAX_FILE_SIZE_MB,
      maxFilesPerBatch: env.MAX_FILES_PER_BATCH,
      timestamp: new Date().toISOString()
    }
  });
}));

export default router;
