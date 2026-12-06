import express from 'express';
import crypto from 'crypto';
import { PDFLoader, WebLoader, TextLoader } from '../loaders/index.js';
import { RecursiveCharacterTextSplitter } from '../splitters/index.js';
import { vectorStore } from '../vectorstore/index.js';
import { DocumentModel } from '../models/Document.js';
import { ChunkModel } from '../models/Chunk.js';
import { AppError, asyncHandler } from '../middleware/errorHandler.js';
import { env } from '../config/env.js';
import { RAG_CONFIG } from '../config/ragConfig.js';
import { ingestUrlSchema } from '../validation/schemas.js';
import {
  upload,
  ingestLimiter,
  embeddings,
  sha256,
  requireGeminiKey,
  buildDocumentSuggestions
} from './shared.js';

const router = express.Router();

function validateFileMagicBytes(file, isPdf) {
  const filename = file.originalname;
  if (isPdf) {
    const header = file.buffer.subarray(0, 16).toString('latin1');
    if (!header.includes('%PDF-')) {
      throw new AppError(`Invalid PDF file signature for "${filename}"`, 415, 'UNSUPPORTED_MEDIA_TYPE');
    }
    return;
  }
  const sample = file.buffer.subarray(0, 1024);
  const hasNullByte = sample.includes(0);
  const headStr = sample.subarray(0, 8).toString('latin1');
  const isBinaryMagic =
    headStr.startsWith('%PDF-') ||
    headStr.startsWith('\x89PNG') ||
    headStr.startsWith('PK\x03\x04') ||
    headStr.startsWith('\x7fELF') ||
    headStr.startsWith('MZ');
  if (hasNullByte || isBinaryMagic) {
    throw new AppError(`Binary content rejected for text/markdown file "${filename}"`, 415, 'UNSUPPORTED_MEDIA_TYPE');
  }
}

async function processSingleUploadedFile(file, { chunkSize, overlap, ownerId, apiKey }) {
  const started = Date.now();
  if (!file || !file.buffer || file.buffer.length === 0) {
    throw new AppError('Uploaded file is empty', 400, 'EMPTY_FILE');
  }

  const filename = file.originalname;
  const isPdf = filename.toLowerCase().endsWith('.pdf');
  validateFileMagicBytes(file, isPdf);

  const contentHash = sha256(file.buffer);
  const existing = await DocumentModel.findOne({ contentHash, ownerId }).lean();
  if (existing) {
    return { status: 'duplicate', document: existing, ms: Date.now() - started };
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

  const suggestions = buildDocumentSuggestions(rawChunks, filename);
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
      fileSizeBytes: file.buffer.length,
      numChunks: chunkRows.length,
      suggestions,
      embeddingModel: embeddings.modelName,
      embeddingDim: env.GEMINI_EMBED_DIM,
      ingestionMetrics: metrics
    })
  ).toObject();

  await ChunkModel.insertMany(chunkRows);
  vectorStore.indexDocument({ ...docRecord, chunks: chunkRows });

  return { status: 'indexed', document: docRecord, chunks: chunkRows, metrics, ms: totalIngestTimeMs };
}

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
      if (outcome.status === 'duplicate') duplicate++;
      else indexed++;
      results.push({
        fileName: file.originalname,
        status: outcome.status,
        documentId: outcome.document.documentId,
        pages: outcome.document.numPages,
        chunks: outcome.document.numChunks,
        ms: outcome.ms
      });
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
      summary: { total: files.length, indexed, duplicate, failed }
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

  const suggestions = buildDocumentSuggestions(rawChunks, filename);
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
      fileSizeBytes: Buffer.byteLength(text, 'utf8'),
      numChunks: chunkRows.length,
      suggestions,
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
      chunks_created: chunkRows.length,
      metrics
    }
  });
}));

export default router;
