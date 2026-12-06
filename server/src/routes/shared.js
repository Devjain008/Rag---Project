import multer from 'multer';
import rateLimit from 'express-rate-limit';
import crypto from 'crypto';
import path from 'path';
import { GeminiEmbeddings } from '../embeddings/index.js';
import { RAGStateGraph, DocumentSummarizer } from '../rag/index.js';
import { DocumentModel } from '../models/Document.js';
import { AppError } from '../middleware/errorHandler.js';
import { env } from '../config/env.js';

const ALLOWED_MIME_BY_EXT = {
  '.pdf': ['application/pdf'],
  '.txt': ['text/plain'],
  '.md': ['text/markdown', 'text/x-markdown', 'text/plain', 'application/octet-stream']
};

export const upload = multer({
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

export const queryLimiter = rateLimit({
  windowMs: env.RATE_LIMIT_WINDOW_MS,
  max: env.QUERY_RATE_LIMIT_MAX,
  standardHeaders: true,
  legacyHeaders: false,
  message: { ok: false, error: { code: 'RATE_LIMITED', message: 'Query rate limit exceeded. Try again shortly.' } }
});

export const ingestLimiter = rateLimit({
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

export function ownerIdMiddleware(req, _res, next) {
  const headerOwner = typeof req.headers['x-owner-id'] === 'string' ? req.headers['x-owner-id'].trim() : '';
  const cookies = parseCookies(req.headers.cookie || '');
  const cookieOwner = cookies.docask_owner || '';
  req.ownerId = headerOwner || cookieOwner || 'default';
  next();
}

export function requireAdminToken(req, _res, next) {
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

export const embeddings = new GeminiEmbeddings({ batchSize: env.EMBED_BATCH_SIZE });
export const ragGraph = new RAGStateGraph();
export const summarizer = new DocumentSummarizer();

export function sha256(input) {
  return crypto.createHash('sha256').update(input).digest('hex');
}

export function getRequestGeminiKey(req) {
  const headerKey = typeof req.headers['x-gemini-key'] === 'string' ? req.headers['x-gemini-key'].trim() : '';
  const envKey = process.env.GEMINI_API_KEY !== undefined ? process.env.GEMINI_API_KEY : (env.GEMINI_API_KEY || '');
  return headerKey || String(envKey).trim();
}

export function requireGeminiKey(req) {
  const key = getRequestGeminiKey(req);
  if (!key) {
    throw new AppError('Add your Gemini API key', 401, 'MISSING_API_KEY');
  }
  return key;
}

export async function assertEmbeddingCompatibility(ownerId, documentIds = null) {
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

/**
 * Extract up to 3 study questions from the document's first headings or key sentences.
 */
export function buildDocumentSuggestions(chunks = [], filename = 'this document') {
  const candidates = [];
  const seen = new Set();

  for (const chunk of chunks.slice(0, 12)) {
    const lines = String(chunk.content || '')
      .split(/\n+/)
      .map(l => l.trim())
      .filter(l => l.length >= 12 && l.length <= 120);

    for (const line of lines) {
      const cleaned = line
        .replace(/^#+\s*/, '')
        .replace(/^\d+[\.\)]\s*/, '')
        .replace(/[:\-–]+$/, '')
        .trim();
      if (cleaned.length < 8 || cleaned.length > 85) continue;
      if (/^(page \d+|chapter \d+|table of contents|references?)$/i.test(cleaned)) continue;

      const key = cleaned.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);

      const isHeading = line.startsWith('#') || /^\d+[\.\)]\s/.test(line) || (cleaned.split(/\s+/).length <= 8 && !cleaned.endsWith('.'));
      if (isHeading) {
        candidates.push(`What does ${filename} explain about ${cleaned}?`);
      } else {
        const snippet = cleaned.replace(/\.$/, '');
        candidates.push(`Summarize the key point: "${snippet.slice(0, 60)}${snippet.length > 60 ? '...' : ''}"`);
      }
      if (candidates.length >= 3) return candidates;
    }
  }

  return candidates.length > 0
    ? candidates
    : [`What are the main topics covered in ${filename}?`];
}
