import express from 'express';
import { GoogleGenerativeAI } from '@google/generative-ai';
import { DocumentModel } from '../models/Document.js';
import { vectorStore } from '../vectorstore/index.js';
import { AppError, asyncHandler } from '../middleware/errorHandler.js';
import { env } from '../config/env.js';
import { dbState } from '../db/connection.js';
import { getRequestGeminiKey } from './shared.js';

const router = express.Router();

router.get('/config/key', (req, res) => {
  const key = getRequestGeminiKey(req);
  res.json({
    ok: true,
    data: {
      configured: Boolean(key),
      preview: key ? `${key.slice(0, 6)}...${key.slice(-4)}` : null,
      adminRequired: Boolean((env.ADMIN_TOKEN || '').trim())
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

router.get('/health', asyncHandler(async (req, res) => {
  const count = await DocumentModel.countDocuments({ ownerId: req.ownerId });
  const keyConfigured = Boolean(getRequestGeminiKey(req));
  res.json({
    ok: true,
    data: {
      status: 'healthy',
      version: '1.0.0',
      db: dbState.mode,
      database: dbState.mode,
      dbConnected: dbState.connected,
      keyConfigured,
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
