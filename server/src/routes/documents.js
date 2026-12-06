import express from 'express';
import { vectorStore } from '../vectorstore/index.js';
import { DocumentModel } from '../models/Document.js';
import { ChunkModel } from '../models/Chunk.js';
import { AppError, asyncHandler } from '../middleware/errorHandler.js';
import {
  queryLimiter,
  summarizer,
  requireGeminiKey,
  buildDocumentSuggestions
} from './shared.js';

const router = express.Router();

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
        char_count: d.charCount || 0,
        file_size_bytes: d.fileSizeBytes || 0,
        suggestions: Array.isArray(d.suggestions) ? d.suggestions : [],
        embedding_model: d.embeddingModel || null,
        embedding_dim: d.embeddingDim || null,
        ingestion_metrics: d.ingestionMetrics || null,
        uploaded_at: d.createdAt ? new Date(d.createdAt).toISOString() : new Date().toISOString()
      })),
      total_count: docs.length
    }
  });
}));

router.get('/documents/:documentId/suggestions', asyncHandler(async (req, res) => {
  const { documentId } = req.params;
  const doc = await DocumentModel.findOne({ documentId, ownerId: req.ownerId }).lean();
  if (!doc) {
    throw new AppError(`Document ${documentId} not found`, 404, 'DOCUMENT_NOT_FOUND');
  }
  let suggestions = Array.isArray(doc.suggestions) && doc.suggestions.length > 0 ? doc.suggestions : null;
  if (!suggestions) {
    const chunks = await ChunkModel.findByQuery({ documentId, ownerId: req.ownerId });
    suggestions = buildDocumentSuggestions(chunks, doc.filename);
    await DocumentModel.updateOne({ documentId, ownerId: req.ownerId }, { $set: { suggestions } });
  }
  res.json({
    ok: true,
    data: {
      document_id: documentId,
      filename: doc.filename,
      suggestions
    }
  });
}));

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

export default router;
