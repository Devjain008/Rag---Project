import express from 'express';
import crypto from 'crypto';
import { ChatHistoryModel } from '../models/ChatHistory.js';
import { FeedbackModel } from '../models/Feedback.js';
import { asyncHandler } from '../middleware/errorHandler.js';
import { RAG_CONFIG } from '../config/ragConfig.js';
import { querySchema, compareSchema, feedbackSchema } from '../validation/schemas.js';
import {
  queryLimiter,
  ragGraph,
  requireGeminiKey,
  assertEmbeddingCompatibility
} from './shared.js';

const router = express.Router();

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

export default router;
