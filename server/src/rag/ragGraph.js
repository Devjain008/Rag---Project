import { GoogleGenerativeAI } from '@google/generative-ai';
import { StateGraph, Annotation, START, END } from '@langchain/langgraph';
import { GeminiEmbeddings } from '../embeddings/geminiEmbeddings.js';
import {
  GROUNDING_SYSTEM_PROMPT,
  buildFollowUpPrompt,
  formatContextExcerpts
} from './prompts.js';
import { calculateEstimatedCost } from './metrics.js';
import { embeddingCache, normalizeQueryText } from '../cache/queryCache.js';
import { createTraceId, saveTrace } from '../observability/traceStore.js';
import { RAG_CONFIG } from '../config/ragConfig.js';
import { env } from '../config/env.js';
import { logger } from '../utils/logger.js';
import { runRewriteNode } from './nodes/rewrite.js';
import { runRetrieveNode } from './nodes/retrieve.js';
import { runRerankNode } from './nodes/rerank.js';
import { runGradeNode } from './nodes/grade.js';
import { runGenerateNode, validateCitations } from './nodes/generate.js';
import { runGuardrailNode } from './nodes/guardrail.js';

const replaceReducer = (_prev, next) => next;

const RAGGraphAnnotation = Annotation.Root({
  traceId: Annotation({ reducer: replaceReducer }),
  ownerId: Annotation({ reducer: replaceReducer }),
  apiKey: Annotation({ reducer: replaceReducer }),
  question: Annotation({ reducer: replaceReducer }),
  rewrittenQuery: Annotation({ reducer: replaceReducer }),
  wasRewritten: Annotation({ reducer: replaceReducer }),
  history: Annotation({ reducer: replaceReducer }),
  mode: Annotation({ reducer: replaceReducer }),
  fusionMethod: Annotation({ reducer: replaceReducer }),
  alpha: Annotation({ reducer: replaceReducer }),
  topK: Annotation({ reducer: replaceReducer }),
  enableRerank: Annotation({ reducer: replaceReducer }),
  style: Annotation({ reducer: replaceReducer }),
  marks: Annotation({ reducer: replaceReducer }),
  language: Annotation({ reducer: replaceReducer }),
  documentIds: Annotation({ reducer: replaceReducer }),
  pageMin: Annotation({ reducer: replaceReducer }),
  pageMax: Annotation({ reducer: replaceReducer }),
  fileTypes: Annotation({ reducer: replaceReducer }),
  faithfulnessThreshold: Annotation({ reducer: replaceReducer }),
  verify: Annotation({ reducer: replaceReducer }),
  regeneratedOnce: Annotation({ reducer: replaceReducer }),
  queryEmbedding: Annotation({ reducer: replaceReducer }),
  retrievedDocuments: Annotation({ reducer: replaceReducer }),
  gradedDocuments: Annotation({ reducer: replaceReducer }),
  hasRelevantContext: Annotation({ reducer: replaceReducer }),
  promptSent: Annotation({ reducer: replaceReducer }),
  answer: Annotation({ reducer: replaceReducer }),
  structuredAnswerable: Annotation({ reducer: replaceReducer }),
  citations: Annotation({ reducer: replaceReducer }),
  isFound: Annotation({ reducer: replaceReducer }),
  refused: Annotation({ reducer: replaceReducer }),
  streamedToClient: Annotation({ reducer: replaceReducer }),
  replacedAfterStream: Annotation({ reducer: replaceReducer }),
  faithfulness: Annotation({ reducer: replaceReducer }),
  answerRelevancy: Annotation({ reducer: replaceReducer }),
  judgeReason: Annotation({ reducer: replaceReducer }),
  followUps: Annotation({ reducer: replaceReducer }),
  inputTokens: Annotation({ reducer: replaceReducer }),
  outputTokens: Annotation({ reducer: replaceReducer }),
  stageLatency: Annotation({ reducer: replaceReducer }),
  executionLog: Annotation({ reducer: replaceReducer }),
  degraded: Annotation({ reducer: replaceReducer }),
  degradedReasons: Annotation({ reducer: replaceReducer }),
  abortSignal: Annotation({ reducer: replaceReducer }),
  onToken: Annotation({ reducer: replaceReducer }),
  onReplace: Annotation({ reducer: replaceReducer })
});

export class RAGStateGraph {
  constructor({
    apiKey = env.GEMINI_API_KEY || '',
    modelName = env.GEMINI_MODEL || 'gemini-3.5-flash-lite'
  } = {}) {
    this.apiKey = apiKey;
    this.modelName = modelName;
    this.embeddings = new GeminiEmbeddings({ apiKey: this.apiKey });
    this.compiledGraph = this._buildLangGraph();
  }

  _buildLangGraph() {
    const graph = new StateGraph(RAGGraphAnnotation)
      .addNode('rewrite', state => this.rewriteNode(state))
      .addNode('retrieve', state => this.retrieveNode(state))
      .addNode('rerank', state => this.rerankNode(state))
      .addNode('grade', state => this.gradeDocumentsNode(state))
      .addNode('generate', state => this.generateAnswerNode(state))
      .addNode('guardrail', state => this.guardrailCheckNode(state))
      .addEdge(START, 'rewrite')
      .addEdge('rewrite', 'retrieve')
      .addEdge('retrieve', 'rerank')
      .addEdge('rerank', 'grade')
      .addEdge('grade', 'generate')
      .addEdge('generate', 'guardrail')
      .addEdge('guardrail', END);

    return graph.compile();
  }

  _resolveApiKey(override = '') {
    return (override || this.apiKey || process.env.GEMINI_API_KEY || '').trim();
  }

  getLLM(apiKeyOverride = '', { jsonOutput = false } = {}) {
    const key = this._resolveApiKey(apiKeyOverride);
    if (!key) {
      const err = new Error('Add your Gemini API key');
      err.statusCode = 401;
      err.code = 'MISSING_API_KEY';
      throw err;
    }
    const genAI = new GoogleGenerativeAI(key);
    const generationConfig = { temperature: 0.2, maxOutputTokens: 2048 };
    if (jsonOutput) {
      generationConfig.responseMimeType = 'application/json';
    }
    return genAI.getGenerativeModel({
      model: this.modelName,
      systemInstruction: GROUNDING_SYSTEM_PROMPT,
      generationConfig
    });
  }

  async _getQueryEmbedding(text, apiKeyOverride = '') {
    const key = this._resolveApiKey(apiKeyOverride);
    const normKey = `${this.embeddings.modelName}::${normalizeQueryText(text)}`;
    const hit = embeddingCache.get(normKey);
    if (hit) return { vector: hit, cacheHit: true };
    const vector = await this.embeddings.embedQuery(text, { apiKeyOverride: key });
    embeddingCache.set(normKey, vector);
    return { vector, cacheHit: false };
  }

  _validateCitations(rawCitations, gradedDocuments) {
    return validateCitations(rawCitations, gradedDocuments);
  }

  async rewriteNode(state) {
    return runRewriteNode(state, {
      apiKey: this._resolveApiKey(state.apiKey),
      modelName: this.modelName
    });
  }

  async retrieveNode(state) {
    return runRetrieveNode(state, {
      getQueryEmbedding: (text, keyOverride) => this._getQueryEmbedding(text, keyOverride)
    });
  }

  async rerankNode(state) {
    return runRerankNode(state, {
      apiKey: this._resolveApiKey(state.apiKey),
      modelName: this.modelName
    });
  }

  async gradeDocumentsNode(state) {
    return runGradeNode(state);
  }

  async generateAnswerNode(state, { strictRetry = false } = {}) {
    return runGenerateNode(state, {
      getLLM: (keyOverride, opts) => this.getLLM(keyOverride, opts),
      strictRetry
    });
  }

  async guardrailCheckNode(state, options = {}) {
    return runGuardrailNode(state, {
      apiKey: this._resolveApiKey(state.apiKey),
      modelName: this.modelName,
      verifyOverride: options.verify,
      generateStrictRetry: s => this.generateAnswerNode(s, { strictRetry: true })
    });
  }

  async generateFollowUps({ question, answer, chunks, apiKey = '' }) {
    const key = this._resolveApiKey(apiKey);
    if (!key || !chunks?.length) return [];
    try {
      const llm = this.getLLM(key);
      const ctx = formatContextExcerpts(chunks);
      const fuRes = await llm.generateContent(buildFollowUpPrompt(question, answer, ctx));
      const match = fuRes.response.text().match(/\{[\s\S]*\}/);
      if (match) {
        const parsed = JSON.parse(match[0]);
        if (Array.isArray(parsed.followUps)) {
          return parsed.followUps.slice(0, 3);
        }
      }
    } catch (err) {
      logger.warn({ err: err.message }, 'Async follow-up generation failed');
    }
    return [];
  }

  async execute(input) {
    const {
      question,
      history = [],
      ownerId = 'default',
      apiKey = '',
      mode = RAG_CONFIG.mode,
      fusionMethod = RAG_CONFIG.fusionMethod,
      alpha = RAG_CONFIG.alpha,
      topK = RAG_CONFIG.topK,
      rerank = RAG_CONFIG.rerank,
      style = 'simple',
      marks = 5,
      language = 'english',
      documentIds = null,
      pageMin = null,
      pageMax = null,
      fileTypes = null,
      onToken = null,
      onReplace = null,
      abortSignal = null,
      verify = false,
      runJudge = false,
      faithfulnessThreshold = RAG_CONFIG.faithfulnessThreshold
    } = input;

    const shouldVerify = Boolean(verify || runJudge);
    const totalStart = Date.now();
    const traceId = createTraceId();
    const scopedDocIds = Array.isArray(documentIds) && documentIds.length > 0 ? documentIds : null;

    const initialState = {
      traceId,
      ownerId,
      apiKey,
      question,
      rewrittenQuery: question,
      wasRewritten: false,
      history,
      mode,
      fusionMethod,
      alpha,
      topK,
      enableRerank: Boolean(rerank),
      style,
      marks,
      language,
      documentIds: scopedDocIds,
      pageMin,
      pageMax,
      fileTypes,
      faithfulnessThreshold,
      verify: shouldVerify,
      regeneratedOnce: false,
      queryEmbedding: null,
      retrievedDocuments: [],
      gradedDocuments: [],
      hasRelevantContext: false,
      promptSent: '',
      answer: '',
      structuredAnswerable: true,
      citations: [],
      isFound: false,
      refused: false,
      streamedToClient: false,
      replacedAfterStream: false,
      faithfulness: 0,
      answerRelevancy: 0,
      judgeReason: '',
      followUps: [],
      inputTokens: 0,
      outputTokens: 0,
      stageLatency: {
        rewrite: 0,
        embedQuery: 0,
        retrieve: 0,
        rerank: 0,
        grade: 0,
        generate: 0,
        guardrail: 0,
        timeToFirstToken: null
      },
      executionLog: [],
      degraded: false,
      degradedReasons: [],
      abortSignal,
      onToken,
      onReplace
    };

    const state = await this.compiledGraph.invoke(initialState);
    const totalLatency = Date.now() - totalStart;
    state.stageLatency.total = totalLatency;

    const allChunks = state.retrievedDocuments || [];
    const avgScore =
      allChunks.length > 0
        ? Number((allChunks.reduce((s, c) => s + (c.rerankScore ?? c.fusedScore), 0) / allChunks.length).toFixed(4))
        : 0;
    const topScore = allChunks.length > 0 ? (allChunks[0].rerankScore ?? allChunks[0].fusedScore) : 0;
    const confidence = state.refused
      ? Number((1 - topScore * 0.2).toFixed(3))
      : Number((0.6 * state.faithfulness + 0.4 * topScore).toFixed(3));

    const metrics = {
      latency: state.stageLatency,
      retrieval: {
        mode,
        fusionMethod,
        alpha,
        rerank: Boolean(rerank),
        topK,
        chunksRetrieved: allChunks.length,
        chunksPassedGrading: (state.gradedDocuments || []).length,
        avgScore,
        topScore
      },
      generation: {
        model: this.modelName,
        inputTokens: state.inputTokens,
        outputTokens: state.outputTokens,
        estimatedCost: calculateEstimatedCost(this.modelName, state.inputTokens, state.outputTokens)
      },
      quality: {
        groundedness: state.faithfulness,
        faithfulness: state.faithfulness,
        answerRelevancy: state.answerRelevancy,
        judged: shouldVerify,
        confidence,
        refused: state.refused,
        judgeReason: state.judgeReason
      }
    };

    saveTrace({
      traceId,
      ownerId,
      question: state.question,
      rewrittenQuery: state.rewrittenQuery,
      wasRewritten: state.wasRewritten,
      filters: { documentIds: scopedDocIds, pageMin, pageMax, fileTypes },
      mode,
      degraded: Boolean(state.degraded),
      degradedReasons: state.degradedReasons || [],
      retrievedChunks: allChunks,
      grading: {
        passed: (state.gradedDocuments || []).length,
        total: allChunks.length
      },
      promptTruncated: state.promptSent,
      modelOutput: state.answer,
      guardrail: {
        refused: state.refused,
        faithfulness: state.faithfulness,
        answerRelevancy: state.answerRelevancy,
        reason: state.judgeReason
      },
      timings: state.stageLatency,
      createdAt: new Date().toISOString()
    });

    logger.info(
      { traceId, mode, totalLatency, faithfulness: state.faithfulness, refused: state.refused, degraded: state.degraded },
      'RAG query executed'
    );

    return {
      traceId,
      degraded: Boolean(state.degraded),
      degradedReasons: state.degradedReasons || [],
      replacedAfterStream: Boolean(state.replacedAfterStream),
      citations: state.citations || [],
      question: state.question,
      rewrittenQuery: state.rewrittenQuery,
      wasRewritten: state.wasRewritten,
      answer: state.answer,
      followUps: [],
      isFound: state.isFound,
      refused: state.refused,
      retrievedChunks: allChunks,
      gradedChunks: state.gradedDocuments || [],
      executionLog: state.executionLog,
      metrics,
      latencyMs: totalLatency,
      modelUsed: this.modelName,
      embeddingModelUsed: this.embeddings.modelName
    };
  }
}
