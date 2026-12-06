import { GoogleGenerativeAI } from '@google/generative-ai';
import { StateGraph, Annotation, START, END } from '@langchain/langgraph';
import { GeminiEmbeddings } from '../embeddings/geminiEmbeddings.js';
import { vectorStore } from '../vectorstore/vectorStore.js';
import {
  REFUSAL_MESSAGE,
  GROUNDING_SYSTEM_PROMPT,
  buildRAGPrompt,
  buildFollowUpPrompt,
  formatContextExcerpts,
  parseStructuredGenerationJson
} from './prompts.js';
import { estimateTokens, calculateEstimatedCost } from './metrics.js';
import { rewriteFollowUpQuery, expandMultiQuery } from './queryRewriter.js';
import { rerankCandidates } from './reranker.js';
import {
  judgeFaithfulness,
  judgeAnswerRelevancy
} from '../eval/judges/ragasJudges.js';
import {
  embeddingCache,
  answerCache,
  normalizeQueryText,
  buildAnswerCacheKey
} from '../cache/queryCache.js';
import { createTraceId, saveTrace } from '../observability/traceStore.js';
import { getRuntimeSettings } from '../config/runtimeConfig.js';
import { env } from '../config/env.js';
import { logger } from '../utils/logger.js';

const replaceReducer = (_prev, next) => next;

const RAGGraphAnnotation = Annotation.Root({
  traceId: Annotation({ reducer: replaceReducer }),
  ownerId: Annotation({ reducer: replaceReducer }),
  apiKey: Annotation({ reducer: replaceReducer }),
  question: Annotation({ reducer: replaceReducer }),
  rewrittenQuery: Annotation({ reducer: replaceReducer }),
  wasRewritten: Annotation({ reducer: replaceReducer }),
  searchQueries: Annotation({ reducer: replaceReducer }),
  history: Annotation({ reducer: replaceReducer }),
  mode: Annotation({ reducer: replaceReducer }),
  fusionMethod: Annotation({ reducer: replaceReducer }),
  alpha: Annotation({ reducer: replaceReducer }),
  topK: Annotation({ reducer: replaceReducer }),
  enableRerank: Annotation({ reducer: replaceReducer }),
  multiQuery: Annotation({ reducer: replaceReducer }),
  style: Annotation({ reducer: replaceReducer }),
  marks: Annotation({ reducer: replaceReducer }),
  language: Annotation({ reducer: replaceReducer }),
  documentIds: Annotation({ reducer: replaceReducer }),
  pageMin: Annotation({ reducer: replaceReducer }),
  pageMax: Annotation({ reducer: replaceReducer }),
  fileTypes: Annotation({ reducer: replaceReducer }),
  faithfulnessThreshold: Annotation({ reducer: replaceReducer }),
  runJudge: Annotation({ reducer: replaceReducer }),
  includeFollowUps: Annotation({ reducer: replaceReducer }),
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

  _resolveApiKey(overrideKey) {
    return overrideKey || this.apiKey || env.GEMINI_API_KEY || '';
  }

  getLLM(apiKeyOverride = '', { jsonOutput = false } = {}) {
    const key = this._resolveApiKey(apiKeyOverride);
    if (!key) {
      throw new Error('Add your Gemini API key');
    }
    const genAI = new GoogleGenerativeAI(key);
    const generationConfig = {
      temperature: 0.2,
      maxOutputTokens: 2048
    };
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

  async rewriteNode(state) {
    const start = Date.now();
    const key = this._resolveApiKey(state.apiKey);
    const nextDegradedReasons = [...(state.degradedReasons || [])];
    let degraded = Boolean(state.degraded);

    const rewriteRes = await rewriteFollowUpQuery(
      state.question,
      state.history,
      { apiKey: key, modelName: this.modelName }
    );
    if (rewriteRes.degraded) {
      degraded = true;
      nextDegradedReasons.push(rewriteRes.degradedReason || 'rewrite_fallback');
    }

    let searchQueries = [rewriteRes.rewrittenQuery];
    if (state.multiQuery) {
      const expanded = await expandMultiQuery(rewriteRes.rewrittenQuery, {
        apiKey: key,
        modelName: this.modelName
      });
      if (expanded.degraded) {
        degraded = true;
        nextDegradedReasons.push(expanded.degradedReason || 'multiquery_fallback');
      }
      searchQueries = expanded;
    }

    const duration = Date.now() - start;
    return {
      rewrittenQuery: rewriteRes.rewrittenQuery,
      wasRewritten: rewriteRes.wasRewritten,
      searchQueries,
      degraded,
      degradedReasons: nextDegradedReasons,
      stageLatency: { ...state.stageLatency, rewrite: duration },
      executionLog: [
        ...(state.executionLog || []),
        {
          node: 'REWRITE',
          description: rewriteRes.wasRewritten
            ? `Rewrote follow-up to "${rewriteRes.rewrittenQuery}"`
            : `Standalone query (${searchQueries.length} search query)`,
          durationMs: duration,
          timestamp: Date.now()
        }
      ]
    };
  }

  async retrieveNode(state) {
    const embedStart = Date.now();
    const key = this._resolveApiKey(state.apiKey);
    const queries = state.searchQueries || [state.rewrittenQuery || state.question];
    const queryEmbeddings = [];
    for (const q of queries) {
      if (state.mode === 'keyword') {
        queryEmbeddings.push(null);
      } else {
        const { vector } = await this._getQueryEmbedding(q, key);
        queryEmbeddings.push(vector);
      }
    }
    const embedQueryMs = Date.now() - embedStart;

    const retrieveStart = Date.now();
    const useRerank = state.enableRerank ?? state.rerank;
    const candidateLimit = useRerank ? Math.max(20, state.topK * 3) : state.topK;
    let retrievedDocuments = [];

    if (queries.length === 1) {
      retrievedDocuments = await vectorStore.search({
        queryEmbedding: queryEmbeddings[0],
        queryText: queries[0],
        mode: state.mode,
        fusionMethod: state.fusionMethod,
        alpha: state.alpha,
        topK: candidateLimit,
        rerank: false,
        ownerId: state.ownerId || 'default',
        documentIds: state.documentIds,
        pageMin: state.pageMin,
        pageMax: state.pageMax,
        fileTypes: state.fileTypes
      });
    } else {
      const perQueryLists = await Promise.all(
        queries.map((q, idx) =>
          vectorStore.search({
            queryEmbedding: queryEmbeddings[idx],
            queryText: q,
            mode: state.mode,
            fusionMethod: state.fusionMethod,
            alpha: state.alpha,
            topK: candidateLimit,
            rerank: false,
            ownerId: state.ownerId || 'default',
            documentIds: state.documentIds,
            pageMin: state.pageMin,
            pageMax: state.pageMax,
            fileTypes: state.fileTypes
          })
        )
      );

      const scoreMap = new Map();
      const itemMap = new Map();
      const kRrf = 60;
      for (const list of perQueryLists) {
        list.forEach((item, rankIdx) => {
          const prev = scoreMap.get(item.chunkId) || 0;
          scoreMap.set(item.chunkId, prev + 1 / (kRrf + rankIdx + 1));
          if (!itemMap.has(item.chunkId)) itemMap.set(item.chunkId, item);
        });
      }
      const maxTheoretical = perQueryLists.length / (kRrf + 1);
      retrievedDocuments = Array.from(itemMap.values())
        .map(item => {
          const fused = Number(Math.min(1, (scoreMap.get(item.chunkId) || 0) / maxTheoretical).toFixed(4));
          return { ...item, fusedScore: fused, similarity: fused };
        })
        .sort((a, b) => b.fusedScore - a.fusedScore)
        .slice(0, candidateLimit)
        .map((c, idx) => ({ ...c, rank: idx + 1 }));
    }

    const retrieveMs = Date.now() - retrieveStart;
    return {
      queryEmbedding: queryEmbeddings[0],
      retrievedDocuments,
      stageLatency: {
        ...state.stageLatency,
        embedQuery: embedQueryMs,
        retrieve: retrieveMs
      },
      executionLog: [
        ...(state.executionLog || []),
        {
          node: 'RETRIEVE',
          description: `Mode=${state.mode}: retrieved ${retrievedDocuments.length} candidate(s)`,
          durationMs: embedQueryMs + retrieveMs,
          timestamp: Date.now()
        }
      ]
    };
  }

  async rerankNode(state) {
    const start = Date.now();
    const useRerank = state.enableRerank ?? state.rerank;
    if (!useRerank || !state.retrievedDocuments || state.retrievedDocuments.length === 0) {
      return {
        stageLatency: { ...state.stageLatency, rerank: 0 }
      };
    }
    const key = this._resolveApiKey(state.apiKey);
    const reranked = await rerankCandidates({
      question: state.rewrittenQuery || state.question,
      candidates: state.retrievedDocuments,
      topK: state.topK,
      apiKey: key,
      modelName: this.modelName
    });
    const duration = Date.now() - start;
    const nextReasons = [...(state.degradedReasons || [])];
    let degraded = Boolean(state.degraded);
    if (reranked.degraded) {
      degraded = true;
      nextReasons.push(reranked.degradedReason || 'rerank_fallback');
    }

    return {
      retrievedDocuments: reranked,
      degraded,
      degradedReasons: nextReasons,
      stageLatency: { ...state.stageLatency, rerank: duration },
      executionLog: [
        ...(state.executionLog || []),
        {
          node: 'RERANK',
          description: `Reranked top candidates down to ${reranked.length}`,
          durationMs: duration,
          timestamp: Date.now()
        }
      ]
    };
  }

  async gradeDocumentsNode(state) {
    const start = Date.now();
    const cfg = getRuntimeSettings();
    const semThresh = cfg.semanticThreshold ?? 0.35;
    const bm25Thresh = cfg.keywordBm25Threshold ?? 0.1;
    const hybSemThresh = cfg.hybridMinSemantic ?? 0.25;
    const hybBm25Thresh = cfg.hybridMinBm25 ?? 0.1;
    const hybFusedThresh = cfg.hybridMinFused ?? 0.008;

    const graded = (state.retrievedDocuments || []).map(doc => {
      let used = false;
      const sem = doc.semanticScore || 0;
      const bm25Norm = doc.bm25Score || 0;
      const rawBm25 = doc.rawBm25Score || 0;
      const hasKwMatch = (doc.matchedKeywords?.length || 0) >= 1;

      if (state.mode === 'keyword') {
        used = (bm25Norm >= bm25Thresh || rawBm25 >= 1.5) && hasKwMatch;
      } else if (state.mode === 'semantic') {
        used = sem >= semThresh;
      } else {
        const hasSemanticSignal = sem >= hybSemThresh;
        const hasKeywordSignal = (bm25Norm >= hybBm25Thresh || rawBm25 >= 1.8) && hasKwMatch;
        used = (hasSemanticSignal || hasKeywordSignal) && (doc.fusedScore || 0) >= hybFusedThresh;
      }
      return { ...doc, used };
    });

    const passed = graded.filter(d => d.used);
    const duration = Date.now() - start;

    return {
      retrievedDocuments: graded,
      gradedDocuments: passed,
      hasRelevantContext: passed.length > 0,
      stageLatency: { ...state.stageLatency, grade: duration },
      executionLog: [
        ...(state.executionLog || []),
        {
          node: 'GRADE_DOCUMENTS',
          description: `Graded ${passed.length}/${graded.length} chunk(s) passed threshold`,
          passedCount: passed.length,
          durationMs: duration,
          timestamp: Date.now()
        }
      ]
    };
  }

  _validateCitations(rawCitations, gradedDocuments) {
    if (!Array.isArray(rawCitations) || !gradedDocuments.length) return [];
    const validChunkIds = new Set(gradedDocuments.map(d => d.chunkId));
    return rawCitations
      .map(c => {
        if (!c || typeof c !== 'object') return null;
        if (c.chunkId && validChunkIds.has(c.chunkId)) {
          return { chunkId: c.chunkId, page: c.page ?? null };
        }
        if (typeof c.index === 'number' && gradedDocuments[c.index]) {
          return {
            chunkId: gradedDocuments[c.index].chunkId,
            page: gradedDocuments[c.index].page ?? null
          };
        }
        return null;
      })
      .filter(Boolean);
  }

  async generateAnswerNode(state, { strictRetry = false } = {}) {
    const start = Date.now();
    const onToken = !strictRetry ? state.onToken : null;

    if (!state.hasRelevantContext || !state.gradedDocuments || state.gradedDocuments.length === 0) {
      const duration = Date.now() - start;
      return {
        answer: REFUSAL_MESSAGE,
        structuredAnswerable: false,
        citations: [],
        isFound: false,
        stageLatency: { ...state.stageLatency, generate: duration },
        executionLog: [
          ...(state.executionLog || []),
          {
            node: 'GENERATE',
            description: 'No chunks passed grading. Returned grounded refusal.',
            durationMs: duration,
            timestamp: Date.now()
          }
        ]
      };
    }

    const useJsonOutput = typeof onToken !== 'function' || strictRetry;
    const formattedContext = formatContextExcerpts(state.gradedDocuments);
    const fullPrompt = buildRAGPrompt(state.rewrittenQuery || state.question, formattedContext, {
      style: state.style,
      marks: state.marks,
      language: state.language,
      strictRetry,
      jsonOutput: useJsonOutput
    });
    const promptSent = fullPrompt.slice(0, 2000);
    let inputTokens = (state.inputTokens || 0) + estimateTokens(fullPrompt);
    let outputTokens = state.outputTokens || 0;
    let timeToFirstToken = state.stageLatency?.timeToFirstToken ?? null;
    let answer = REFUSAL_MESSAGE;
    let structuredAnswerable = true;
    let citations = [];
    let streamedToClient = Boolean(state.streamedToClient);

    const llm = this.getLLM(state.apiKey, { jsonOutput: useJsonOutput });

    if (typeof onToken === 'function' && !strictRetry) {
      streamedToClient = true;
      const streamResult = await llm.generateContentStream(fullPrompt);
      let fullText = '';
      let firstTokenRecorded = false;
      for await (const chunk of streamResult.stream) {
        if (state.abortSignal?.aborted) {
          logger.info({ traceId: state.traceId }, 'Client disconnected; aborting SSE generation');
          break;
        }
        const piece = chunk.text();
        if (piece) {
          if (!firstTokenRecorded) {
            timeToFirstToken = Date.now() - start;
            firstTokenRecorded = true;
          }
          fullText += piece;
          onToken(piece);
        }
      }
      if (!state.abortSignal?.aborted) {
        const finalResp = await streamResult.response;
        const usage = finalResp?.usageMetadata;
        outputTokens += usage?.candidatesTokenCount || estimateTokens(fullText);
      } else {
        outputTokens += estimateTokens(fullText);
      }
      answer = fullText.trim() || REFUSAL_MESSAGE;
      structuredAnswerable = answer.trim() !== REFUSAL_MESSAGE;
    } else {
      const result = await llm.generateContent(fullPrompt);
      const response = await result.response;
      const rawText = response.text().trim();
      const usage = response.usageMetadata;
      outputTokens += usage?.candidatesTokenCount || estimateTokens(rawText);

      const parsed = parseStructuredGenerationJson(rawText);
      if (parsed) {
        structuredAnswerable = parsed.answerable;
        answer = parsed.answerable ? (parsed.answer || REFUSAL_MESSAGE) : REFUSAL_MESSAGE;
        citations = this._validateCitations(parsed.citations, state.gradedDocuments);
      } else {
        answer = rawText || REFUSAL_MESSAGE;
        structuredAnswerable = answer.trim() !== REFUSAL_MESSAGE;
      }
    }

    const duration = (state.stageLatency?.generate || 0) + (Date.now() - start);
    return {
      promptSent,
      answer,
      structuredAnswerable,
      citations,
      streamedToClient,
      inputTokens,
      outputTokens,
      stageLatency: {
        ...state.stageLatency,
        generate: duration,
        timeToFirstToken
      },
      executionLog: [
        ...(state.executionLog || []),
        {
          node: 'GENERATE',
          description: strictRetry
            ? 'Regenerated answer with stricter grounding constraints'
            : `Synthesized answer from ${state.gradedDocuments.length} chunk(s)`,
          durationMs: duration,
          timestamp: Date.now()
        }
      ]
    };
  }

  async guardrailCheckNode(state, options = {}) {
    const start = Date.now();
    const runJudge = options.runJudge ?? Boolean(state.runJudge);
    const key = this._resolveApiKey(state.apiKey);

    let answer = state.answer || REFUSAL_MESSAGE;
    let structuredAnswerable = state.structuredAnswerable;
    let citations = state.citations || [];
    let regeneratedOnce = Boolean(state.regeneratedOnce);
    let replacedAfterStream = Boolean(state.replacedAfterStream);
    let degraded = Boolean(state.degraded);
    const nextReasons = [...(state.degradedReasons || [])];

    const trimmedAnswer = answer.trim();
    const indicatesNotFound =
      structuredAnswerable === false ||
      trimmedAnswer === REFUSAL_MESSAGE ||
      trimmedAnswer.startsWith(REFUSAL_MESSAGE);

    let isFound = !indicatesNotFound && Boolean(state.hasRelevantContext);
    let refused = !isFound;
    let faithfulness = refused ? 1.0 : 1.0;
    let answerRelevancy = refused ? 1.0 : 1.0;
    let judgeReason = refused ? 'Grounded refusal' : 'Judge skipped (runJudge=false)';

    if (!refused && runJudge) {
      try {
        const faith = await judgeFaithfulness({
          question: state.question,
          answer,
          chunks: state.gradedDocuments,
          apiKey: key,
          modelName: this.modelName
        });
        faithfulness = faith.faithfulness;
        judgeReason = faith.reason;

        if (faithfulness < state.faithfulnessThreshold && !regeneratedOnce) {
          regeneratedOnce = true;
          const retryState = await this.generateAnswerNode(
            { ...state, answer, structuredAnswerable, citations, regeneratedOnce },
            { strictRetry: true }
          );
          answer = retryState.answer;
          structuredAnswerable = retryState.structuredAnswerable;
          citations = retryState.citations;

          const retryFaith = await judgeFaithfulness({
            question: state.question,
            answer,
            chunks: state.gradedDocuments,
            apiKey: key,
            modelName: this.modelName
          });
          faithfulness = retryFaith.faithfulness;
          judgeReason = retryFaith.reason;

          if (faithfulness < state.faithfulnessThreshold || structuredAnswerable === false) {
            answer = REFUSAL_MESSAGE;
            isFound = false;
            refused = true;
          }

          if (state.streamedToClient) {
            replacedAfterStream = true;
            state.onReplace?.(answer);
          }
        }

        const rel = await judgeAnswerRelevancy({
          question: state.question,
          answer,
          apiKey: key,
          modelName: this.modelName
        });
        answerRelevancy = rel.relevancy;
      } catch (err) {
        logger.warn({ err: err.message }, 'Guardrail judge failed; marking response degraded');
        degraded = true;
        nextReasons.push(`judge_failed: ${err.message}`);
      }
    }

    let followUps = state.followUps || [];
    if (!refused && state.includeFollowUps && key && !state.abortSignal?.aborted) {
      try {
        const llm = this.getLLM(key);
        const ctx = formatContextExcerpts(state.gradedDocuments);
        const fuRes = await llm.generateContent(buildFollowUpPrompt(state.question, answer, ctx));
        const match = fuRes.response.text().match(/\{[\s\S]*\}/);
        if (match) {
          const parsed = JSON.parse(match[0]);
          if (Array.isArray(parsed.followUps)) {
            followUps = parsed.followUps.slice(0, 3);
          }
        }
      } catch (err) {
        logger.warn({ err: err.message }, 'Follow-up generation failed');
        degraded = true;
        nextReasons.push(`followups_failed: ${err.message}`);
        followUps = [];
      }
    }

    const duration = Date.now() - start;
    return {
      answer,
      structuredAnswerable,
      citations,
      regeneratedOnce,
      replacedAfterStream,
      isFound,
      refused,
      faithfulness,
      answerRelevancy,
      judgeReason,
      followUps,
      degraded,
      degradedReasons: nextReasons,
      stageLatency: { ...state.stageLatency, guardrail: duration },
      executionLog: [
        ...(state.executionLog || []),
        {
          node: 'GUARDRAIL',
          description: isFound
            ? runJudge
              ? `Faithfulness ${(faithfulness * 100).toFixed(0)}%, Relevancy ${(answerRelevancy * 100).toFixed(0)}%`
              : 'Structured citation guardrail passed'
            : 'Out-of-scope or low-faithfulness query safely refused',
          isFound,
          durationMs: duration,
          timestamp: Date.now()
        }
      ]
    };
  }

  async execute(input) {
    const defaults = getRuntimeSettings();
    const {
      question,
      history = [],
      ownerId = 'default',
      apiKey = '',
      mode = defaults.mode,
      fusionMethod = defaults.fusionMethod,
      alpha = defaults.alpha,
      topK = defaults.topK,
      rerank = defaults.rerank,
      multiQuery = defaults.multiQuery,
      style = 'simple',
      marks = 5,
      language = 'english',
      documentIds = null,
      documentId = null,
      pageMin = null,
      pageMax = null,
      fileTypes = null,
      onToken = null,
      onReplace = null,
      abortSignal = null,
      runJudge = false,
      includeFollowUps = false,
      useCache = true,
      faithfulnessThreshold = defaults.faithfulnessThreshold
    } = input;

    const totalStart = Date.now();
    const traceId = createTraceId();
    const scopedDocIds =
      Array.isArray(documentIds) && documentIds.length > 0
        ? documentIds
        : documentId
          ? [documentId]
          : null;

    const cacheKey = buildAnswerCacheKey({
      question,
      config: {
        mode,
        fusionMethod,
        alpha,
        topK,
        rerank,
        multiQuery,
        runJudge,
        faithfulnessThreshold,
        model: this.modelName,
        embeddingModel: this.embeddings.modelName,
        ownerId,
        style,
        marks,
        language,
        documentIds: scopedDocIds,
        pageMin,
        pageMax,
        fileTypes
      },
      docsVersion: vectorStore.docsVersion
    });

    if (useCache && history.length === 0) {
      const cachedResp = answerCache.get(cacheKey);
      if (cachedResp) {
        const cacheLatency = Date.now() - totalStart;
        const latencySavedMs = Math.max(0, (cachedResp.latencyMs || 0) - cacheLatency);
        if (typeof onToken === 'function' && cachedResp.answer) {
          onToken(cachedResp.answer);
        }
        const cachedTrace = {
          traceId,
          ownerId,
          question,
          rewrittenQuery: cachedResp.rewrittenQuery || question,
          filters: { documentIds: scopedDocIds, pageMin, pageMax, fileTypes },
          mode,
          cached: true,
          degraded: Boolean(cachedResp.degraded),
          degradedReasons: cachedResp.degradedReasons || [],
          latencySavedMs,
          retrievedChunks: cachedResp.retrievedChunks,
          guardrail: { refused: cachedResp.refused, faithfulness: cachedResp.metrics?.quality?.groundedness ?? 1 },
          timings: { ...cachedResp.metrics?.latency, total: cacheLatency },
          createdAt: new Date().toISOString()
        };
        saveTrace(cachedTrace);
        logger.info({ traceId, cached: true, latencySavedMs }, 'RAG query served from cache');

        return {
          ...cachedResp,
          traceId,
          cached: true,
          latencySavedMs,
          metrics: {
            ...cachedResp.metrics,
            cached: true,
            latencySavedMs,
            latency: { ...cachedResp.metrics.latency, total: cacheLatency }
          }
        };
      }
    }

    const initialState = {
      traceId,
      ownerId,
      apiKey,
      question,
      rewrittenQuery: question,
      wasRewritten: false,
      searchQueries: [question],
      history,
      mode,
      fusionMethod,
      alpha,
      topK,
      enableRerank: Boolean(rerank),
      multiQuery,
      style,
      marks,
      language,
      documentIds: scopedDocIds,
      pageMin,
      pageMax,
      fileTypes,
      faithfulnessThreshold,
      runJudge,
      includeFollowUps,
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
      cached: false,
      latencySavedMs: 0,
      latency: state.stageLatency,
      retrieval: {
        mode,
        fusionMethod,
        alpha,
        rerank,
        multiQuery,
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
        judged: Boolean(runJudge),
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
      searchQueries: state.searchQueries,
      filters: { documentIds: scopedDocIds, pageMin, pageMax, fileTypes },
      mode,
      cached: false,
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

    const responseObj = {
      traceId,
      cached: false,
      latencySavedMs: 0,
      degraded: Boolean(state.degraded),
      degradedReasons: state.degradedReasons || [],
      replacedAfterStream: Boolean(state.replacedAfterStream),
      citations: state.citations || [],
      question: state.question,
      rewrittenQuery: state.rewrittenQuery,
      wasRewritten: state.wasRewritten,
      answer: state.answer,
      followUps: state.followUps,
      isFound: state.isFound,
      refused: state.refused,
      retrievedChunks: allChunks,
      executionLog: state.executionLog,
      metrics,
      latencyMs: totalLatency,
      modelUsed: this.modelName,
      embeddingModelUsed: this.embeddings.modelName
    };

    // P0-8: Never cache runJudge: false results under normal queries unless runJudge: true
    if (useCache && history.length === 0 && runJudge) {
      answerCache.set(cacheKey, responseObj);
    }

    return responseObj;
  }
}
