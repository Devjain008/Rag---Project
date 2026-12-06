import { GoogleGenerativeAI } from '@google/generative-ai';
import { GeminiEmbeddings } from '../embeddings/geminiEmbeddings.js';
import { vectorStore, reciprocalRankFusion } from '../vectorstore/vectorStore.js';
import {
  REFUSAL_MESSAGE,
  buildRAGPrompt,
  buildFollowUpPrompt,
  formatContextExcerpts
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

export class RAGStateGraph {
  constructor({
    apiKey = env.GEMINI_API_KEY || '',
    modelName = env.GEMINI_MODEL || 'gemini-3.5-flash-lite'
  } = {}) {
    this.apiKey = apiKey;
    this.modelName = modelName;
    this.embeddings = new GeminiEmbeddings({ apiKey: this.apiKey });
  }

  getLLM() {
    const key = process.env.GEMINI_API_KEY || this.apiKey;
    if (!key) {
      throw new Error('Add your Gemini API key');
    }
    if (!this.llm || this.apiKey !== key) {
      this.apiKey = key;
      this.embeddings = new GeminiEmbeddings({ apiKey: key });
      const genAI = new GoogleGenerativeAI(key);
      this.llm = genAI.getGenerativeModel({
        model: this.modelName,
        generationConfig: {
          temperature: 0.2,
          maxOutputTokens: 2048
        }
      });
    }
    return this.llm;
  }

  async _getQueryEmbedding(text) {
    const normKey = `${this.embeddings.modelName}::${normalizeQueryText(text)}`;
    const hit = embeddingCache.get(normKey);
    if (hit) return { vector: hit, cacheHit: true };
    const vector = await this.embeddings.embedQuery(text);
    embeddingCache.set(normKey, vector);
    return { vector, cacheHit: false };
  }

  async rewriteNode(state) {
    const start = Date.now();
    const key = process.env.GEMINI_API_KEY || this.apiKey;
    const { rewrittenQuery, wasRewritten } = await rewriteFollowUpQuery(
      state.question,
      state.history,
      { apiKey: key, modelName: this.modelName }
    );
    state.rewrittenQuery = rewrittenQuery;
    state.wasRewritten = wasRewritten;

    if (state.multiQuery) {
      state.searchQueries = await expandMultiQuery(rewrittenQuery, {
        apiKey: key,
        modelName: this.modelName
      });
    } else {
      state.searchQueries = [rewrittenQuery];
    }

    state.stageLatency.rewrite = Date.now() - start;
    state.executionLog.push({
      node: 'REWRITE',
      description: wasRewritten
        ? `Rewrote follow-up to "${rewrittenQuery}"`
        : `Standalone query (${state.searchQueries.length} search query)`,
      durationMs: state.stageLatency.rewrite,
      timestamp: Date.now()
    });
    return state;
  }

  async retrieveNode(state) {
    const embedStart = Date.now();
    const queries = state.searchQueries || [state.rewrittenQuery || state.question];
    const queryEmbeddings = [];
    for (const q of queries) {
      if (state.mode === 'keyword') {
        queryEmbeddings.push(null);
      } else {
        const { vector } = await this._getQueryEmbedding(q);
        queryEmbeddings.push(vector);
      }
    }
    state.queryEmbedding = queryEmbeddings[0];
    state.stageLatency.embedQuery = Date.now() - embedStart;

    const retrieveStart = Date.now();
    const candidateLimit = state.rerank ? Math.max(20, state.topK * 3) : state.topK;

    if (queries.length === 1) {
      state.retrievedDocuments = await vectorStore.search({
        queryEmbedding: queryEmbeddings[0],
        queryText: queries[0],
        mode: state.mode,
        fusionMethod: state.fusionMethod,
        alpha: state.alpha,
        topK: candidateLimit,
        rerank: false,
        documentIds: state.documentIds,
        pageMin: state.pageMin,
        pageMax: state.pageMax,
        fileTypes: state.fileTypes
      });
    } else {
      // Multi-query RRF fusion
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
      state.retrievedDocuments = Array.from(itemMap.values())
        .map(item => {
          const fused = Number(Math.min(1, (scoreMap.get(item.chunkId) || 0) / maxTheoretical).toFixed(4));
          return { ...item, fusedScore: fused, similarity: fused };
        })
        .sort((a, b) => b.fusedScore - a.fusedScore)
        .slice(0, candidateLimit)
        .map((c, idx) => ({ ...c, rank: idx + 1 }));
    }

    state.stageLatency.retrieve = Date.now() - retrieveStart;
    state.executionLog.push({
      node: 'RETRIEVE',
      description: `Mode=${state.mode}: retrieved ${state.retrievedDocuments.length} candidate(s)`,
      durationMs: state.stageLatency.embedQuery + state.stageLatency.retrieve,
      timestamp: Date.now()
    });
    return state;
  }

  async rerankNode(state) {
    const start = Date.now();
    if (!state.rerank || state.retrievedDocuments.length === 0) {
      state.stageLatency.rerank = 0;
      return state;
    }
    const key = process.env.GEMINI_API_KEY || this.apiKey;
    state.retrievedDocuments = await rerankCandidates({
      question: state.rewrittenQuery || state.question,
      candidates: state.retrievedDocuments,
      topK: state.topK,
      apiKey: key,
      modelName: this.modelName
    });
    state.stageLatency.rerank = Date.now() - start;
    state.executionLog.push({
      node: 'RERANK',
      description: `Reranked top candidates down to ${state.retrievedDocuments.length}`,
      durationMs: state.stageLatency.rerank,
      timestamp: Date.now()
    });
    return state;
  }

  async gradeDocumentsNode(state) {
    const start = Date.now();
    const graded = (state.retrievedDocuments || []).map(doc => {
      let used = false;
      if (state.mode === 'keyword') {
        used = (doc.rawBm25Score || 0) >= 1.5 && (doc.matchedKeywords?.length || 0) >= 1;
      } else if (state.mode === 'semantic') {
        used = (doc.semanticScore || 0) >= 0.28;
      } else {
        const hasSemanticSignal = (doc.semanticScore || 0) >= 0.28;
        const hasKeywordSignal = (doc.rawBm25Score || 0) >= 1.8 && (doc.matchedKeywords?.length || 0) >= 1;
        used = (hasSemanticSignal || hasKeywordSignal) && (doc.fusedScore || 0) >= 0.20;
      }
      return { ...doc, used };
    });

    const passed = graded.filter(d => d.used);
    state.retrievedDocuments = graded;
    state.gradedDocuments = passed;
    state.hasRelevantContext = passed.length > 0;
    state.stageLatency.grade = Date.now() - start;

    state.executionLog.push({
      node: 'GRADE_DOCUMENTS',
      description: `Graded ${passed.length}/${graded.length} chunk(s) passed threshold`,
      passedCount: passed.length,
      durationMs: state.stageLatency.grade,
      timestamp: Date.now()
    });
    return state;
  }

  async generateAnswerNode(state, { onToken = null, strictRetry = false } = {}) {
    const start = Date.now();

    if (!state.hasRelevantContext || state.gradedDocuments.length === 0) {
      state.answer = REFUSAL_MESSAGE;
      state.isFound = false;
      state.stageLatency.generate = Date.now() - start;
      state.executionLog.push({
        node: 'GENERATE',
        description: 'No chunks passed grading. Returned grounded refusal.',
        durationMs: state.stageLatency.generate,
        timestamp: Date.now()
      });
      return state;
    }

    const formattedContext = formatContextExcerpts(state.gradedDocuments);
    const fullPrompt = buildRAGPrompt(state.rewrittenQuery || state.question, formattedContext, {
      style: state.style,
      marks: state.marks,
      language: state.language,
      strictRetry
    });
    state.promptSent = fullPrompt.slice(0, 2000);
    state.inputTokens += estimateTokens(fullPrompt);

    const llm = this.getLLM();
    if (typeof onToken === 'function' && !strictRetry) {
      const streamResult = await llm.generateContentStream(fullPrompt);
      let fullText = '';
      let firstTokenRecorded = false;
      for await (const chunk of streamResult.stream) {
        const piece = chunk.text();
        if (piece) {
          if (!firstTokenRecorded) {
            state.stageLatency.timeToFirstToken = Date.now() - start;
            firstTokenRecorded = true;
          }
          fullText += piece;
          onToken(piece);
        }
      }
      const finalResp = await streamResult.response;
      const usage = finalResp?.usageMetadata;
      state.outputTokens += usage?.candidatesTokenCount || estimateTokens(fullText);
      state.answer = fullText.trim() || REFUSAL_MESSAGE;
    } else {
      const result = await llm.generateContent(fullPrompt);
      const response = await result.response;
      const text = response.text().trim();
      const usage = response.usageMetadata;
      state.outputTokens += usage?.candidatesTokenCount || estimateTokens(text);
      state.answer = text || REFUSAL_MESSAGE;
    }

    state.stageLatency.generate = (state.stageLatency.generate || 0) + (Date.now() - start);
    state.executionLog.push({
      node: 'GENERATE',
      description: strictRetry
        ? 'Regenerated answer with stricter grounding constraints'
        : `Synthesized answer from ${state.gradedDocuments.length} chunk(s)`,
      durationMs: state.stageLatency.generate,
      timestamp: Date.now()
    });
    return state;
  }

  async guardrailCheckNode(state, { runJudge = true } = {}) {
    const start = Date.now();
    const refusalSignatures = [
      'does not contain',
      'could not find',
      "couldn't find",
      'no information',
      'not mentioned',
      'absent from the provided'
    ];

    const answerLower = (state.answer || '').toLowerCase();
    const indicatesNotFound = refusalSignatures.some(sig => answerLower.includes(sig));
    state.isFound = !indicatesNotFound && state.hasRelevantContext;
    state.refused = !state.isFound;

    const key = process.env.GEMINI_API_KEY || this.apiKey;

    if (state.refused) {
      state.faithfulness = 1.0;
      state.answerRelevancy = 1.0;
      state.judgeReason = 'Grounded refusal';
    } else {
      const faith = await judgeFaithfulness({
        question: state.question,
        answer: state.answer,
        chunks: state.gradedDocuments,
        apiKey: runJudge ? key : '',
        modelName: this.modelName
      });
      state.faithfulness = faith.faithfulness;
      state.judgeReason = faith.reason;

      // Post-generation threshold check: regenerate once if below threshold
      if (runJudge && state.faithfulness < state.faithfulnessThreshold && !state.regeneratedOnce) {
        state.regeneratedOnce = true;
        await this.generateAnswerNode(state, { strictRetry: true });
        const retryFaith = await judgeFaithfulness({
          question: state.question,
          answer: state.answer,
          chunks: state.gradedDocuments,
          apiKey: key,
          modelName: this.modelName
        });
        state.faithfulness = retryFaith.faithfulness;
        state.judgeReason = retryFaith.reason;
        if (state.faithfulness < state.faithfulnessThreshold) {
          state.answer = REFUSAL_MESSAGE;
          state.isFound = false;
          state.refused = true;
        }
      }

      const rel = await judgeAnswerRelevancy({
        question: state.question,
        answer: state.answer,
        apiKey: runJudge ? key : '',
        modelName: this.modelName
      });
      state.answerRelevancy = rel.relevancy;
    }

    // Generate 3 follow-up suggestions when answer is found
    if (!state.refused && runJudge && key) {
      try {
        const llm = this.getLLM();
        const ctx = formatContextExcerpts(state.gradedDocuments);
        const fuRes = await llm.generateContent(buildFollowUpPrompt(state.question, state.answer, ctx));
        const match = fuRes.response.text().match(/\{[\s\S]*\}/);
        if (match) {
          const parsed = JSON.parse(match[0]);
          if (Array.isArray(parsed.followUps)) {
            state.followUps = parsed.followUps.slice(0, 3);
          }
        }
      } catch {
        state.followUps = [];
      }
    }

    state.stageLatency.guardrail = Date.now() - start;
    state.executionLog.push({
      node: 'GUARDRAIL',
      description: state.isFound
        ? `Faithfulness ${(state.faithfulness * 100).toFixed(0)}%, Relevancy ${(state.answerRelevancy * 100).toFixed(0)}%`
        : 'Out-of-scope or low-faithfulness query safely refused',
      isFound: state.isFound,
      durationMs: state.stageLatency.guardrail,
      timestamp: Date.now()
    });
    return state;
  }

  async execute(input) {
    const defaults = getRuntimeSettings();
    const {
      question,
      history = [],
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
      runJudge = true,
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
      config: { mode, fusionMethod, alpha, topK, rerank, multiQuery, style, marks, language, documentIds: scopedDocIds, pageMin, pageMax, fileTypes },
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
          question,
          rewrittenQuery: cachedResp.rewrittenQuery || question,
          filters: { documentIds: scopedDocIds, pageMin, pageMax, fileTypes },
          mode,
          cached: true,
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

    let state = {
      traceId,
      question,
      rewrittenQuery: question,
      wasRewritten: false,
      searchQueries: [question],
      history,
      mode,
      fusionMethod,
      alpha,
      topK,
      rerank,
      multiQuery,
      style,
      marks,
      language,
      documentIds: scopedDocIds,
      pageMin,
      pageMax,
      fileTypes,
      faithfulnessThreshold,
      regeneratedOnce: false,
      queryEmbedding: null,
      retrievedDocuments: [],
      gradedDocuments: [],
      hasRelevantContext: false,
      promptSent: '',
      answer: '',
      isFound: false,
      refused: false,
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
      executionLog: []
    };

    state = await this.rewriteNode(state);
    state = await this.retrieveNode(state);
    state = await this.rerankNode(state);
    state = await this.gradeDocumentsNode(state);
    state = await this.generateAnswerNode(state, { onToken });
    state = await this.guardrailCheckNode(state, { runJudge });

    const totalLatency = Date.now() - totalStart;
    state.stageLatency.total = totalLatency;

    const allChunks = state.retrievedDocuments;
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
        chunksPassedGrading: state.gradedDocuments.length,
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
        confidence,
        refused: state.refused,
        judgeReason: state.judgeReason
      }
    };

    saveTrace({
      traceId,
      question: state.question,
      rewrittenQuery: state.rewrittenQuery,
      wasRewritten: state.wasRewritten,
      searchQueries: state.searchQueries,
      filters: { documentIds: scopedDocIds, pageMin, pageMax, fileTypes },
      mode,
      cached: false,
      retrievedChunks: allChunks,
      grading: {
        passed: state.gradedDocuments.length,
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
      { traceId, mode, totalLatency, faithfulness: state.faithfulness, refused: state.refused },
      'RAG query executed'
    );

    const responseObj = {
      traceId,
      cached: false,
      latencySavedMs: 0,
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

    if (useCache && history.length === 0) {
      answerCache.set(cacheKey, responseObj);
    }

    return responseObj;
  }
}
