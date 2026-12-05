import { GoogleGenerativeAI } from '@google/generative-ai';
import { GeminiEmbeddings } from '../embeddings/geminiEmbeddings.js';
import { vectorStore } from '../vectorstore/vectorStore.js';
import {
  REFUSAL_MESSAGE,
  buildRAGPrompt,
  buildGroundednessJudgePrompt,
  formatContextExcerpts
} from './prompts.js';
import {
  estimateTokens,
  calculateEstimatedCost,
  computeLexicalGroundedness,
  parseJudgeJson
} from './metrics.js';
import { env } from '../config/env.js';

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
      throw new Error(
        'Missing Gemini API Key. Please configure a valid key from https://aistudio.google.com/app/apikey.'
      );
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

  async retrieveNode(state) {
    // 1. Embed query (skip API call in pure keyword mode for zero embedding latency)
    const embedStart = Date.now();
    if (state.mode !== 'keyword') {
      state.queryEmbedding = await this.embeddings.embedQuery(state.question);
    }
    state.stageLatency.embedQuery = Date.now() - embedStart;

    // 2. Retrieve from hybrid vector store
    const retrieveStart = Date.now();
    const candidates = await vectorStore.search({
      queryEmbedding: state.queryEmbedding,
      queryText: state.question,
      mode: state.mode,
      fusionMethod: state.fusionMethod,
      alpha: state.alpha,
      topK: state.topK,
      rerank: state.rerank,
      documentIds: state.documentIds
    });
    state.stageLatency.retrieve = Date.now() - retrieveStart;

    state.retrievedDocuments = candidates;
    state.executionLog.push({
      node: 'RETRIEVE',
      description: `Mode=${state.mode} (${state.fusionMethod}${state.rerank ? '+MMR' : ''}): retrieved ${candidates.length} chunk(s)`,
      topScore: candidates.length > 0 ? candidates[0].fusedScore : 0,
      durationMs: state.stageLatency.embedQuery + state.stageLatency.retrieve,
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
        // Hybrid: require at least one strong underlying signal (semantic OR BM25)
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
      description: `Graded ${passed.length}/${graded.length} chunk(s) passed relevance gate (${state.mode})`,
      passedCount: passed.length,
      durationMs: state.stageLatency.grade,
      timestamp: Date.now()
    });

    return state;
  }

  async generateAnswerNode(state, { onToken = null } = {}) {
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
    const fullPrompt = buildRAGPrompt(state.question, formattedContext);
    state.inputTokens = estimateTokens(fullPrompt);

    try {
      const llm = this.getLLM();
      if (typeof onToken === 'function') {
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
        if (usage) {
          state.inputTokens = usage.promptTokenCount || state.inputTokens;
          state.outputTokens = usage.candidatesTokenCount || estimateTokens(fullText);
        } else {
          state.outputTokens = estimateTokens(fullText);
        }
        state.answer = fullText.trim() || REFUSAL_MESSAGE;
      } else {
        const result = await llm.generateContent(fullPrompt);
        const response = await result.response;
        const text = response.text().trim();
        const usage = response.usageMetadata;
        if (usage) {
          state.inputTokens = usage.promptTokenCount || state.inputTokens;
          state.outputTokens = usage.candidatesTokenCount || estimateTokens(text);
        } else {
          state.outputTokens = estimateTokens(text);
        }
        state.answer = text || REFUSAL_MESSAGE;
      }
    } catch (err) {
      state.llmError = err.message;
      const errLower = err.message.toLowerCase();
      if (errLower.includes('403') || errLower.includes('api key') || errLower.includes('leaked')) {
        throw new Error(
          'Gemini API key is missing, invalid, or revoked. Please configure a valid key in the header or server/.env.'
        );
      }
      throw err;
    }

    state.stageLatency.generate = Date.now() - start;
    state.executionLog.push({
      node: 'GENERATE',
      description: `Synthesized answer from ${state.gradedDocuments.length} grounded chunk(s)`,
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

    // Groundedness / Faithfulness evaluation
    if (state.refused) {
      state.groundedness = 1.0; // Proper refusal is 100% faithful to context
    } else {
      const lexicalScore = computeLexicalGroundedness(state.answer, state.gradedDocuments);
      state.groundedness = lexicalScore;

      if (runJudge) {
        try {
          const llm = this.getLLM();
          const formattedContext = formatContextExcerpts(state.gradedDocuments);
          const judgePrompt = buildGroundednessJudgePrompt(
            state.question,
            state.answer,
            formattedContext
          );
          const res = await llm.generateContent(judgePrompt);
          const parsed = parseJudgeJson(res.response.text());
          if (parsed) {
            state.groundedness = parsed.groundedness;
            state.judgeReason = parsed.reason;
          }
        } catch {
          // Keep lexical groundedness score if judge call fails
        }
      }
    }

    state.stageLatency.guardrail = Date.now() - start;
    state.executionLog.push({
      node: 'GUARDRAIL',
      description: state.isFound
        ? `Verified groundedness (${(state.groundedness * 100).toFixed(0)}%) with source citations`
        : 'Guardrail triggered: out-of-scope query safely refused',
      isFound: state.isFound,
      groundedness: state.groundedness,
      durationMs: state.stageLatency.guardrail,
      timestamp: Date.now()
    });

    return state;
  }

  async execute({
    question,
    mode = 'hybrid',
    fusionMethod = 'rrf',
    alpha = 0.5,
    topK = 4,
    rerank = false,
    documentIds = null,
    documentId = null,
    onToken = null,
    runJudge = true
  }) {
    const totalStart = Date.now();
    const scopedDocIds =
      Array.isArray(documentIds) && documentIds.length > 0
        ? documentIds
        : documentId
          ? [documentId]
          : null;

    let state = {
      question,
      mode,
      fusionMethod,
      alpha,
      topK,
      rerank,
      documentIds: scopedDocIds,
      queryEmbedding: null,
      retrievedDocuments: [],
      gradedDocuments: [],
      hasRelevantContext: false,
      answer: '',
      isFound: false,
      refused: false,
      groundedness: 0,
      judgeReason: '',
      inputTokens: 0,
      outputTokens: 0,
      stageLatency: {
        embedQuery: 0,
        retrieve: 0,
        grade: 0,
        generate: 0,
        guardrail: 0,
        timeToFirstToken: null
      },
      executionLog: []
    };

    state = await this.retrieveNode(state);
    state = await this.gradeDocumentsNode(state);
    state = await this.generateAnswerNode(state, { onToken });
    state = await this.guardrailCheckNode(state, { runJudge });

    const totalLatency = Date.now() - totalStart;
    state.stageLatency.total = totalLatency;

    const allChunks = state.retrievedDocuments;
    const avgScore =
      allChunks.length > 0
        ? Number((allChunks.reduce((s, c) => s + c.fusedScore, 0) / allChunks.length).toFixed(4))
        : 0;
    const topScore = allChunks.length > 0 ? allChunks[0].fusedScore : 0;
    const confidence = state.refused
      ? Number((1 - topScore * 0.2).toFixed(3))
      : Number((0.6 * state.groundedness + 0.4 * topScore).toFixed(3));

    const metrics = {
      latency: state.stageLatency,
      retrieval: {
        mode,
        fusionMethod,
        alpha,
        rerank,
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
        estimatedCost: calculateEstimatedCost(
          this.modelName,
          state.inputTokens,
          state.outputTokens
        )
      },
      quality: {
        groundedness: state.groundedness,
        confidence,
        refused: state.refused,
        judgeReason: state.judgeReason
      }
    };

    return {
      question: state.question,
      answer: state.answer,
      isFound: state.isFound,
      refused: state.refused,
      retrievedChunks: allChunks,
      executionLog: state.executionLog,
      metrics,
      latencyMs: totalLatency,
      modelUsed: this.modelName,
      embeddingModelUsed: this.embeddings.modelName
    };
  }
}
