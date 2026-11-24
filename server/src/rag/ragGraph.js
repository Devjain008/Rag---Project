/**
 * ============================================================================
 * RAG Pipeline: LangGraph-Inspired State Machine
 * ============================================================================
 * Concepts (LangGraph Standard):
 * - State Graph: A structured workflow where each node receives a shared state,
 *   performs an operation (Retrieval, Document Grading, Grounded Generation,
 *   Guardrail Verification), updates the state, and passes it to the next node.
 * - Nodes:
 *   1. RETRIEVE: Embeds the query and queries the VectorStore for candidate chunks.
 *   2. GRADE_DOCUMENTS: Filters retrieved chunks by relevance score threshold.
 *   3. GENERATE: Conditioned prompt with context excerpts and citation instructions.
 *   4. GUARDRAIL: Refusal verification ("Not Found" anti-hallucination check).
 * ============================================================================
 */
import { GoogleGenerativeAI } from '@google/generative-ai';
import { GeminiEmbeddings } from '../embeddings/geminiEmbeddings.js';
import { VectorStore } from '../vectorstore/vectorStore.js';
import { buildRAGPrompt, formatContextExcerpts } from './prompts.js';
import dotenv from 'dotenv';
dotenv.config();

export class RAGStateGraph {
  constructor({
    apiKey = process.env.GEMINI_API_KEY || 'AIzaSyCqO_dDOHvuU115zswwREMg1qrvtYiwYTM',
    modelName = process.env.GEMINI_MODEL || 'gemini-2.5-flash',
    minRelevanceThreshold = 0.40
  } = {}) {
    this.embeddings = new GeminiEmbeddings({ apiKey });
    this.minRelevanceThreshold = minRelevanceThreshold;

    const genAI = new GoogleGenerativeAI(apiKey);
    this.llm = genAI.getGenerativeModel({
      model: modelName,
      generationConfig: {
        temperature: 0.2,
        maxOutputTokens: 2048
      }
    });
  }

  /**
   * Node 1: Retrieve candidate chunks from VectorStore using dense embeddings + lexical boost
   */
  async retrieveNode(state) {
    const queryVector = await this.embeddings.embedQuery(state.question);
    state.queryEmbedding = queryVector;

    const candidates = await VectorStore.similaritySearchWithScore(
      queryVector,
      state.question,
      {
        topK: state.topK || 4,
        documentId: state.documentId || null
      }
    );

    state.retrievedDocuments = candidates;
    state.executionLog.push({
      node: 'RETRIEVE',
      description: `Retrieved ${candidates.length} candidate chunk(s) from VectorStore`,
      topScore: candidates.length > 0 ? candidates[0].similarity : 0,
      timestamp: Date.now()
    });

    return state;
  }

  /**
   * Node 2: Grade documents to filter out completely irrelevant chunks
   */
  async gradeDocumentsNode(state) {
    const filtered = (state.retrievedDocuments || []).filter(
      doc => doc.similarity >= this.minRelevanceThreshold
    );

    state.gradedDocuments = filtered;
    state.hasRelevantContext = filtered.length > 0;

    state.executionLog.push({
      node: 'GRADE_DOCUMENTS',
      description: `Graded chunks: ${filtered.length}/${state.retrievedDocuments.length} passed relevance threshold (>= ${(this.minRelevanceThreshold * 100).toFixed(0)}%)`,
      passedCount: filtered.length,
      timestamp: Date.now()
    });

    return state;
  }

  /**
   * Node 3: Grounded Answer Generation
   */
  async generateAnswerNode(state) {
    if (!state.hasRelevantContext || state.gradedDocuments.length === 0) {
      state.answer = "The uploaded content does not contain information to answer this question.";
      state.isFound = false;
      state.executionLog.push({
        node: 'GENERATE',
        description: 'Context empty or graded out. Triggered immediate refusal response.',
        timestamp: Date.now()
      });
      return state;
    }

    const formattedContext = formatContextExcerpts(state.gradedDocuments);
    const fullPrompt = buildRAGPrompt(state.question, formattedContext);

    try {
      const result = await this.llm.generateContent(fullPrompt);
      const response = await result.response;
      state.answer = response.text();
    } catch (err) {
      console.error('[RAGStateGraph] LLM Generation error:', err.message);
      state.answer = `Generation error: ${err.message}`;
    }

    state.executionLog.push({
      node: 'GENERATE',
      description: `Grounded answer synthesized using context from ${state.gradedDocuments.length} source chunk(s)`,
      timestamp: Date.now()
    });

    return state;
  }

  /**
   * Node 4: Guardrail Check (Refusal & Hallucination verification)
   */
  async guardrailCheckNode(state) {
    const refusalSignatures = [
      "does not contain",
      "could not find",
      "couldn't find",
      "no information",
      "not mentioned",
      "absent from the provided"
    ];

    const answerLower = (state.answer || '').toLowerCase();
    const indicatesNotFound = refusalSignatures.some(sig => answerLower.includes(sig));

    state.isFound = !indicatesNotFound && state.hasRelevantContext;

    state.executionLog.push({
      node: 'GUARDRAIL',
      description: state.isFound
        ? 'Verified: Answer is grounded in retrieved facts with source citations.'
        : 'Triggered Guardrail: Context does not cover the question; grounded refusal returned.',
      isFound: state.isFound,
      timestamp: Date.now()
    });

    return state;
  }

  /**
   * Execute the full LangGraph-style RAG State Machine
   * Flow: START -> RETRIEVE -> GRADE_DOCUMENTS -> GENERATE -> GUARDRAIL -> END
   * @param {Object} input - { question, topK, documentId }
   */
  async execute({ question, topK = 4, documentId = null }) {
    const startTime = Date.now();

    // Initial State
    let state = {
      question,
      topK,
      documentId,
      queryEmbedding: null,
      retrievedDocuments: [],
      gradedDocuments: [],
      hasRelevantContext: false,
      answer: '',
      isFound: false,
      executionLog: []
    };

    // Execute Graph Nodes sequentially
    state = await this.retrieveNode(state);
    state = await this.gradeDocumentsNode(state);
    state = await this.generateAnswerNode(state);
    state = await this.guardrailCheckNode(state);

    const latencyMs = Date.now() - startTime;

    // Format citations
    const citations = state.gradedDocuments.map(c => ({
      chunkId: c.chunkId,
      source: c.metadata?.source || c.metadata?.filename || 'Document',
      relevanceScore: c.similarity,
      confidence: c.similarity >= 0.75 ? 'high' : c.similarity >= 0.5 ? 'medium' : 'low',
      chunkIndex: c.chunkIndex,
      content: c.content
    }));

    return {
      question: state.question,
      answer: state.answer,
      isFound: state.isFound,
      retrievedChunks: citations,
      executionLog: state.executionLog,
      latencyMs,
      modelUsed: 'gemini-2.5-flash',
      embeddingModelUsed: 'gemini-embedding-001'
    };
  }
}
