/**
 * ============================================================================
 * RAG Summarizer: Document Executive Summary Pipeline
 * ============================================================================
 * Concepts:
 * - Map-Reduce / Stuffing Summarization: Aggregates full document text or
 *   key chunks and prompts the foundation model for an executive summary,
 *   structured bullets, and automated follow-up questions.
 * ============================================================================
 */
import { GoogleGenerativeAI } from '@google/generative-ai';
import { buildSummaryPrompt } from './prompts.js';
import dotenv from 'dotenv';
dotenv.config();

export class DocumentSummarizer {
  constructor({
    apiKey = process.env.GEMINI_API_KEY || '',
    modelName = process.env.GEMINI_MODEL || 'gemini-3.5-flash-lite'
  } = {}) {
    this.apiKey = apiKey;
    this.modelName = modelName;
  }

  getLLM() {
    const key = process.env.GEMINI_API_KEY || this.apiKey;
    if (!key) {
      throw new Error("Missing Gemini API Key. Please provide a key from https://aistudio.google.com/app/apikey.");
    }
    const genAI = new GoogleGenerativeAI(key);
    return genAI.getGenerativeModel({
      model: this.modelName,
      generationConfig: {
        temperature: 0.2,
        maxOutputTokens: 2048
      }
    });
  }

  /**
   * Generate executive summary from document chunks or raw text
   * @param {string} fullText - Consolidated text from document chunks
   * @param {string} title - Document title / filename
   * @returns {Promise<{ summary: string, wordCount: number, latencyMs: number }>}
   */
  async summarize(fullText, title = 'Document') {
    const startTime = Date.now();
    const prompt = buildSummaryPrompt(fullText, title);

    const llm = this.getLLM();
    const result = await llm.generateContent(prompt);
    const response = await result.response;
    const summaryText = response.text();

    return {
      title,
      summary: summaryText,
      wordCount: fullText.split(/\s+/).length,
      latencyMs: Date.now() - startTime
    };
  }
}
