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
    apiKey = process.env.GEMINI_API_KEY || 'AIzaSyCqO_dDOHvuU115zswwREMg1qrvtYiwYTM',
    modelName = process.env.GEMINI_MODEL || 'gemini-2.5-flash'
  } = {}) {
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
   * Generate executive summary from document chunks or raw text
   * @param {string} fullText - Consolidated text from document chunks
   * @param {string} title - Document title / filename
   * @returns {Promise<{ summary: string, wordCount: number, latencyMs: number }>}
   */
  async summarize(fullText, title = 'Document') {
    const startTime = Date.now();
    const prompt = buildSummaryPrompt(fullText, title);

    const result = await this.llm.generateContent(prompt);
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
