/**
 * ============================================================================
 * RAG Embeddings: Gemini Embeddings Service
 * ============================================================================
 * Concepts:
 * - Text Embeddings: High-dimensional numeric vectors (768 dimensions) that encode
 *   semantic meaning. Words or passages with similar meanings map close together.
 * - Cosine Similarity: Metric to compute angle between vectors: (A · B) / (||A|| * ||B||).
 * ============================================================================
 */
import { GoogleGenerativeAI } from '@google/generative-ai';
import dotenv from 'dotenv';
dotenv.config();

export class GeminiEmbeddings {
  /**
   * @param {Object} [config]
   * @param {string} [config.apiKey] - Google AI Studio API key
   * @param {string} [config.modelName='gemini-embedding-001'] - Embedding model name
   */
  constructor({
    apiKey = process.env.GEMINI_API_KEY || 'AIzaSyCqO_dDOHvuU115zswwREMg1qrvtYiwYTM',
    modelName = 'gemini-embedding-001'
  } = {}) {
    this.apiKey = apiKey;
    this.modelName = modelName;
    const genAI = new GoogleGenerativeAI(this.apiKey);
    this.embedModel = genAI.getGenerativeModel({ model: this.modelName });
  }

  /**
   * Embed a single query string or chunk
   * @param {string} text - Text to convert into a vector
   * @returns {Promise<number[]>} - Array of floats (vector embedding)
   */
  async embedQuery(text) {
    if (!text || !text.trim()) {
      return new Array(768).fill(0);
    }
    try {
      const response = await this.embedModel.embedContent(text.slice(0, 8000));
      return response.embedding.values;
    } catch (err) {
      console.warn(`[GeminiEmbeddings] API error: ${err.message}. Using deterministic fallback.`);
      return this.fallbackEmbedding(text);
    }
  }

  /**
   * Embed an array of chunk strings in batch
   * @param {string[]} texts - List of chunk texts
   * @returns {Promise<number[][]>} - List of embedding vectors
   */
  async embedDocuments(texts) {
    const embeddings = [];
    for (const text of texts) {
      const vec = await this.embedQuery(text);
      embeddings.push(vec);
    }
    return embeddings;
  }

  /**
   * Deterministic bag-of-words projection for offline fallback
   */
  fallbackEmbedding(text, dim = 768) {
    const vec = new Array(dim).fill(0);
    const tokens = text.toLowerCase().split(/\s+/);
    for (const token of tokens) {
      let hash = 0;
      for (let i = 0; i < token.length; i++) {
        hash = (hash << 5) - hash + token.charCodeAt(i);
        hash |= 0;
      }
      const idx = Math.abs(hash) % dim;
      vec[idx] += 1.0;
    }
    const norm = Math.sqrt(vec.reduce((sum, v) => sum + v * v, 0));
    return norm > 0 ? vec.map(v => v / norm) : vec;
  }
}
