import { GoogleGenerativeAI } from '@google/generative-ai';
import dotenv from 'dotenv';
dotenv.config();

const DEFAULT_BATCH_SIZE = 20;
const MAX_RETRIES = 3;
const BASE_RETRY_DELAY_MS = 500;

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function isRetryableError(err) {
  const status = err?.status || err?.statusCode;
  if (status === 429 || (status >= 500 && status < 600)) return true;
  const msg = (err?.message || '').toLowerCase();
  return msg.includes('429') || msg.includes('rate limit') || msg.includes('503') || msg.includes('500') || msg.includes('timeout');
}

export class GeminiEmbeddings {
  constructor({
    apiKey = process.env.GEMINI_API_KEY || '',
    modelName = 'gemini-embedding-001',
    batchSize = DEFAULT_BATCH_SIZE
  } = {}) {
    this.modelName = modelName;
    this.batchSize = batchSize;
    this.setApiKey(apiKey);
  }

  setApiKey(apiKey) {
    this.apiKey = (apiKey || '').trim();
    if (this.apiKey) {
      const genAI = new GoogleGenerativeAI(this.apiKey);
      this.embedModel = genAI.getGenerativeModel({ model: this.modelName });
    } else {
      this.embedModel = null;
    }
  }

  async _withRetry(fn) {
    let lastErr;
    for (let attempt = 0; attempt <= MAX_RETRIES; attempt++) {
      try {
        return await fn();
      } catch (err) {
        lastErr = err;
        if (!isRetryableError(err) || attempt === MAX_RETRIES) {
          throw err;
        }
        const delay = BASE_RETRY_DELAY_MS * Math.pow(2, attempt);
        await sleep(delay);
      }
    }
    throw lastErr;
  }

  async embedQuery(text) {
    if (!text || !text.trim()) {
      return new Array(768).fill(0);
    }
    if (!this.apiKey) {
      return this.fallbackEmbedding(text);
    }
    try {
      if (!this.embedModel) {
        const genAI = new GoogleGenerativeAI(this.apiKey);
        this.embedModel = genAI.getGenerativeModel({ model: this.modelName });
      }
      const response = await this._withRetry(() =>
        this.embedModel.embedContent(text.slice(0, 8000))
      );
      return response.embedding.values;
    } catch (err) {
      const status = err?.status || 0;
      const msg = (err?.message || '').toLowerCase();
      if (status === 401 || status === 403 || msg.includes('api key') || msg.includes('leaked')) {
        const authErr = new Error('Gemini API key is invalid or revoked. Please update your key.');
        authErr.statusCode = 401;
        authErr.code = 'INVALID_API_KEY';
        throw authErr;
      }
      throw err;
    }
  }

  /**
   * Embed documents in batches (default 20 chunks per batch) with retry + backoff.
   */
  async embedDocuments(texts) {
    if (!Array.isArray(texts) || texts.length === 0) return [];
    if (!this.apiKey) {
      return texts.map(t => this.fallbackEmbedding(t));
    }
    if (!this.embedModel) {
      const genAI = new GoogleGenerativeAI(this.apiKey);
      this.embedModel = genAI.getGenerativeModel({ model: this.modelName });
    }

    const results = [];
    for (let i = 0; i < texts.length; i += this.batchSize) {
      const batch = texts.slice(i, i + this.batchSize);
      if (typeof this.embedModel.batchEmbedContents === 'function') {
        try {
          const batchResp = await this._withRetry(() =>
            this.embedModel.batchEmbedContents({
              requests: batch.map(t => ({
                content: { role: 'user', parts: [{ text: (t || '').slice(0, 8000) }] }
              }))
            })
          );
          if (Array.isArray(batchResp?.embeddings)) {
            for (const item of batchResp.embeddings) {
              results.push(item.values);
            }
            continue;
          }
        } catch (err) {
          const status = err?.status || 0;
          const msg = (err?.message || '').toLowerCase();
          if (status === 401 || status === 403 || msg.includes('api key') || msg.includes('leaked')) {
            const authErr = new Error('Gemini API key is invalid or revoked. Please update your key.');
            authErr.statusCode = 401;
            authErr.code = 'INVALID_API_KEY';
            throw authErr;
          }
          // Fall back to sequential embedQuery on non-auth batch errors
        }
      }

      for (const text of batch) {
        results.push(await this.embedQuery(text));
      }
    }
    return results;
  }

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
