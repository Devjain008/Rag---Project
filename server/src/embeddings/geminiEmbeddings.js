import { logger } from '../utils/logger.js';

const DEFAULT_BATCH_SIZE = 20;
const MAX_RETRIES = 3;
const BASE_RETRY_DELAY_MS = 500;

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function isRetryableStatus(status) {
  return status === 429 || (status >= 500 && status < 600);
}

export function l2Normalize(vec) {
  if (!Array.isArray(vec) || vec.length === 0) return [];
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  const norm = Math.sqrt(sumSq);
  if (norm === 0) return vec;
  return vec.map(v => v / norm);
}

export class GeminiEmbeddings {
  constructor({
    apiKey = process.env.GEMINI_API_KEY || '',
    modelName = process.env.GEMINI_EMBED_MODEL || 'gemini-embedding-001',
    outputDimensionality = Number(process.env.GEMINI_EMBED_DIM || 768),
    batchSize = DEFAULT_BATCH_SIZE
  } = {}) {
    this.modelName = modelName;
    this.outputDimensionality = outputDimensionality;
    this.batchSize = batchSize;
    this.apiKey = (apiKey || '').trim();
  }

  setApiKey(apiKey) {
    this.apiKey = (apiKey || '').trim();
  }

  async _fetchWithRetry(url, body) {
    let lastErr;
    for (let attempt = 0; attempt <= MAX_RETRIES; attempt++) {
      try {
        const res = await fetch(url, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body)
        });

        if (!res.ok) {
          const text = await res.text();
          if (res.status === 401 || res.status === 403 || text.toLowerCase().includes('api_key_invalid') || text.toLowerCase().includes('leaked')) {
            const authErr = new Error('Gemini API key is invalid or revoked. Please update your key.');
            authErr.statusCode = 401;
            authErr.code = 'INVALID_API_KEY';
            throw authErr;
          }
          if (isRetryableStatus(res.status) && attempt < MAX_RETRIES) {
            const delayMs = res.status === 429 && process.env.NODE_ENV !== 'test'
              ? 20000 * (attempt + 1)
              : BASE_RETRY_DELAY_MS * Math.pow(2, attempt);
            await sleep(delayMs);
            continue;
          }
          throw new Error(`Gemini Embeddings HTTP ${res.status}: ${text.slice(0, 200)}`);
        }

        return await res.json();
      } catch (err) {
        lastErr = err;
        if (err.statusCode === 401 || attempt === MAX_RETRIES) throw err;
        await sleep(BASE_RETRY_DELAY_MS * Math.pow(2, attempt));
      }
    }
    throw lastErr;
  }

  async embedQuery(text, { apiKeyOverride = null } = {}) {
    if (!text || !text.trim()) {
      return new Array(this.outputDimensionality).fill(0);
    }
    const key = (apiKeyOverride || this.apiKey || '').trim();
    if (!key) {
      return this.fallbackEmbedding(text, this.outputDimensionality);
    }

    const url = `https://generativelanguage.googleapis.com/v1beta/models/${this.modelName}:embedContent?key=${encodeURIComponent(key)}`;
    const payload = {
      model: `models/${this.modelName}`,
      content: { parts: [{ text: text.slice(0, 8000) }] },
      taskType: 'RETRIEVAL_QUERY',
      outputDimensionality: this.outputDimensionality
    };

    const data = await this._fetchWithRetry(url, payload);
    const values = data?.embedding?.values;
    if (!Array.isArray(values) || values.length === 0) {
      throw new Error('Gemini embedContent returned empty vector');
    }
    return l2Normalize(values);
  }

  async embedDocuments(texts, { apiKeyOverride = null } = {}) {
    if (!Array.isArray(texts) || texts.length === 0) return [];
    const key = (apiKeyOverride || this.apiKey || '').trim();
    if (!key) {
      return texts.map(t => this.fallbackEmbedding(t, this.outputDimensionality));
    }

    const results = [];
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${this.modelName}:batchEmbedContents?key=${encodeURIComponent(key)}`;

    for (let i = 0; i < texts.length; i += this.batchSize) {
      const batch = texts.slice(i, i + this.batchSize);
      const payload = {
        requests: batch.map(t => ({
          model: `models/${this.modelName}`,
          content: { parts: [{ text: (t || '').slice(0, 8000) }] },
          taskType: 'RETRIEVAL_DOCUMENT',
          outputDimensionality: this.outputDimensionality
        }))
      };

      const data = await this._fetchWithRetry(url, payload);
      if (!Array.isArray(data?.embeddings) || data.embeddings.length !== batch.length) {
        throw new Error('Gemini batchEmbedContents returned mismatched embedding count');
      }
      for (const item of data.embeddings) {
        results.push(l2Normalize(item.values));
      }
    }

    if (results.length > 0) {
      logger.info({ model: this.modelName, embeddingDim: results[0].length, count: results.length }, 'Generated document embeddings');
    }
    return results;
  }

  /**
   * Deterministic unit-test / offline-unit-test projection only (never used in eval or live API without key).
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
    return l2Normalize(vec);
  }
}
