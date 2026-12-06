import crypto from 'crypto';

export class LRUCache {
  constructor(maxSize = 200) {
    this.maxSize = maxSize;
    this.map = new Map();
  }

  get(key) {
    if (!this.map.has(key)) return undefined;
    const val = this.map.get(key);
    this.map.delete(key);
    this.map.set(key, val);
    return val;
  }

  set(key, val) {
    if (this.map.has(key)) {
      this.map.delete(key);
    } else if (this.map.size >= this.maxSize) {
      const oldestKey = this.map.keys().next().value;
      this.map.delete(oldestKey);
    }
    this.map.set(key, val);
  }

  clear() {
    this.map.clear();
  }

  get size() {
    return this.map.size;
  }
}

export function normalizeQueryText(q) {
  return (q || '').trim().toLowerCase().replace(/\s+/g, ' ');
}

export function buildAnswerCacheKey({ question, config = {}, docsVersion = 0 }) {
  const normalized = normalizeQueryText(question);
  const stableConfig = JSON.stringify({
    mode: config.mode || 'hybrid',
    fusionMethod: config.fusionMethod || 'rrf',
    alpha: config.alpha ?? 0.5,
    topK: config.topK ?? 5,
    rerank: Boolean(config.rerank),
    multiQuery: Boolean(config.multiQuery),
    runJudge: Boolean(config.runJudge),
    faithfulnessThreshold: config.faithfulnessThreshold ?? null,
    model: config.model || null,
    embeddingModel: config.embeddingModel || null,
    ownerId: config.ownerId || 'default',
    style: config.style || 'simple',
    marks: config.marks || 5,
    language: config.language || 'english',
    documentIds: config.documentIds || null,
    pageMin: config.pageMin ?? null,
    pageMax: config.pageMax ?? null,
    fileTypes: config.fileTypes || null
  });
  return crypto
    .createHash('sha256')
    .update(`${normalized}::${stableConfig}::v${docsVersion}`)
    .digest('hex');
}

export const embeddingCache = new LRUCache(500);
export const answerCache = new LRUCache(200);
