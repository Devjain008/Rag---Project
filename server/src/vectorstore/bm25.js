const STOPWORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has', 'he',
  'in', 'is', 'it', 'its', 'of', 'on', 'or', 'that', 'the', 'to', 'was', 'were',
  'will', 'with', 'what', 'when', 'where', 'which', 'who', 'why', 'how', 'does',
  'do', 'did', 'can', 'could', 'would', 'should', 'this', 'these', 'those', 'into'
]);

export function tokenize(text, { removeStopwords = true } = {}) {
  if (!text || typeof text !== 'string') return [];
  const raw = text.toLowerCase().match(/[a-z0-9_]+/g) || [];
  return raw.filter(tok => tok.length >= 2 && (!removeStopwords || !STOPWORDS.has(tok)));
}

export class BM25Index {
  constructor({ k1 = 1.5, b = 0.75 } = {}) {
    this.k1 = k1;
    this.b = b;
    this.docs = new Map(); // chunkId -> { chunkId, documentId, tokens, tf: Map, length }
    this.df = new Map();   // term -> count of chunks containing term
    this.totalLength = 0;
  }

  get size() {
    return this.docs.size;
  }

  get avgdl() {
    return this.docs.size > 0 ? this.totalLength / this.docs.size : 0;
  }

  clear() {
    this.docs.clear();
    this.df.clear();
    this.totalLength = 0;
  }

  addChunk({ chunkId, documentId, content }) {
    if (!chunkId) return;
    if (this.docs.has(chunkId)) {
      this.removeChunk(chunkId);
    }
    const tokens = tokenize(content);
    const tf = new Map();
    for (const t of tokens) {
      tf.set(t, (tf.get(t) || 0) + 1);
    }
    for (const term of tf.keys()) {
      this.df.set(term, (this.df.get(term) || 0) + 1);
    }
    this.docs.set(chunkId, {
      chunkId,
      documentId,
      length: tokens.length,
      tf
    });
    this.totalLength += tokens.length;
  }

  addDocument(doc) {
    if (!doc || !Array.isArray(doc.chunks)) return;
    for (const chunk of doc.chunks) {
      this.addChunk({
        chunkId: chunk.chunkId,
        documentId: doc.documentId,
        content: chunk.content
      });
    }
  }

  removeChunk(chunkId) {
    const existing = this.docs.get(chunkId);
    if (!existing) return;
    for (const term of existing.tf.keys()) {
      const next = (this.df.get(term) || 1) - 1;
      if (next <= 0) this.df.delete(term);
      else this.df.set(term, next);
    }
    this.totalLength -= existing.length;
    this.docs.delete(chunkId);
  }

  removeDocument(documentId) {
    const toRemove = [];
    for (const [chunkId, entry] of this.docs.entries()) {
      if (entry.documentId === documentId) {
        toRemove.push(chunkId);
      }
    }
    for (const chunkId of toRemove) {
      this.removeChunk(chunkId);
    }
    return toRemove.length;
  }

  rebuild(documents = []) {
    this.clear();
    for (const doc of documents) {
      this.addDocument(doc);
    }
  }

  /**
   * Score all indexed chunks (optionally filtered by documentIds) against a query.
   * Returns a Map<chunkId, { bm25Score, matchedKeywords }> and sorted array.
   */
  scoreQuery(query, { documentIds = null } = {}) {
    const queryTokens = Array.from(new Set(tokenize(query)));
    const N = this.docs.size;
    const avgdl = this.avgdl || 1;
    const docFilter = Array.isArray(documentIds) && documentIds.length > 0
      ? new Set(documentIds)
      : null;

    const scores = new Map();
    if (N === 0 || queryTokens.length === 0) {
      return { scores, ranked: [] };
    }

    const ranked = [];

    for (const [chunkId, entry] of this.docs.entries()) {
      if (docFilter && !docFilter.has(entry.documentId)) continue;

      let score = 0;
      const matchedKeywords = [];

      for (const term of queryTokens) {
        const tf = entry.tf.get(term) || 0;
        if (tf === 0) continue;

        matchedKeywords.push(term);
        const df = this.df.get(term) || 0;
        const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
        const numerator = tf * (this.k1 + 1);
        const denominator = tf + this.k1 * (1 - this.b + this.b * (entry.length / avgdl));
        score += idf * (numerator / denominator);
      }

      const rounded = Number(score.toFixed(6));
      const record = { chunkId, bm25Score: rounded, matchedKeywords };
      scores.set(chunkId, record);
      if (rounded > 0) {
        ranked.push(record);
      }
    }

    ranked.sort((a, b) => b.bm25Score - a.bm25Score);
    return { scores, ranked };
  }
}
