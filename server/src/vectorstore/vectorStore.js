import { DocumentModel } from '../models/Document.js';
import { ChunkModel } from '../models/Chunk.js';
import { BM25Index } from './bm25.js';

export function cosineSimilarity(vecA, vecB) {
  if (!vecA || !vecB || vecA.length !== vecB.length || vecA.length === 0) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < vecA.length; i++) {
    dot += vecA[i] * vecB[i];
    normA += vecA[i] * vecA[i];
    normB += vecB[i] * vecB[i];
  }
  const denominator = Math.sqrt(normA) * Math.sqrt(normB);
  return denominator > 0 ? dot / denominator : 0;
}

export function minMaxNormalize(values) {
  if (!values || values.length === 0) return [];
  const min = Math.min(...values);
  const max = Math.max(...values);
  if (max === min) return values.map(v => (v > 0 ? 1 : 0));
  return values.map(v => (v - min) / (max - min));
}

export function reciprocalRankFusion(semanticRanked, bm25Ranked, k = 60) {
  const semRankMap = new Map();
  const bm25RankMap = new Map();
  semanticRanked.forEach((item, idx) => semRankMap.set(item.chunkId, idx + 1));
  bm25Ranked.forEach((item, idx) => bm25RankMap.set(item.chunkId, idx + 1));

  const allIds = new Set([...semRankMap.keys(), ...bm25RankMap.keys()]);
  const fused = new Map();

  for (const id of allIds) {
    const rSem = semRankMap.get(id);
    const rBm25 = bm25RankMap.get(id);
    const score = (rSem ? 1 / (k + rSem) : 0) + (rBm25 ? 1 / (k + rBm25) : 0);
    fused.set(id, {
      rrfScore: Number(score.toFixed(6)),
      fusedScore: Number(score.toFixed(6))
    });
  }
  return fused;
}

export function weightedFusion(candidates, alpha = 0.5) {
  const semNorm = minMaxNormalize(candidates.map(c => c.semanticScore));
  const bm25Norm = minMaxNormalize(candidates.map(c => c.bm25Score));
  const fused = new Map();
  candidates.forEach((c, i) => {
    const score = alpha * semNorm[i] + (1 - alpha) * bm25Norm[i];
    fused.set(c.chunkId, {
      rrfScore: 0,
      fusedScore: Number(score.toFixed(4))
    });
  });
  return fused;
}

function matchesMetadataFilter(rec, filter = {}) {
  if (!filter) return true;
  if (filter.ownerId && (rec.ownerId || 'default') !== filter.ownerId) {
    return false;
  }
  if (Array.isArray(filter.documentIds) && filter.documentIds.length > 0) {
    if (!filter.documentIds.includes(rec.documentId)) return false;
  }
  const page = Number(rec.page || rec.metadata?.page || 1);
  if (filter.pageMin != null && page < Number(filter.pageMin)) return false;
  if (filter.pageMax != null && page > Number(filter.pageMax)) return false;
  if (Array.isArray(filter.fileTypes) && filter.fileTypes.length > 0) {
    const ft = (rec.type || rec.metadata?.docType || rec.metadata?.sourceType || 'text').toLowerCase();
    if (!filter.fileTypes.includes(ft)) return false;
  }
  return true;
}

class InMemoryVectorStore {
  constructor() {
    this.chunks = new Map();
    this.bm25 = new BM25Index();
    this.docsVersion = 1;
  }

  async initFromDatabase() {
    const docs = await DocumentModel.find({}).lean();
    const chunks = await ChunkModel.findByQuery({});
    const docById = new Map(docs.map(d => [d.documentId, d]));

    this.chunks.clear();
    this.bm25.clear();

    const records = chunks.map(c => {
      const parent = docById.get(c.documentId);
      const file = c.filename || parent?.filename || 'Document';
      const page = c.page || c.metadata?.page || 1;
      const type = c.type || parent?.documentType || 'text';
      return {
        chunkId: c.chunkId,
        chunkIndex: c.chunkIndex,
        documentId: c.documentId,
        ownerId: c.ownerId || parent?.ownerId || 'default',
        file,
        page,
        section: c.section || `Page ${page}`,
        type,
        text: c.content,
        embedding: c.embedding,
        embeddingModel: c.embeddingModel || parent?.embeddingModel || 'gemini-embedding-001',
        embeddingDim: c.embeddingDim || parent?.embeddingDim || (c.embedding?.length || 768),
        metadata: {
          ...(c.metadata || {}),
          documentId: c.documentId,
          filename: file,
          source: file,
          page,
          type
        }
      };
    });

    if (records.length > 0) {
      this.add(records);
    }
    return { documentsLoaded: docs.length, chunksLoaded: this.chunks.size };
  }

  add(chunks = []) {
    for (const chunk of chunks) {
      this.chunks.set(chunk.chunkId, chunk);
      this.bm25.addChunk({
        chunkId: chunk.chunkId,
        documentId: chunk.documentId,
        content: chunk.text || chunk.content
      });
    }
    this.docsVersion++;
  }

  delete(docId) {
    return this.removeDocument(docId);
  }

  indexDocument(doc, chunksList = null) {
    const list = chunksList || doc?.chunks || [];
    if (!doc || list.length === 0) return;
    const records = list.map(chunk => {
      const page = chunk.page || chunk.metadata?.page || 1;
      const section = chunk.section || chunk.metadata?.section || `Page ${page}`;
      const type = chunk.type || doc.documentType || 'text';
      return {
        chunkId: chunk.chunkId,
        chunkIndex: chunk.chunkIndex,
        documentId: doc.documentId,
        ownerId: doc.ownerId || chunk.ownerId || 'default',
        file: doc.filename,
        page,
        section,
        type,
        text: chunk.content,
        embedding: chunk.embedding,
        embeddingModel: doc.embeddingModel || chunk.embeddingModel || 'gemini-embedding-001',
        embeddingDim: doc.embeddingDim || chunk.embeddingDim || (chunk.embedding?.length || 768),
        metadata: {
          ...(chunk.metadata || {}),
          documentId: doc.documentId,
          filename: doc.filename,
          source: doc.filename,
          page,
          section,
          type
        }
      };
    });
    this.add(records);
  }

  removeDocument(documentId) {
    let removedChunks = 0;
    for (const [chunkId, rec] of this.chunks.entries()) {
      if (rec.documentId === documentId) {
        this.chunks.delete(chunkId);
        removedChunks++;
      }
    }
    this.bm25.removeDocument(documentId);
    if (removedChunks > 0) this.docsVersion++;
    return removedChunks;
  }

  async search({
    queryEmbedding = null,
    queryText = '',
    mode = 'hybrid',
    fusionMethod = 'rrf',
    alpha = 0.5,
    topK = 4,
    ownerId = null,
    documentIds = null,
    pageMin = null,
    pageMax = null,
    fileTypes = null
  } = {}) {
    if (this.chunks.size === 0) {
      await this.initFromDatabase();
    }

    const filter = { ownerId, documentIds, pageMin, pageMax, fileTypes };

    const pool = [];
    const allowedIds = new Set();
    for (const rec of this.chunks.values()) {
      if (!matchesMetadataFilter(rec, filter)) continue;
      pool.push(rec);
      allowedIds.add(rec.chunkId);
    }

    if (pool.length === 0) return [];

    // 1. Exact cosine similarity over pre-filtered pool
    const semanticRanked = [];
    const semanticMap = new Map();

    for (const rec of pool) {
      const sim = queryEmbedding ? Math.max(0, cosineSimilarity(queryEmbedding, rec.embedding)) : 0;
      const semScore = Number(sim.toFixed(4));
      semanticMap.set(rec.chunkId, semScore);
      semanticRanked.push({ chunkId: rec.chunkId, semanticScore: semScore });
    }
    semanticRanked.sort((a, b) => b.semanticScore - a.semanticScore);

    // 2. BM25 keyword scoring restricted to pre-filtered pool
    const { scores: bm25AllMap, ranked: bm25AllRanked } = this.bm25.scoreQuery(queryText, {
      documentIds: Array.isArray(documentIds) && documentIds.length > 0 ? documentIds : null
    });
    const bm25Ranked = bm25AllRanked.filter(r => allowedIds.has(r.chunkId));
    const maxBm25 = bm25Ranked.length > 0 ? bm25Ranked[0].bm25Score : 0;

    let candidates = pool.map(rec => {
      const semScore = semanticMap.get(rec.chunkId) || 0;
      const bm25Entry = bm25AllMap.get(rec.chunkId) || { bm25Score: 0, matchedKeywords: [] };
      const bm25Norm = maxBm25 > 0 ? Number((bm25Entry.bm25Score / maxBm25).toFixed(4)) : 0;

      return {
        chunkId: rec.chunkId,
        chunkIndex: rec.chunkIndex,
        documentId: rec.documentId,
        ownerId: rec.ownerId,
        file: rec.file,
        page: rec.page,
        section: rec.section,
        type: rec.type,
        text: rec.text,
        content: rec.text,
        semanticScore: semScore,
        bm25Score: bm25Norm,
        rawBm25Score: bm25Entry.bm25Score,
        matchedKeywords: bm25Entry.matchedKeywords,
        metadata: rec.metadata
      };
    });

    if (mode === 'semantic') {
      candidates.forEach(c => { c.fusedScore = c.semanticScore; });
    } else if (mode === 'keyword') {
      candidates.forEach(c => { c.fusedScore = c.bm25Score; });
      candidates = candidates.filter(c => c.bm25Score > 0);
    } else if (fusionMethod === 'weighted') {
      const fusedMap = weightedFusion(candidates, alpha);
      candidates.forEach(c => { c.fusedScore = fusedMap.get(c.chunkId)?.fusedScore ?? 0; });
    } else {
      const fusedMap = reciprocalRankFusion(semanticRanked, bm25Ranked, 60);
      candidates.forEach(c => { c.fusedScore = fusedMap.get(c.chunkId)?.fusedScore ?? 0; });
    }

    candidates.sort((a, b) => b.fusedScore - a.fusedScore);

    return candidates.slice(0, topK).map((c, idx) => ({
      ...c,
      rank: idx + 1,
      similarity: c.fusedScore,
      confidence: c.fusedScore >= 0.7 ? 'high' : c.fusedScore >= 0.4 ? 'medium' : 'low'
    }));
  }
}

export const vectorStore = new InMemoryVectorStore();
export { InMemoryVectorStore as VectorStore };
