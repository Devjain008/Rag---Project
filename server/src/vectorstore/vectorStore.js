/**
 * ============================================================================
 * RAG Vector Storage: Vector Store with Similarity Search
 * ============================================================================
 * Concepts (LangChain & Vector DB standard):
 * - Vector Database / Store: Stores text chunks, their embeddings, and metadata.
 * - Similarity Search: Computes mathematical distance (Cosine Similarity) between
 *   user query embedding and all stored chunk embeddings.
 * - Hybrid Retrieval: Combines dense vector similarity with sparse lexical keyword
 *   overlap to catch both exact keyword matches and semantic paraphrases.
 * ============================================================================
 */
import { DocumentModel } from '../models/Document.js';

export class VectorStore {
  /**
   * Compute Cosine Similarity between two numeric vectors
   * Formula: (A · B) / (||A|| * ||B||)
   * Result: 1.0 (identical direction) to -1.0 (opposite direction)
   */
  static cosineSimilarity(vecA, vecB) {
    if (!vecA || !vecB || vecA.length !== vecB.length) return 0;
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

  /**
   * Search vector store for top-K most similar chunks to a query vector
   * @param {number[]} queryEmbedding - Vector embedding of the query string
   * @param {string} queryText - Original query string for hybrid lexical boost
   * @param {Object} [options]
   * @param {number} [options.topK=4] - Number of candidate chunks to return
   * @param {string} [options.documentId=null] - Optional document filter
   * @returns {Promise<Array<{ chunkId: string, content: string, similarity: number, metadata: Object }>>}
   */
  static async similaritySearchWithScore(queryEmbedding, queryText, { topK = 4, documentId = null } = {}) {
    const filter = documentId ? { documentId } : {};
    const docs = await DocumentModel.find(filter);

    const scoredChunks = [];
    const queryTokens = new Set(
      (queryText || '').toLowerCase().match(/\b[a-z0-9_\-]{3,}\b/g) || []
    );

    for (const doc of docs) {
      for (const chunk of (doc.chunks || [])) {
        // 1. Calculate dense vector cosine similarity
        const denseSim = this.cosineSimilarity(queryEmbedding, chunk.embedding);

        // 2. Calculate sparse lexical keyword overlap boost
        let lexicalBoost = 0;
        if (queryTokens.size > 0 && chunk.content) {
          const chunkTokens = new Set(
            chunk.content.toLowerCase().match(/\b[a-z0-9_\-]{3,}\b/g) || []
          );
          let matched = 0;
          for (const token of queryTokens) {
            if (chunkTokens.has(token)) matched++;
          }
          lexicalBoost = (matched / queryTokens.size) * 0.08;
        }

        const compositeScore = Math.min(1.0, denseSim + lexicalBoost);

        scoredChunks.push({
          chunkId: chunk.chunkId,
          chunkIndex: chunk.chunkIndex,
          content: chunk.content,
          similarity: Number(compositeScore.toFixed(4)),
          rawSimilarity: Number(denseSim.toFixed(4)),
          metadata: {
            ...(chunk.metadata || {}),
            documentId: doc.documentId,
            filename: doc.filename,
            source: doc.filename
          }
        });
      }
    }

    // Sort descending by similarity score
    scoredChunks.sort((a, b) => b.similarity - a.similarity);
    return scoredChunks.slice(0, topK);
  }
}
