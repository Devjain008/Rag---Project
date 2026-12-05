import { describe, it, expect } from 'vitest';
import {
  BM25Index,
  reciprocalRankFusion,
  minMaxNormalize,
  weightedFusion,
  mmrRerank
} from '../src/vectorstore/index.js';

describe('BM25Index & Fusion', () => {
  it('ranks matching chunks higher and tracks matchedKeywords', () => {
    const bm25 = new BM25Index();
    bm25.addDocument({
      documentId: 'd1',
      chunks: [
        { chunkId: 'c1', content: 'HNSW graphs achieve logarithmic O(log N) vector search latency.' },
        { chunkId: 'c2', content: 'Supervised learning uses labeled datasets for classification.' }
      ]
    });

    const { ranked } = bm25.scoreQuery('HNSW vector search latency');
    expect(ranked.length).toBe(1);
    expect(ranked[0].chunkId).toBe('c1');
    expect(ranked[0].matchedKeywords).toContain('hnsw');
  });

  it('removes all chunks when removeDocument is called', () => {
    const bm25 = new BM25Index();
    bm25.addDocument({
      documentId: 'd1',
      chunks: [{ chunkId: 'c1', content: 'Transformer self-attention mechanism' }]
    });
    expect(bm25.size).toBe(1);
    bm25.removeDocument('d1');
    expect(bm25.size).toBe(0);
  });

  it('computes Reciprocal Rank Fusion (k=60) ordering correctly', () => {
    const sem = [{ chunkId: 'c1' }, { chunkId: 'c2' }];
    const kw = [{ chunkId: 'c2' }, { chunkId: 'c3' }];
    const fused = reciprocalRankFusion(sem, kw, 60);

    // c2 appears in both rank lists (rank 2 + rank 1) so should beat c1 (rank 1 only)
    expect(fused.get('c2').fusedScore).toBeGreaterThan(fused.get('c1').fusedScore);
    expect(fused.get('c1').fusedScore).toBeGreaterThan(fused.get('c3').fusedScore);
  });

  it('computes min-max normalized weighted fusion', () => {
    const norms = minMaxNormalize([10, 20, 30]);
    expect(norms).toEqual([0, 0.5, 1]);

    const fused = weightedFusion(
      [
        { chunkId: 'a', semanticScore: 0.9, bm25Score: 0.1 },
        { chunkId: 'b', semanticScore: 0.2, bm25Score: 0.8 }
      ],
      0.7
    );
    expect(fused.get('a').fusedScore).toBeGreaterThan(fused.get('b').fusedScore);
  });

  it('reranks candidates with MMR diversity', () => {
    const reranked = mmrRerank(
      [
        { chunkId: '1', fusedScore: 0.95, embedding: [1, 0] },
        { chunkId: '2', fusedScore: 0.94, embedding: [1, 0] }, // duplicate direction
        { chunkId: '3', fusedScore: 0.85, embedding: [0, 1] }  // orthogonal diverse
      ],
      2,
      0.5
    );
    expect(reranked.map(r => r.chunkId)).toEqual(['1', '3']);
  });
});
