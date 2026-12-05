import { describe, it, expect } from 'vitest';
import {
  estimateTokens,
  calculateEstimatedCost,
  computeLexicalGroundedness
} from '../src/rag/metrics.js';
import {
  computeHitAtK,
  computeReciprocalRank,
  computeNDCGAtK,
  computePercentile
} from '../eval/metricsMath.js';

describe('Metrics & Evaluation Math', () => {
  it('estimates tokens and calculates Gemini cost', () => {
    expect(estimateTokens('abcd1234')).toBe(2);
    expect(calculateEstimatedCost('gemini-2.5-flash', 1000, 500)).toBeGreaterThan(0);
  });

  it('computes lexical groundedness between answer and context', () => {
    const score = computeLexicalGroundedness('Transformer architecture uses self-attention.', [
      { text: 'The Transformer architecture uses self-attention mechanisms.' }
    ]);
    expect(score).toBeGreaterThan(0.75);
    expect(computeLexicalGroundedness('Unrelated marsupial kangaroo.', [
      { text: 'The Transformer architecture uses self-attention mechanisms.' }
    ])).toBe(0);
  });

  it('computes Hit@k, MRR, and bounded nDCG@k <= 1.0', () => {
    const retrieved = [
      { file: 'doc.pdf', page: 2 },
      { file: 'doc.pdf', page: 5 },
      { file: 'doc.pdf', page: 5 }
    ];
    expect(computeHitAtK(retrieved, 'doc.pdf', 5, 1)).toBe(0);
    expect(computeHitAtK(retrieved, 'doc.pdf', 5, 3)).toBe(1);
    expect(computeReciprocalRank(retrieved, 'doc.pdf', 5)).toBe(0.5);
    const ndcg = computeNDCGAtK(retrieved, 'doc.pdf', 5, 5);
    expect(ndcg).toBeGreaterThan(0);
    expect(ndcg).toBeLessThanOrEqual(1);
  });

  it('computes percentiles accurately', () => {
    expect(computePercentile([10, 20, 30, 40, 50], 95)).toBe(50);
    expect(computePercentile([10, 20, 30, 40, 50], 50)).toBe(30);
  });
});
