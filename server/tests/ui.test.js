import { describe, it, expect } from 'vitest';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { fmtPct, fmtMrr, fmtMs } from '../client/src/formatters.js';
import { CompareTabView, EvalTabView, TracesTabView } from '../client/src/components/AnalyticsTabs.jsx';

describe('UI formatters & AnalyticsTabs components', () => {
  it('formats percentages, MRR, and latencies consistently and returns null for missing values', () => {
    expect(fmtPct(0.9636)).toBe('96.4%');
    expect(fmtPct(null)).toBeNull();
    expect(fmtMrr(0.9636)).toBe('0.964');
    expect(fmtMrr(undefined)).toBeNull();
    expect(fmtMs(42)).toBe('42 ms');
    expect(fmtMs(7.561)).toBe('7.56 ms');
    expect(fmtMs(NaN)).toBeNull();
  });

  it('renders CompareTabView with query input and 3-column comparison cards', () => {
    const html = renderToStaticMarkup(
      React.createElement(CompareTabView, {
        compareQuery: 'What is Raft?',
        setCompareQuery: () => {},
        compareLoading: false,
        onRunCompare: () => {},
        hasDocs: true,
        hasKey: true,
        compareResult: {
          comparisons: {
            semantic: { answer: 'Sem ans', latencyMs: 120, retrievedChunks: [], metrics: { retrieval: { topScore: 0.8 } } },
            keyword: { answer: 'Kw ans', latencyMs: 45, retrievedChunks: [], metrics: { retrieval: { topScore: 2.1 } } },
            hybrid: { answer: 'Hyb ans', latencyMs: 150, retrievedChunks: [], metrics: { retrieval: { topScore: 0.03 } } }
          }
        }
      })
    );
    expect(html).toContain('Compare Retrieval Modes');
    expect(html).toContain('SEMANTIC');
    expect(html).toContain('KEYWORD');
    expect(html).toContain('HYBRID');
    expect(html).toContain('Sem ans');
  });

  it('renders EvalTabView with provider/dim/model badges and "not judged in this run" tooltip', () => {
    const html = renderToStaticMarkup(
      React.createElement(EvalTabView, {
        evalLoading: false,
        evalError: null,
        onRetryEval: () => {},
        failureFilter: 'all',
        setFailureFilter: () => {},
        evalData: {
          available: true,
          results: {
            embeddingProvider: 'gemini-rest',
            embeddingDim: 768,
            model: 'gemini-3.5-flash-lite',
            datasetSize: 124,
            numChunks: 402,
            date: '2026-12-06',
            modeSummaries: {
              semantic: {
                hitAt1: 0.9182,
                hitAt3: 0.9818,
                hitAt3CI: { lower: 0.9545, upper: 1 },
                mrr: 0.9508,
                mrrCI: { lower: 0.9182, upper: 0.978 },
                ndcgAt5: 0.97,
                faithfulness: null,
                refusalAccuracy: 1,
                p95RetrieveMs: 4.08,
                p95E2EMs: null
              }
            },
            failures: []
          }
        }
      })
    );
    expect(html).toContain('768D');
    expect(html).toContain('124 questions');
    expect(html).toContain('not judged in this run');
  });

  it('renders TracesTabView with inline admin token input when unauthenticated', () => {
    const html = renderToStaticMarkup(
      React.createElement(TracesTabView, {
        tracesData: null,
        tracesLoading: false,
        tracesError: null,
        hasAdminToken: false,
        onSaveAdminToken: () => {},
        onRetryTraces: () => {}
      })
    );
    expect(html).toContain('Admin token');
    expect(html).toContain('Admin Token Required');
  });
});
