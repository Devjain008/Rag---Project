import React, { useEffect, useState } from 'react';
import htm from 'htm';
import { api } from '../lib/api.js';

const html = htm.bind(React.createElement);

export function EvaluationView({ onInspectTrace }) {
  const [evalData, setEvalData] = useState(null);
  const [benchData, setBenchData] = useState(null);
  const [failureFilter, setFailureFilter] = useState('all');

  useEffect(() => {
    api.getEvalResults().then(r => { if (r?.available) setEvalData(r.results); }).catch(() => {});
    api.getBenchmarksResults().then(r => { if (r?.available) setBenchData(r.results); }).catch(() => {});
  }, []);

  const breakdown = evalData?.failureBreakdown || {};
  const failures = (evalData?.failures || []).filter(f =>
    failureFilter === 'all' ? true : f.failureType === failureFilter
  );
  const maxFailCount = Math.max(1, ...Object.values(breakdown));

  return html`
    <div>
      <div class="page-header">
        <h1 class="page-title">Evaluation & Failure Analysis</h1>
        <p class="page-subtitle">Retrieval, RAGAS generation quality, failure taxonomy, cache performance, and HNSW scaling benchmarks.</p>
      </div>

      ${!evalData ? html`
        <div class="panel">
          <p style=${{ color: 'var(--text-secondary)' }}>No evaluation results found. Run <code>npm run eval</code> in <code>server/</code>.</p>
        </div>
      ` : html`
        <div>
          <div class="panel" style=${{ marginBottom: '16px', overflowX: 'auto' }}>
            <div style=${{ fontWeight: 600, marginBottom: '6px' }}>Retrieval & Generation Quality (${evalData.datasetSize} questions on ${evalData.document})</div>
            <table class="data-table">
              <thead>
                <tr>
                  <th>Mode</th>
                  <th>Hit@1</th>
                  <th>Hit@3</th>
                  <th>Hit@5</th>
                  <th>MRR</th>
                  <th>nDCG@5</th>
                  <th>Ctx Prec</th>
                  <th>Ctx Rec</th>
                  <th>Faithful</th>
                  <th>Relevancy</th>
                  <th>Refusal</th>
                  <th>p50 / p95 ms</th>
                </tr>
              </thead>
              <tbody>
                ${Object.entries(evalData.modes || {}).map(([mode, m]) => html`
                  <tr key=${mode}>
                    <td style=${{ textTransform: 'capitalize', fontWeight: 600 }}>${mode}</td>
                    <td>${(m.hitAt1 * 100).toFixed(0)}%</td>
                    <td>${(m.hitAt3 * 100).toFixed(0)}%</td>
                    <td>${(m.hitAt5 * 100).toFixed(0)}%</td>
                    <td>${m.mrr.toFixed(3)}</td>
                    <td>${m.ndcgAt5.toFixed(3)}</td>
                    <td>${((m.contextPrecision ?? 0) * 100).toFixed(0)}%</td>
                    <td>${((m.contextRecall ?? 0) * 100).toFixed(0)}%</td>
                    <td>${((m.faithfulness ?? 0) * 100).toFixed(0)}%</td>
                    <td>${((m.answerRelevancy ?? 0) * 100).toFixed(0)}%</td>
                    <td>${(m.refusalAccuracy * 100).toFixed(0)}%</td>
                    <td>${m.p50LatencyMs} / ${m.p95LatencyMs}</td>
                  </tr>
                `)}
              </tbody>
            </table>
          </div>

          <div class="panel" style=${{ marginBottom: '16px' }}>
            <div style=${{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px', marginBottom: '12px' }}>
              <div style=${{ fontWeight: 600 }}>Failure Analysis (${(evalData.failures || []).length} total across modes)</div>
              <select class="input-control" style=${{ width: 'auto', padding: '5px 10px' }} value=${failureFilter} onChange=${e => setFailureFilter(e.target.value)}>
                <option value="all">All failure types</option>
                <option value="retrieval_miss">retrieval_miss</option>
                <option value="ranked_too_low">ranked_too_low</option>
                <option value="generation_unfaithful">generation_unfaithful</option>
                <option value="wrongly_refused">wrongly_refused</option>
                <option value="wrongly_answered">wrongly_answered</option>
              </select>
            </div>

            <div style=${{ marginBottom: '14px' }}>
              ${Object.entries(breakdown).map(([type, count]) => html`
                <div key=${type} style=${{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '6px', fontSize: '13px' }}>
                  <span style=${{ width: '165px' }}>${type}</span>
                  <div style=${{ flex: 1, height: '8px', background: 'var(--bg-elevated)', borderRadius: '4px', overflow: 'hidden' }}>
                    <div style=${{ width: `${(count / maxFailCount) * 100}%`, height: '100%', background: 'var(--status-warn)' }} />
                  </div>
                  <span style=${{ width: '28px', textAlign: 'right' }}>${count}</span>
                </div>
              `)}
            </div>

            ${failures.length > 0 && html`
              <div style=${{ overflowX: 'auto' }}>
                <table class="data-table">
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th>Mode</th>
                      <th>Type</th>
                      <th>Question</th>
                      <th>Gold Page</th>
                      <th>Retrieved Pages</th>
                    </tr>
                  </thead>
                  <tbody>
                    ${failures.map((f, idx) => html`
                      <tr key=${`${f.id}-${f.mode}-${idx}`}>
                        <td>${f.id}</td>
                        <td>${f.mode}</td>
                        <td><span class="step-tag">${f.failureType}</span></td>
                        <td>${f.question}</td>
                        <td>${f.goldPage ?? 'Out-of-scope'}</td>
                        <td>${(f.retrievedPages || []).join(', ') || '-'}</td>
                      </tr>
                    `)}
                  </tbody>
                </table>
              </div>
            `}
          </div>
        </div>
      `}

      ${benchData && html`
        <div class="panel">
          <div style=${{ fontWeight: 600, marginBottom: '10px' }}>Performance & Scalability Benchmarks</div>

          ${benchData.cacheBenchmark && html`
            <div style=${{ marginBottom: '16px' }}>
              <div style=${{ fontSize: '14px', fontWeight: 500, marginBottom: '6px' }}>
                50-Query Cache Benchmark (${benchData.cacheBenchmark.cacheHits}/50 cache hits)
              </div>
              <table class="data-table">
                <thead>
                  <tr>
                    <th>Run</th>
                    <th>p50 (ms)</th>
                    <th>p95 (ms)</th>
                    <th>Throughput (QPS)</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>Without Cache</td>
                    <td>${benchData.cacheBenchmark.withoutCache.p50Ms}</td>
                    <td>${benchData.cacheBenchmark.withoutCache.p95Ms}</td>
                    <td>${benchData.cacheBenchmark.withoutCache.throughputQps}</td>
                  </tr>
                  <tr>
                    <td>With LRU Cache</td>
                    <td>${benchData.cacheBenchmark.withCache.p50Ms}</td>
                    <td>${benchData.cacheBenchmark.withCache.p95Ms}</td>
                    <td>${benchData.cacheBenchmark.withCache.throughputQps}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          `}

          ${Array.isArray(benchData.scalingBenchmark) && html`
            <div>
              <div style=${{ fontSize: '14px', fontWeight: 500, marginBottom: '6px' }}>
                Brute-Force Cosine vs HNSW (1k, 10k, 100k vectors)
              </div>
              <table class="data-table">
                <thead>
                  <tr>
                    <th>Vectors</th>
                    <th>Brute-Force Avg (ms)</th>
                    <th>HNSW Avg (ms)</th>
                    <th>HNSW Recall@10</th>
                    <th>HNSW Build (ms)</th>
                  </tr>
                </thead>
                <tbody>
                  ${benchData.scalingBenchmark.map(row => html`
                    <tr key=${row.vectorCount}>
                      <td>${row.vectorCount.toLocaleString()}</td>
                      <td>${row.bruteForceAvgMs}</td>
                      <td>${row.hnswAvgMs}</td>
                      <td>${(row.hnswRecallAt10 * 100).toFixed(1)}%</td>
                      <td>${row.hnswBuildMs}</td>
                    </tr>
                  `)}
                </tbody>
              </table>
            </div>
          `}
        </div>
      `}
    </div>
  `;
}
