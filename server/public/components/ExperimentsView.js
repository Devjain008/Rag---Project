import React, { useEffect, useState } from 'react';
import htm from 'htm';
import { api } from '../lib/api.js';

const html = htm.bind(React.createElement);

export function ExperimentsView({ notify }) {
  const [data, setData] = useState(null);
  const [applying, setApplying] = useState(false);

  useEffect(() => {
    api.getExperimentsResults().then(res => {
      if (res?.available) setData(res.results);
    }).catch(() => {});
  }, []);

  async function applyWinner() {
    if (!data?.winner?.config) return;
    setApplying(true);
    try {
      await api.applyExperimentConfig(data.winner.config);
      notify(`Applied "${data.winner.name}" as default retrieval config.`, 'success');
    } catch (err) {
      notify(err.message, 'error');
    } finally {
      setApplying(false);
    }
  }

  return html`
    <div>
      <div class="page-header">
        <h1 class="page-title">Experiments & Ablation</h1>
        <p class="page-subtitle">One-factor-at-a-time ablation across chunk size, overlap, topK, retrieval mode, reranking, and multi-query.</p>
      </div>

      ${!data ? html`
        <div class="panel">
          <p style=${{ color: 'var(--text-secondary)' }}>No experiment results found yet. Run <code>npm run experiments</code> in <code>server/</code>.</p>
        </div>
      ` : html`
        <div>
          <div class="panel" style=${{ marginBottom: '16px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
            <div style=${{ flex: 1, minWidth: '240px' }}>
              <div style=${{ fontWeight: 600, marginBottom: '4px' }}>Best config and why</div>
              <p style=${{ color: 'var(--text-secondary)', fontSize: '14px' }}>${data.recommendation}</p>
            </div>
            <button type="button" class="btn-primary" onClick=${applyWinner} disabled=${applying}>
              ${applying ? 'Applying...' : 'Set as default config'}
            </button>
          </div>

          <div class="panel" style=${{ marginBottom: '16px', overflowX: 'auto' }}>
            <div style=${{ fontWeight: 600, marginBottom: '10px' }}>Ablation comparison (${data.inScopeQuestions} questions)</div>
            <table class="data-table">
              <thead>
                <tr>
                  <th>Config</th>
                  <th>Hit@3</th>
                  <th>MRR</th>
                  <th>Delta MRR</th>
                  <th>Recall@k</th>
                  <th>Faithful</th>
                  <th>Relevancy</th>
                  <th>Avg / p95 ms</th>
                  <th>Tokens</th>
                </tr>
              </thead>
              <tbody>
                ${(data.runs || []).map(r => html`
                  <tr key=${r.name}>
                    <td style=${{ fontWeight: r.name === data.winner?.name ? 600 : 400 }}>${r.name}</td>
                    <td>${(r.hitAt3 * 100).toFixed(1)}%</td>
                    <td>${r.mrr.toFixed(3)}</td>
                    <td style=${{ color: r.deltaMrr > 0 ? 'var(--status-ok)' : r.deltaMrr < 0 ? 'var(--status-err)' : 'var(--text-secondary)' }}>
                      ${r.deltaMrr >= 0 ? `+${r.deltaMrr}` : r.deltaMrr}
                    </td>
                    <td>${(r.recallAtK * 100).toFixed(1)}%</td>
                    <td>${(r.faithfulness * 100).toFixed(0)}%</td>
                    <td>${(r.answerRelevancy * 100).toFixed(0)}%</td>
                    <td>${r.avgLatencyMs} / ${r.p95LatencyMs}</td>
                    <td>${r.avgTokensPerAnswer}</td>
                  </tr>
                `)}
              </tbody>
            </table>
          </div>

          <div class="panel">
            <div style=${{ fontWeight: 600, marginBottom: '12px' }}>MRR across configurations</div>
            ${(data.runs || []).map(r => html`
              <div key=${r.name} style=${{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '8px', fontSize: '13px' }}>
                <span style=${{ width: '210px', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }} title=${r.name}>${r.name}</span>
                <div style=${{ flex: 1, height: '10px', background: 'var(--bg-elevated)', borderRadius: '4px', overflow: 'hidden' }}>
                  <div style=${{ width: `${r.mrr * 100}%`, height: '100%', background: r.name === data.winner?.name ? 'var(--status-ok)' : 'var(--accent)' }} />
                </div>
                <span style=${{ width: '48px', textAlign: 'right' }}>${r.mrr.toFixed(3)}</span>
              </div>
            `)}
          </div>
        </div>
      `}
    </div>
  `;
}
