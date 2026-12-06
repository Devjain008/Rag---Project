import React from 'react';
import htm from 'htm';
import { X } from 'lucide-react';

const html = htm.bind(React.createElement);

export function TraceDrawer({ trace, onClose }) {
  if (!trace) return null;

  const t = trace.timings || {};
  const stages = [
    ['Rewrite', t.rewrite],
    ['Embed', t.embedQuery],
    ['Retrieve', t.retrieve],
    ['Rerank', t.rerank],
    ['Grade', t.grade],
    ['Generate', t.generate],
    ['Guardrail', t.guardrail],
    ['Total', t.total]
  ].filter(([, v]) => v != null);

  return html`
    <div class="drawer-backdrop" onClick=${onClose}>
      <div class="drawer" style=${{ width: '540px' }} role="dialog" aria-label="Request trace" onClick=${e => e.stopPropagation()}>
        <div style=${{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
          <h2 style=${{ fontSize: '16px', fontWeight: 600 }}>Request trace · ${trace.traceId}</h2>
          <button type="button" class="btn-icon" onClick=${onClose} aria-label="Close trace drawer">
            <${X} size=${16} strokeWidth=${1.75} />
          </button>
        </div>

        <div style=${{ fontSize: '14px', color: 'var(--text-secondary)', marginBottom: '12px' }}>
          <div><strong>Question:</strong> ${trace.question}</div>
          ${trace.rewrittenQuery && trace.rewrittenQuery !== trace.question && html`
            <div><strong>Rewritten:</strong> ${trace.rewrittenQuery}</div>
          `}
          <div><strong>Mode:</strong> ${trace.mode} ${trace.cached ? `(Cached, saved ${trace.latencySavedMs}ms)` : ''}</div>
        </div>

        <div class="panel" style=${{ padding: '12px', marginBottom: '12px' }}>
          <div style=${{ fontWeight: 600, fontSize: '12px', marginBottom: '8px', color: 'var(--text-secondary)' }}>STAGE TIMINGS (ms)</div>
          <div style=${{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
            ${stages.map(([label, ms]) => html`
              <span key=${label} class="step-tag">${label}: ${ms}ms</span>
            `)}
          </div>
        </div>

        ${trace.guardrail && html`
          <div class="panel" style=${{ padding: '12px', marginBottom: '12px' }}>
            <div style=${{ fontWeight: 600, fontSize: '12px', marginBottom: '6px', color: 'var(--text-secondary)' }}>GUARDRAIL & QUALITY</div>
            <div style=${{ fontSize: '14px' }}>
              Refused: <strong>${trace.guardrail.refused ? 'Yes' : 'No'}</strong> ·
              Faithfulness: <strong>${((trace.guardrail.faithfulness ?? 0) * 100).toFixed(0)}%</strong>
              ${trace.guardrail.answerRelevancy != null ? ` · Relevancy: ${(trace.guardrail.answerRelevancy * 100).toFixed(0)}%` : ''}
            </div>
            ${trace.guardrail.reason && html`<div style=${{ fontSize: '12px', color: 'var(--text-secondary)', marginTop: '4px' }}>${trace.guardrail.reason}</div>`}
          </div>
        `}

        ${Array.isArray(trace.retrievedChunks) && trace.retrievedChunks.length > 0 && html`
          <div class="panel" style=${{ padding: '12px', marginBottom: '12px', overflowX: 'auto' }}>
            <div style=${{ fontWeight: 600, fontSize: '12px', marginBottom: '6px', color: 'var(--text-secondary)' }}>RETRIEVED CHUNKS</div>
            <table class="data-table">
              <thead>
                <tr>
                  <th>Source</th>
                  <th>Sem</th>
                  <th>BM25</th>
                  <th>Fused</th>
                  <th>Rerank</th>
                  <th>Used</th>
                </tr>
              </thead>
              <tbody>
                ${trace.retrievedChunks.map((c, i) => html`
                  <tr key=${c.chunkId || i}>
                    <td>${c.file}, p.${c.page}</td>
                    <td>${((c.semanticScore || 0) * 100).toFixed(0)}%</td>
                    <td>${((c.bm25Score || 0) * 100).toFixed(0)}%</td>
                    <td>${((c.fusedScore || 0) * 100).toFixed(0)}%</td>
                    <td>${c.rerankScore != null ? `${(c.rerankScore * 100).toFixed(0)}%` : '-'}</td>
                    <td>${c.used === false ? 'No' : 'Yes'}</td>
                  </tr>
                `)}
              </tbody>
            </table>
          </div>
        `}

        ${trace.promptTruncated && html`
          <div class="panel" style=${{ padding: '12px' }}>
            <div style=${{ fontWeight: 600, fontSize: '12px', marginBottom: '6px', color: 'var(--text-secondary)' }}>PROMPT SENT (TRUNCATED)</div>
            <pre style=${{ fontSize: '12px', whiteSpace: 'pre-wrap', color: 'var(--text-secondary)', fontFamily: 'var(--font-mono)' }}>${trace.promptTruncated}</pre>
          </div>
        `}
      </div>
    </div>
  `;
}
