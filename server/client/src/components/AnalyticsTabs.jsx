import React, { useState } from 'react';
import {
  BarChart3, FlaskConical, GitCompare, Activity, AlertTriangle, Play, KeyRound, RotateCcw
} from 'lucide-react';
import { fmtPct, fmtMrr, fmtMs } from '../formatters.js';

function NotJudgedCell() {
  return (
    <span title="not judged in this run" aria-label="not judged in this run">
      —
    </span>
  );
}

function LoadingSkeleton({ rows = 3 }) {
  return (
    <div className="card" aria-busy="true" aria-label="Loading data">
      {Array.from({ length: rows }).map((_, i) => (
        <div key={i} className="skeleton" style={{ width: `${90 - i * 15}%`, marginBottom: 8 }} />
      ))}
    </div>
  );
}

export function CompareTabView({
  compareQuery,
  setCompareQuery,
  compareResult,
  compareLoading,
  onRunCompare,
  hasDocs,
  hasKey
}) {
  const disabledReason = !hasKey
    ? 'Add your Gemini key'
    : !hasDocs
      ? 'Upload a document first'
      : '';

  return (
    <div className="content-container">
      <div className="card">
        <h3>Compare Retrieval Modes</h3>
        <p className="muted" style={{ marginBottom: 12 }}>
          Run the same question across Semantic, Keyword (BM25), and Hybrid (RRF) side-by-side.
        </p>
        <form
          onSubmit={e => {
            e.preventDefault();
            onRunCompare();
          }}
          className="composer-row"
        >
          <input
            type="text"
            aria-label="Compare query"
            placeholder="Enter a question to compare across all 3 modes..."
            value={compareQuery}
            onChange={e => setCompareQuery(e.target.value)}
            style={{ flex: 1 }}
          />
          <button
            type="submit"
            className="btn btn-primary"
            disabled={compareLoading || !compareQuery.trim() || Boolean(disabledReason)}
            title={disabledReason || 'Run comparison'}
          >
            <Play size={14} /> {compareLoading ? 'Running...' : 'Run'}
          </button>
        </form>
        {disabledReason && <div className="disabled-hint" style={{ marginTop: 6 }}>{disabledReason}</div>}
      </div>

      {compareLoading ? (
        <LoadingSkeleton rows={4} />
      ) : !compareResult ? (
        <div className="empty-state">
          <GitCompare size={28} />
          <h3>No Comparison Yet</h3>
          <p>Enter a question above and click Run to compare Semantic, Keyword, and Hybrid results.</p>
        </div>
      ) : (
        <div className="compare-grid">
          {['semantic', 'keyword', 'hybrid'].map(m => {
            const res = compareResult.comparisons?.[m];
            const chunks = res?.retrievedChunks || [];
            return (
              <div key={m} className="card">
                <div className="row-between" style={{ marginBottom: 8 }}>
                  <h4 style={{ margin: 0 }}>{m.toUpperCase()}</h4>
                  <span className="badge">{fmtMs(res?.latencyMs ?? 0)}</span>
                </div>
                <div className="badge-row">
                  <span className="badge">{chunks.length} chunks</span>
                  <span className="badge">Top score: {res?.metrics?.retrieval?.topScore ?? 0}</span>
                </div>
                <div className="msg-body" style={{ fontSize: 14, marginBottom: 10 }}>
                  {res?.answer || 'No response'}
                </div>
                {chunks.length > 0 && (
                  <div className="citation-row">
                    {chunks.slice(0, 4).map((c, idx) => (
                      <span key={`${c.chunkId}-${idx}`} className="badge" title={c.text?.slice(0, 140)}>
                        {c.file} p.{c.page} ({Number(c.fusedScore ?? c.similarity ?? 0).toFixed(3)})
                      </span>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

export function EvalTabView({ evalData, evalLoading, evalError, onRetryEval, failureFilter, setFailureFilter }) {
  if (evalLoading) return <div className="content-container"><LoadingSkeleton rows={5} /></div>;
  if (evalError) {
    return (
      <div className="content-container">
        <div className="card row-between">
          <span className="muted">Failed to load evaluation results: {evalError}</span>
          <button className="btn" onClick={onRetryEval}><RotateCcw size={14} /> Retry</button>
        </div>
      </div>
    );
  }
  if (!evalData?.available || !evalData.results) {
    return (
      <div className="content-container">
        <div className="empty-state">
          <BarChart3 size={28} />
          <h3>No results yet</h3>
          <p>
            Evaluation metrics will appear here after running the benchmark.{' '}
            <a
              href="https://github.com/Devjain008/Rag---Project#measured-results"
              target="_blank"
              rel="noreferrer"
            >
              How to generate
            </a>
          </p>
        </div>
      </div>
    );
  }

  const r = evalData.results;
  const modes = Object.entries(r.modeSummaries || {});
  const failures = (r.failures || []).filter(f => failureFilter === 'all' || f.failureType === failureFilter);

  return (
    <div className="content-container">
      <div className="card">
        <h3>Evaluation Overview</h3>
        <div className="badge-row">
          <span className="badge">Provider: {r.embeddingProvider || 'gemini'}</span>
          <span className="badge">Dim: {r.embeddingDim || 768}D</span>
          <span className="badge">Model: {r.model}</span>
          <span className="badge">Dataset: {r.datasetSize} questions</span>
          <span className="badge">Chunks: {r.numChunks}</span>
          <span className="badge">Date: {r.date}</span>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Mode</th>
                <th title="Fraction of queries where gold page is rank 1">Hit@1</th>
                <th title="Fraction of queries where gold page is in top 3, with 95% bootstrap confidence interval (CI)">Hit@3 (95% CI)</th>
                <th title="Mean Reciprocal Rank of the first gold page, with 95% bootstrap CI">MRR (95% CI)</th>
                <th title="Normalized Discounted Cumulative Gain at k=5">nDCG@5</th>
                <th title="LLM-judged claim support against retrieved chunks (0-100%)">Faithfulness</th>
                <th title="Accuracy on out-of-scope refusal queries">Refusal Acc</th>
                <th title="95th percentile retrieval-only latency">Ret p95</th>
                <th title="95th percentile end-to-end generation + judge latency">E2E p95</th>
              </tr>
            </thead>
            <tbody>
              {modes.map(([mode, s]) => (
                <tr key={mode}>
                  <td><strong>{mode}</strong></td>
                  <td>{fmtPct(s.hitAt1)}</td>
                  <td>
                    {fmtPct(s.hitAt3)}
                    {s.hitAt3CI && (
                      <span className="ci-text">[{fmtPct(s.hitAt3CI.lower)}, {fmtPct(s.hitAt3CI.upper)}]</span>
                    )}
                  </td>
                  <td>
                    {fmtMrr(s.mrr)}
                    {s.mrrCI && (
                      <span className="ci-text">[{fmtMrr(s.mrrCI.lower)}, {fmtMrr(s.mrrCI.upper)}]</span>
                    )}
                  </td>
                  <td>{s.ndcgAt5 != null ? fmtMrr(s.ndcgAt5) : <NotJudgedCell />}</td>
                  <td>{s.faithfulness != null ? fmtPct(s.faithfulness) : <NotJudgedCell />}</td>
                  <td>{fmtPct(s.refusalAccuracy)}</td>
                  <td>{fmtMs(s.p95RetrieveMs ?? s.p95LatencyMs)}</td>
                  <td>{s.p95E2EMs != null ? fmtMs(s.p95E2EMs) : <NotJudgedCell />}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card">
        <div className="row-between" style={{ marginBottom: 10 }}>
          <h3 style={{ margin: 0 }}>Failure Analysis ({failures.length})</h3>
          <select
            aria-label="Filter failure types"
            value={failureFilter}
            onChange={e => setFailureFilter(e.target.value)}
          >
            <option value="all">All Failure Types</option>
            {Object.keys(r.failureBreakdown || {}).map(ft => (
              <option key={ft} value={ft}>{ft} ({r.failureBreakdown[ft]})</option>
            ))}
          </select>
        </div>
        {failures.length === 0 ? (
          <p className="muted">No failures recorded for this filter.</p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Mode</th>
                  <th>Type</th>
                  <th>Gold</th>
                  <th>Question</th>
                </tr>
              </thead>
              <tbody>
                {failures.slice(0, 30).map((f, i) => (
                  <tr key={`${f.id}-${f.mode}-${i}`}>
                    <td>{f.id}</td>
                    <td>{f.mode}</td>
                    <td><span className="badge badge-warn">{f.failureType}</span></td>
                    <td>{f.expectedFile} p.{Array.isArray(f.goldPage) ? f.goldPage.join(',') : (f.goldPage ?? 'OOS')}</td>
                    <td>{f.question}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}

export function ExperimentsTabView({ expData, expLoading, expError, onRetryExp }) {
  if (expLoading) return <div className="content-container"><LoadingSkeleton rows={5} /></div>;
  if (expError) {
    return (
      <div className="content-container">
        <div className="card row-between">
          <span className="muted">Failed to load experiments: {expError}</span>
          <button className="btn" onClick={onRetryExp}><RotateCcw size={14} /> Retry</button>
        </div>
      </div>
    );
  }
  if (!expData?.available || !expData.results) {
    return (
      <div className="content-container">
        <div className="empty-state">
          <FlaskConical size={28} />
          <h3>No results yet</h3>
          <p>
            Ablation experiment results will appear here once generated.{' '}
            <a
              href="https://github.com/Devjain008/Rag---Project#measured-results"
              target="_blank"
              rel="noreferrer"
            >
              How to generate
            </a>
          </p>
        </div>
      </div>
    );
  }

  const r = expData.results;
  const runs = r.runs || [];

  return (
    <div className="content-container">
      <div className="card">
        <h3>Ablation Experiments</h3>
        <div className="badge-row">
          <span className="badge">Provider: {r.embeddingProvider || 'gemini'}</span>
          <span className="badge">Dim: {r.embeddingDim || 768}D</span>
          <span className="badge">Questions: {r.inScopeQuestions} in-scope</span>
          <span className="badge">Dataset: {r.datasetSize ?? r.inScopeQuestions}</span>
          <span className="badge">Date: {r.generatedAt?.slice(0, 10) || '—'}</span>
        </div>
        <p className="muted" style={{ marginBottom: 12 }}>{r.recommendation}</p>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Variant</th>
                <th title="Fraction of queries where gold page is in top 3, with 95% CI">Hit@3 (95% CI)</th>
                <th title="Mean Reciprocal Rank with 95% bootstrap CI">MRR (95% CI)</th>
                <th title="MRR difference vs baseline">Delta MRR</th>
                <th title="Whether 95% CI does not overlap baseline">Significance</th>
                <th title="Average retrieval latency">Avg ms</th>
              </tr>
            </thead>
            <tbody>
              {runs.map(run => {
                const isBaseline = run.factor === 'baseline';
                const overlaps = !isBaseline && !run.significantVsBaseline;
                return (
                  <tr key={run.name} className={overlaps ? 'row-overlap' : ''}>
                    <td><strong>{run.name}</strong></td>
                    <td>
                      {fmtPct(run.hitAt3)}
                      {run.hitAt3CI && (
                        <span className="ci-text">[{fmtPct(run.hitAt3CI.lower)}, {fmtPct(run.hitAt3CI.upper)}]</span>
                      )}
                    </td>
                    <td>
                      {fmtMrr(run.mrr)}
                      {run.mrrCI && (
                        <span className="ci-text">[{fmtMrr(run.mrrCI.lower)}, {fmtMrr(run.mrrCI.upper)}]</span>
                      )}
                    </td>
                    <td>{run.deltaMrr >= 0 ? `+${fmtMrr(run.deltaMrr)}` : fmtMrr(run.deltaMrr)}</td>
                    <td>
                      {isBaseline ? (
                        <span className="badge">Baseline</span>
                      ) : run.significantVsBaseline ? (
                        <span className="badge badge-ok">Significant gain</span>
                      ) : (
                        <span className="badge">no significant difference</span>
                      )}
                    </td>
                    <td>{fmtMs(run.avgLatencyMs)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

export function TracesTabView({
  tracesData,
  tracesLoading,
  tracesError,
  adminRequired = true,
  hasAdminToken,
  onSaveAdminToken,
  onRetryTraces
}) {
  const [tokenInput, setTokenInput] = useState('');

  if (adminRequired === false) {
    return (
      <div className="content-container">
        <div className="empty-state">
          <Activity size={28} />
          <h3>Traces disabled</h3>
          <p>Set <code>ADMIN_TOKEN</code> on the server to enable request trace inspection.</p>
        </div>
      </div>
    );
  }

  if (!hasAdminToken || (tracesError && tracesError.toLowerCase().includes('admin'))) {
    return (
      <div className="content-container">
        <div className="card">
          <h3><KeyRound size={16} /> Admin Token Required</h3>
          <p className="muted" style={{ marginBottom: 12 }}>
            Enter your server <code>ADMIN_TOKEN</code> to inspect request traces and stage latencies.
          </p>
          <form
            onSubmit={e => {
              e.preventDefault();
              if (tokenInput.trim()) {
                onSaveAdminToken(tokenInput.trim());
                setTokenInput('');
              }
            }}
            className="composer-row"
          >
            <input
              type="password"
              aria-label="Admin token"
              placeholder="Enter ADMIN_TOKEN..."
              value={tokenInput}
              onChange={e => setTokenInput(e.target.value)}
              style={{ flex: 1 }}
            />
            <button type="submit" className="btn btn-primary" disabled={!tokenInput.trim()}>
              Save
            </button>
          </form>
        </div>
      </div>
    );
  }

  if (tracesLoading) return <div className="content-container"><LoadingSkeleton rows={4} /></div>;
  if (tracesError) {
    return (
      <div className="content-container">
        <div className="card row-between">
          <span className="muted">Failed to load traces: {tracesError}</span>
          <button className="btn" onClick={onRetryTraces}><RotateCcw size={14} /> Retry</button>
        </div>
      </div>
    );
  }

  const { traces = [], timingStats = {} } = tracesData || {};
  return (
    <div className="content-container">
      <div className="card">
        <h3><Activity size={16} /> Stage Latency (p50 / p95)</h3>
        <div className="stats-grid">
          {Object.entries(timingStats).map(([stage, st]) => (
            <div key={stage} className="stat-box">
              <div className="stat-label">{stage}</div>
              <div className="stat-val">{fmtMs(st.p50)} / {fmtMs(st.p95)}</div>
            </div>
          ))}
        </div>
      </div>
      <div className="card">
        <div className="row-between" style={{ marginBottom: 10 }}>
          <h3 style={{ margin: 0 }}>Recent Traces ({traces.length})</h3>
          <button className="btn btn-sm" onClick={onRetryTraces}><RotateCcw size={13} /> Refresh</button>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Trace ID</th>
                <th>Mode</th>
                <th>Status</th>
                <th>Total</th>
                <th>Question</th>
              </tr>
            </thead>
            <tbody>
              {traces.length === 0 ? (
                <tr><td colSpan={5} className="muted">No traces recorded yet.</td></tr>
              ) : traces.map(t => (
                <tr key={t.traceId}>
                  <td><code>{t.traceId}</code></td>
                  <td>{t.mode}</td>
                  <td>
                    {t.degraded && <span className="badge badge-warn"><AlertTriangle size={12} /> Degraded</span>}
                    {t.refused && <span className="badge">Refused</span>}
                    {!t.degraded && !t.refused && <span className="badge badge-ok">OK</span>}
                  </td>
                  <td>{fmtMs(t.totalMs)}</td>
                  <td>{t.question}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
