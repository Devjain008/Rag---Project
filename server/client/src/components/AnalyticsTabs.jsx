import React from 'react';
import { BarChart3, FlaskConical, GitCompare, Activity, CheckCircle2, AlertTriangle } from 'lucide-react';

export function EvalTabView({ evalData, failureFilter, setFailureFilter }) {
  if (!evalData?.available || !evalData.results) {
    return (
      <div className="empty-state">
        <BarChart3 size={32} />
        <h3>No Evaluation Results Yet</h3>
        <p>Run <code>npm run eval</code> in <code>server/</code> with a valid <code>GEMINI_API_KEY</code>.</p>
      </div>
    );
  }
  const r = evalData.results;
  const modes = Object.entries(r.modeSummaries || {});
  const failures = (r.failures || []).filter(f => failureFilter === 'all' || f.failureType === failureFilter);

  return (
    <div className="panel-stack">
      <div className="card">
        <h3>Evaluation Overview</h3>
        <p className="muted">
          Provider: <b>{r.embeddingProvider}</b> ({r.embeddingModel}, {r.embeddingDim}D) | Model: <b>{r.model}</b> |
          Dataset: <b>{r.datasetSize}</b> questions ({r.numChunks} chunks) | Date: <b>{r.date}</b>
        </p>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Mode</th>
                <th>Hit@1</th>
                <th>Hit@3 (95% CI)</th>
                <th>MRR (95% CI)</th>
                <th>Faithfulness</th>
                <th>Refusal Acc</th>
                <th>Ret p95 (ms)</th>
                <th>E2E p95 (ms)</th>
              </tr>
            </thead>
            <tbody>
              {modes.map(([mode, s]) => (
                <tr key={mode}>
                  <td><strong>{mode}</strong></td>
                  <td>{(s.hitAt1 * 100).toFixed(1)}%</td>
                  <td>{(s.hitAt3 * 100).toFixed(1)}% <span className="ci-text">[{s.hitAt3CI?.lower}, {s.hitAt3CI?.upper}]</span></td>
                  <td>{s.mrr} <span className="ci-text">[{s.mrrCI?.lower}, {s.mrrCI?.upper}]</span></td>
                  <td>{s.faithfulness != null ? `${(s.faithfulness * 100).toFixed(1)}%` : '—'}</td>
                  <td>{(s.refusalAccuracy * 100).toFixed(1)}%</td>
                  <td>{s.p95RetrieveMs ?? s.p95LatencyMs}</td>
                  <td>{s.p95E2EMs ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card">
        <div className="row-between">
          <h3>Failure Analysis ({failures.length})</h3>
          <select value={failureFilter} onChange={e => setFailureFilter(e.target.value)} className="select-sm">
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

export function ExperimentsTabView({ expData, onApplyConfig, applyingConfig }) {
  if (!expData?.available || !expData.results) {
    return (
      <div className="empty-state">
        <FlaskConical size={32} />
        <h3>No Ablation Results Yet</h3>
        <p>Run <code>npm run experiments</code> in <code>server/</code> to generate ablation data.</p>
      </div>
    );
  }
  const r = expData.results;
  const runs = r.runs || [];

  return (
    <div className="panel-stack">
      <div className="card">
        <div className="row-between">
          <div>
            <h3>Ablation Experiments ({r.inScopeQuestions} in-scope questions)</h3>
            <p className="muted">{r.recommendation}</p>
          </div>
          {r.winner?.config && (
            <button
              className="btn btn-primary"
              disabled={applyingConfig}
              onClick={() => onApplyConfig(r.winner.config)}
            >
              <CheckCircle2 size={14} /> {applyingConfig ? 'Applying...' : 'Set Winner as Default'}
            </button>
          )}
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Variant</th>
                <th>Hit@3 (95% CI)</th>
                <th>MRR (95% CI)</th>
                <th>Delta MRR</th>
                <th>Sig. Gain?</th>
                <th>Avg ms</th>
                <th>Tokens</th>
              </tr>
            </thead>
            <tbody>
              {runs.map(run => (
                <tr key={run.name}>
                  <td><strong>{run.name}</strong></td>
                  <td>{run.hitAt3} <span className="ci-text">[{run.hitAt3CI?.lower}, {run.hitAt3CI?.upper}]</span></td>
                  <td>{run.mrr} <span className="ci-text">[{run.mrrCI?.lower}, {run.mrrCI?.upper}]</span></td>
                  <td>{run.deltaMrr >= 0 ? `+${run.deltaMrr}` : run.deltaMrr}</td>
                  <td>{run.significantVsBaseline ? 'Yes' : 'No (CI overlaps)'}</td>
                  <td>{run.avgLatencyMs}</td>
                  <td>{run.avgTokensPerAnswer}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

export function CompareTabView({ compareResult }) {
  if (!compareResult) {
    return (
      <div className="empty-state">
        <GitCompare size={32} />
        <h3>Mode Comparison</h3>
        <p>Use the "Compare 3 Modes" button in Chat to compare semantic, keyword, and hybrid side-by-side.</p>
      </div>
    );
  }
  return (
    <div className="compare-grid">
      {['semantic', 'keyword', 'hybrid'].map(m => {
        const res = compareResult.comparisons?.[m];
        return (
          <div key={m} className="card">
            <h4>{m.toUpperCase()}</h4>
            <p className="muted">{res?.latencyMs ?? 0}ms | {res?.retrievedChunks?.length ?? 0} chunks</p>
            <div className="compare-answer">{res?.answer || 'No response'}</div>
          </div>
        );
      })}
    </div>
  );
}

export function TracesTabView({ tracesData }) {
  if (!tracesData) {
    return (
      <div className="empty-state">
        <Activity size={32} />
        <h3>Request Traces</h3>
        <p>Configure your Admin Token in Settings to inspect request traces and stage p50/p95 latencies.</p>
      </div>
    );
  }
  const { traces = [], timingStats = {} } = tracesData;
  return (
    <div className="panel-stack">
      <div className="card">
        <h3>Stage Latency (p50 / p95 ms)</h3>
        <div className="stats-grid">
          {Object.entries(timingStats).map(([stage, st]) => (
            <div key={stage} className="stat-box">
              <div className="stat-label">{stage}</div>
              <div className="stat-val">{st.p50} / {st.p95} ms</div>
            </div>
          ))}
        </div>
      </div>
      <div className="card">
        <h3>Recent Traces ({traces.length})</h3>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Trace ID</th>
                <th>Mode</th>
                <th>Status</th>
                <th>Total ms</th>
                <th>Question</th>
              </tr>
            </thead>
            <tbody>
              {traces.map(t => (
                <tr key={t.traceId}>
                  <td><code>{t.traceId}</code></td>
                  <td>{t.mode}</td>
                  <td>
                    {t.degraded && <span className="badge badge-warn"><AlertTriangle size={11} /> Degraded</span>}
                    {t.cached && <span className="badge">Cached</span>}
                    {t.refused && <span className="badge">Refused</span>}
                    {!t.degraded && !t.cached && !t.refused && <span className="badge">OK</span>}
                  </td>
                  <td>{t.totalMs}</td>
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
