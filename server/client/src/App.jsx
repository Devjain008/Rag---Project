import React, { useState, useEffect, useRef, Suspense } from 'react';
import ReactMarkdown from 'react-markdown';
import {
  FileText, Send, Upload, Trash2, Settings, Sparkles,
  CheckCircle2, AlertTriangle, ShieldAlert, Globe, BookOpen,
  ThumbsUp, ThumbsDown, RefreshCw
} from 'lucide-react';
import {
  apiFetch, buildHeaders,
  getStoredGeminiKey, setStoredGeminiKey,
  getStoredAdminToken, setStoredAdminToken
} from './api.js';

const EvalTabView = React.lazy(() =>
  import('./components/AnalyticsTabs.jsx').then(m => ({ default: m.EvalTabView }))
);
const ExperimentsTabView = React.lazy(() =>
  import('./components/AnalyticsTabs.jsx').then(m => ({ default: m.ExperimentsTabView }))
);
const CompareTabView = React.lazy(() =>
  import('./components/AnalyticsTabs.jsx').then(m => ({ default: m.CompareTabView }))
);
const TracesTabView = React.lazy(() =>
  import('./components/AnalyticsTabs.jsx').then(m => ({ default: m.TracesTabView }))
);

export default function App() {
  const [activeTab, setActiveTab] = useState('chat');
  const [docs, setDocs] = useState([]);
  const [selectedDocIds, setSelectedDocIds] = useState([]);
  const [pageMin, setPageMin] = useState('');
  const [pageMax, setPageMax] = useState('');
  const [mode, setMode] = useState('hybrid');
  const [rerank, setRerank] = useState(false);
  const [multiQuery, setMultiQuery] = useState(false);
  const [topK, setTopK] = useState(5);

  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState('');
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');

  const [urlInput, setUrlInput] = useState('');
  const [summaryModal, setSummaryModal] = useState(null);

  const [showSettings, setShowSettings] = useState(false);
  const [apiKeyInput, setApiKeyInput] = useState(() => getStoredGeminiKey());
  const [adminTokenInput, setAdminTokenInput] = useState(() => getStoredAdminToken());
  const [keyStatus, setKeyStatus] = useState('');

  const [evalData, setEvalData] = useState(null);
  const [expData, setExpData] = useState(null);
  const [tracesData, setTracesData] = useState(null);
  const [compareResult, setCompareResult] = useState(null);
  const [failureFilter, setFailureFilter] = useState('all');
  const [applyingConfig, setApplyingConfig] = useState(false);

  const abortRef = useRef(null);

  async function loadDocuments() {
    try {
      const data = await apiFetch('/documents');
      setDocs(data.documents || []);
    } catch (err) {
      setErrorMsg(err.message);
    }
  }

  async function loadSettings() {
    try {
      const data = await apiFetch('/config/settings');
      if (data?.settings) {
        setMode(data.settings.mode || 'hybrid');
        setTopK(data.settings.topK || 5);
        setRerank(Boolean(data.settings.rerank));
        setMultiQuery(Boolean(data.settings.multiQuery));
      }
    } catch {}
  }

  useEffect(() => {
    loadDocuments();
    loadSettings();
  }, []);

  useEffect(() => {
    if (activeTab === 'eval' && !evalData) {
      apiFetch('/eval/results').then(setEvalData).catch(() => {});
    } else if (activeTab === 'experiments' && !expData) {
      apiFetch('/experiments/results').then(setExpData).catch(() => {});
    } else if (activeTab === 'traces') {
      apiFetch('/traces').then(setTracesData).catch(() => setTracesData(null));
    }
  }, [activeTab]);

  async function handleFileUpload(e) {
    const files = Array.from(e.target.files || []);
    if (files.length === 0) return;
    setErrorMsg('');
    setLoading(true);
    try {
      const form = new FormData();
      if (files.length === 1) {
        form.append('file', files[0]);
        await apiFetch('/ingest/file', { method: 'POST', body: form });
      } else {
        files.forEach(f => form.append('files', f));
        await apiFetch('/ingest/files', { method: 'POST', body: form });
      }
      await loadDocuments();
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setLoading(false);
      e.target.value = '';
    }
  }

  async function handleUrlIngest(e) {
    e.preventDefault();
    if (!urlInput.trim()) return;
    setErrorMsg('');
    setLoading(true);
    try {
      await apiFetch('/ingest/url', {
        method: 'POST',
        body: JSON.stringify({ content: urlInput.trim() })
      });
      setUrlInput('');
      await loadDocuments();
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleDeleteDoc(documentId) {
    try {
      await apiFetch(`/documents/${documentId}`, { method: 'DELETE' });
      setSelectedDocIds(prev => prev.filter(id => id !== documentId));
      await loadDocuments();
    } catch (err) {
      setErrorMsg(err.message);
    }
  }

  async function handleSummarizeDoc(documentId) {
    setLoading(true);
    setErrorMsg('');
    try {
      const data = await apiFetch(`/summarize/${documentId}`, { method: 'POST' });
      setSummaryModal(data);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleSendQuery(e, customQuestion = null, forceJudge = false) {
    if (e) e.preventDefault();
    const q = (customQuestion ?? question).trim();
    if (!q || loading) return;

    setErrorMsg('');
    if (!customQuestion) setQuestion('');

    const userMsg = { id: `u_${Date.now()}`, role: 'user', content: q };
    const assistantId = `a_${Date.now()}`;
    setMessages(prev => [
      ...prev,
      userMsg,
      { id: assistantId, role: 'assistant', content: '', streaming: true }
    ]);
    setLoading(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const body = {
        question: q,
        mode,
        topK: Number(topK),
        rerank,
        multiQuery,
        documentIds: selectedDocIds.length ? selectedDocIds : undefined,
        pageMin: pageMin ? Number(pageMin) : null,
        pageMax: pageMax ? Number(pageMax) : null,
        stream: true,
        runJudge: forceJudge
      };

      const res = await fetch('/api/query', {
        method: 'POST',
        headers: buildHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(body),
        signal: controller.signal
      });

      if (!res.ok) {
        const errJson = await res.json().catch(() => ({}));
        throw new Error(errJson?.error?.message || `HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split('\n\n');
        buffer = events.pop() || '';

        for (const block of events) {
          const lines = block.split('\n');
          const eventName = lines.find(l => l.startsWith('event:'))?.slice(6).trim();
          const dataLine = lines.find(l => l.startsWith('data:'))?.slice(5).trim();
          if (!eventName || !dataLine) continue;
          const payload = JSON.parse(dataLine);

          if (eventName === 'token') {
            setMessages(prev =>
              prev.map(m => (m.id === assistantId ? { ...m, content: m.content + payload.token } : m))
            );
          } else if (eventName === 'replace') {
            setMessages(prev =>
              prev.map(m =>
                m.id === assistantId
                  ? { ...m, content: payload.answer, revisedAfterStream: true }
                  : m
              )
            );
          } else if (eventName === 'done') {
            setMessages(prev =>
              prev.map(m =>
                m.id === assistantId
                  ? {
                      ...m,
                      streaming: false,
                      content: payload.answer,
                      messageId: payload.messageId,
                      traceId: payload.traceId,
                      question: payload.question,
                      rewrittenQuery: payload.rewrittenQuery,
                      wasRewritten: payload.wasRewritten,
                      degraded: payload.degraded,
                      degradedReasons: payload.degradedReasons,
                      replacedAfterStream: payload.replacedAfterStream || m.replacedAfterStream,
                      retrievedChunks: payload.retrieved_chunks || [],
                      metrics: payload.metrics
                    }
                  : m
              )
            );
          } else if (eventName === 'error') {
            throw new Error(payload?.error?.message || 'Stream error');
          }
        }
      }
    } catch (err) {
      if (err.name !== 'AbortError') {
        setErrorMsg(err.message);
        setMessages(prev => prev.filter(m => m.id !== assistantId));
      }
    } finally {
      setLoading(false);
      abortRef.current = null;
    }
  }

  async function handleVerifyAnswer(msg) {
    if (!msg?.question || loading) return;
    setLoading(true);
    try {
      const data = await apiFetch('/query', {
        method: 'POST',
        body: JSON.stringify({
          question: msg.question,
          mode,
          topK: Number(topK),
          rerank,
          multiQuery,
          documentIds: selectedDocIds.length ? selectedDocIds : undefined,
          runJudge: true,
          useCache: true,
          stream: false
        })
      });
      setMessages(prev =>
        prev.map(m =>
          m.id === msg.id
            ? {
                ...m,
                content: data.answer,
                metrics: data.metrics,
                degraded: data.degraded,
                degradedReasons: data.degradedReasons
              }
            : m
        )
      );
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleCompareModes() {
    if (!question.trim() || loading) return;
    setLoading(true);
    setErrorMsg('');
    try {
      const data = await apiFetch('/compare', {
        method: 'POST',
        body: JSON.stringify({
          question: question.trim(),
          topK: Number(topK),
          rerank,
          documentIds: selectedDocIds.length ? selectedDocIds : undefined
        })
      });
      setCompareResult(data);
      setActiveTab('compare');
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleSaveAndTestKey(e) {
    e.preventDefault();
    setStoredGeminiKey(apiKeyInput);
    setStoredAdminToken(adminTokenInput);
    setKeyStatus('Testing Gemini key...');
    try {
      const data = await apiFetch('/config/test', {
        method: 'POST',
        body: JSON.stringify({ apiKey: apiKeyInput.trim() })
      });
      setKeyStatus(`Verified (${data.model}, ${data.latencyMs}ms). Stored locally in browser.`);
    } catch (err) {
      setKeyStatus(`Error: ${err.message}`);
    }
  }

  async function handleApplyWinnerConfig(config) {
    setApplyingConfig(true);
    try {
      await apiFetch('/experiments/apply-config', {
        method: 'POST',
        body: JSON.stringify({ config })
      });
      await loadSettings();
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setApplyingConfig(false);
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <BookOpen size={20} />
          <span>DocAsk RAG</span>
        </div>

        <div className="upload-box">
          <label className="btn btn-primary full-width">
            <Upload size={14} /> Upload PDF / TXT / MD
            <input type="file" multiple accept=".pdf,.txt,.md" hidden onChange={handleFileUpload} />
          </label>
          <form onSubmit={handleUrlIngest} className="url-form">
            <input
              type="text"
              placeholder="Paste URL or text..."
              value={urlInput}
              onChange={e => setUrlInput(e.target.value)}
            />
            <button type="submit" className="btn" title="Ingest URL"><Globe size={14} /></button>
          </form>
        </div>

        <div className="doc-list">
          <div className="section-label">Documents ({docs.length})</div>
          {docs.map(doc => {
            const checked = selectedDocIds.includes(doc.document_id);
            return (
              <div key={doc.document_id} className="doc-item">
                <label className="doc-check">
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() =>
                      setSelectedDocIds(prev =>
                        checked ? prev.filter(id => id !== doc.document_id) : [...prev, doc.document_id]
                      )
                    }
                  />
                  <FileText size={14} />
                  <span className="doc-name" title={doc.filename}>{doc.filename}</span>
                </label>
                <div className="doc-actions">
                  <button className="icon-btn" title="Summarize" onClick={() => handleSummarizeDoc(doc.document_id)}>
                    <Sparkles size={13} />
                  </button>
                  <button className="icon-btn" title="Delete" onClick={() => handleDeleteDoc(doc.document_id)}>
                    <Trash2 size={13} />
                  </button>
                </div>
              </div>
            );
          })}
        </div>

        <div className="filter-box">
          <div className="section-label">Page Range Filter</div>
          <div className="row-gap">
            <input type="number" placeholder="Min p." value={pageMin} onChange={e => setPageMin(e.target.value)} />
            <input type="number" placeholder="Max p." value={pageMax} onChange={e => setPageMax(e.target.value)} />
          </div>
        </div>

        <button className="btn full-width" onClick={() => setShowSettings(true)}>
          <Settings size={14} /> API Key & Admin Token
        </button>
      </aside>

      <main className="main-pane">
        <header className="topbar">
          <div className="tabs">
            {['chat', 'compare', 'eval', 'experiments', 'traces'].map(t => (
              <button
                key={t}
                className={`tab-btn ${activeTab === t ? 'active' : ''}`}
                onClick={() => setActiveTab(t)}
              >
                {t.charAt(0).toUpperCase() + t.slice(1)}
              </button>
            ))}
          </div>
          <div className="controls">
            <select value={mode} onChange={e => setMode(e.target.value)}>
              <option value="hybrid">Hybrid (RRF)</option>
              <option value="semantic">Semantic</option>
              <option value="keyword">Keyword (BM25)</option>
            </select>
            <label className="chk"><input type="checkbox" checked={rerank} onChange={e => setRerank(e.target.checked)} /> Rerank</label>
            <label className="chk"><input type="checkbox" checked={multiQuery} onChange={e => setMultiQuery(e.target.checked)} /> Multi-Query</label>
          </div>
        </header>

        {errorMsg && (
          <div className="error-banner">
            <ShieldAlert size={15} /> {errorMsg}
          </div>
        )}

        {activeTab === 'chat' && (
          <div className="chat-container">
            <div className="messages">
              {messages.length === 0 && (
                <div className="empty-state">
                  <Sparkles size={28} />
                  <h3>Ask grounded questions over your documents</h3>
                  <p>Upload PDFs/TXT/MD or ingest a webpage, then query with Hybrid BM25 + Semantic RRF.</p>
                </div>
              )}
              {messages.map(msg => (
                <div key={msg.id} className={`msg msg-${msg.role}`}>
                  {msg.role === 'assistant' && msg.wasRewritten && (
                    <div className="rewritten-note">Searched for: {msg.rewrittenQuery}</div>
                  )}
                  <div className="msg-body">
                    <ReactMarkdown>{msg.content || (msg.streaming ? 'Thinking...' : '')}</ReactMarkdown>
                  </div>
                  {msg.role === 'assistant' && !msg.streaming && (
                    <div className="msg-footer">
                      {msg.revisedAfterStream && (
                        <span className="badge badge-warn">Revised after verification</span>
                      )}
                      {msg.degraded && (
                        <span className="badge badge-warn" title={(msg.degradedReasons || []).join(', ')}>
                          <AlertTriangle size={11} /> Degraded mode
                        </span>
                      )}
                      {msg.metrics?.quality?.judged ? (
                        <span className="badge badge-ok">
                          <CheckCircle2 size={11} /> Faithfulness {(msg.metrics.quality.faithfulness * 100).toFixed(0)}%
                        </span>
                      ) : (
                        <button className="verify-btn" onClick={() => handleVerifyAnswer(msg)}>
                          <RefreshCw size={11} /> Verify answer
                        </button>
                      )}
                      {msg.retrievedChunks?.length > 0 && (
                        <span className="sources-inline">
                          Sources: {msg.retrievedChunks.slice(0, 3).map(c => `${c.file} p.${c.page}`).join(', ')}
                        </span>
                      )}
                      <button
                        className="icon-btn"
                        title="Helpful"
                        onClick={() => apiFetch('/feedback', { method: 'POST', body: JSON.stringify({ messageId: msg.messageId || msg.id, rating: 'up', question: msg.question }) }).catch(() => {})}
                      >
                        <ThumbsUp size={12} />
                      </button>
                      <button
                        className="icon-btn"
                        title="Not helpful"
                        onClick={() => apiFetch('/feedback', { method: 'POST', body: JSON.stringify({ messageId: msg.messageId || msg.id, rating: 'down', question: msg.question }) }).catch(() => {})}
                      >
                        <ThumbsDown size={12} />
                      </button>
                    </div>
                  )}
                </div>
              ))}
            </div>

            <form onSubmit={handleSendQuery} className="composer">
              <input
                type="text"
                placeholder="Ask a question..."
                value={question}
                onChange={e => setQuestion(e.target.value)}
              />
              <button type="button" className="btn" onClick={handleCompareModes} disabled={loading}>
                Compare 3 Modes
              </button>
              {loading && abortRef.current ? (
                <button type="button" className="btn" onClick={() => abortRef.current?.abort()}>Stop</button>
              ) : (
                <button type="submit" className="btn btn-primary" disabled={loading}>
                  <Send size={14} /> Ask
                </button>
              )}
            </form>
          </div>
        )}

        <Suspense fallback={<div className="empty-state">Loading view...</div>}>
          {activeTab === 'eval' && (
            <EvalTabView evalData={evalData} failureFilter={failureFilter} setFailureFilter={setFailureFilter} />
          )}
          {activeTab === 'experiments' && (
            <ExperimentsTabView
              expData={expData}
              onApplyConfig={handleApplyWinnerConfig}
              applyingConfig={applyingConfig}
            />
          )}
          {activeTab === 'compare' && <CompareTabView compareResult={compareResult} />}
          {activeTab === 'traces' && <TracesTabView tracesData={tracesData} />}
        </Suspense>
      </main>

      {showSettings && (
        <div className="modal-backdrop" onClick={() => setShowSettings(false)}>
          <form className="modal" onClick={e => e.stopPropagation()} onSubmit={handleSaveAndTestKey}>
            <h3>API Key & Admin Settings</h3>
            <p className="muted">Your Gemini API key is stored only in browser localStorage and sent per request via <code>x-gemini-key</code>.</p>
            <label>Gemini API Key</label>
            <input
              type="password"
              value={apiKeyInput}
              onChange={e => setApiKeyInput(e.target.value)}
              placeholder="AIza..."
            />
            <label>Admin Token (optional, for Traces / Apply Config)</label>
            <input
              type="password"
              value={adminTokenInput}
              onChange={e => setAdminTokenInput(e.target.value)}
              placeholder="ADMIN_TOKEN"
            />
            {keyStatus && <p className="muted">{keyStatus}</p>}
            <div className="row-between">
              <button type="button" className="btn" onClick={() => setShowSettings(false)}>Close</button>
              <button type="submit" className="btn btn-primary">Save & Verify</button>
            </div>
          </form>
        </div>
      )}

      {summaryModal && (
        <div className="modal-backdrop" onClick={() => setSummaryModal(null)}>
          <div className="modal modal-lg" onClick={e => e.stopPropagation()}>
            <h3>Summary: {summaryModal.filename}</h3>
            <p className="muted">{summaryModal.sections_processed} section(s) | {summaryModal.word_count} words | {summaryModal.latency_ms}ms</p>
            <div className="summary-content">
              <ReactMarkdown>{summaryModal.summary}</ReactMarkdown>
            </div>
            <button className="btn btn-primary" onClick={() => setSummaryModal(null)}>Close</button>
          </div>
        </div>
      )}
    </div>
  );
}
