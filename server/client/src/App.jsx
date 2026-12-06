import React, { useState, useEffect, useRef, Suspense } from 'react';
import ReactMarkdown from 'react-markdown';
import {
  FileText, Send, Upload, Trash2, Settings, List,
  CheckCircle2, AlertTriangle, Globe, BookOpen,
  ThumbsUp, ThumbsDown, RefreshCw, Sun, Moon, Menu, X,
  Copy, SlidersHorizontal, MoreVertical, Square, ChevronDown, ChevronUp
} from 'lucide-react';
import {
  apiFetch, buildHeaders,
  getStoredGeminiKey, setStoredGeminiKey,
  getStoredAdminToken, setStoredAdminToken
} from './api.js';
import { fmtMs, fmtPct } from './formatters.js';

const CompareTabView = React.lazy(() =>
  import('./components/AnalyticsTabs.jsx').then(m => ({ default: m.CompareTabView }))
);
const EvalTabView = React.lazy(() =>
  import('./components/AnalyticsTabs.jsx').then(m => ({ default: m.EvalTabView }))
);
const ExperimentsTabView = React.lazy(() =>
  import('./components/AnalyticsTabs.jsx').then(m => ({ default: m.ExperimentsTabView }))
);
const TracesTabView = React.lazy(() =>
  import('./components/AnalyticsTabs.jsx').then(m => ({ default: m.TracesTabView }))
);

const PRIMARY_TABS = [
  { id: 'chat', label: 'Chat' },
  { id: 'compare', label: 'Compare' }
];

const INSIGHTS_TABS = [
  { id: 'evaluation', label: 'Evaluation' },
  { id: 'experiments', label: 'Experiments' },
  { id: 'traces', label: 'Traces' }
];

const ALL_TABS = [...PRIMARY_TABS, ...INSIGHTS_TABS];

const DEFAULT_SEARCH = {
  mode: 'hybrid',
  topK: 5,
  rerank: false,
  fusionMethod: 'rrf',
  alpha: 0.5,
  style: 'simple',
  marks: 5,
  language: 'english'
};

function middleEllipsis(name = '', maxLen = 28) {
  if (!name || name.length <= maxLen) return name;
  const dotIdx = name.lastIndexOf('.');
  const ext = dotIdx > 0 && name.length - dotIdx <= 8 ? name.slice(dotIdx) : '';
  const stem = ext ? name.slice(0, dotIdx) : name;
  const avail = maxLen - ext.length - 3;
  if (avail <= 4) return `${name.slice(0, maxLen - 3)}...`;
  const front = Math.ceil(avail * 0.6);
  const back = avail - front;
  return `${stem.slice(0, front)}...${back > 0 ? stem.slice(-back) : ''}${ext}`;
}

function formatFileSize(bytes = 0) {
  if (!bytes || bytes <= 0) return '';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function dedupeChunksByFilePage(chunks = []) {
  const out = [];
  const seen = new Set();
  for (const c of chunks) {
    const key = `${c.file || 'doc'}::${c.page ?? 1}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(c);
  }
  return out;
}

function highlightKeywords(text = '', keywords = []) {
  if (!text || !Array.isArray(keywords) || keywords.length === 0) return text;
  const escaped = keywords
    .filter(k => typeof k === 'string' && k.length >= 2)
    .slice(0, 12)
    .map(k => k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  if (!escaped.length) return text;
  const re = new RegExp(`(${escaped.join('|')})`, 'gi');
  return String(text).split(re).map((part, idx) =>
    idx % 2 === 1 ? <mark key={idx} className="highlight-kw">{part}</mark> : part
  );
}

function formatInlineCitations(text = '', uniqueChunks = []) {
  if (!text || !uniqueChunks.length) return text;
  return text.replace(/\[([^,\]]+),\s*p\.?\s*(\d+)\]/gi, (match, filePart, pagePart) => {
    const normFile = filePart.trim().toLowerCase();
    const normPage = Number(pagePart);
    const idx = uniqueChunks.findIndex(
      c => String(c.file || '').trim().toLowerCase() === normFile && Number(c.page) === normPage
    );
    if (idx >= 0) return `[${idx + 1}](#cite-${idx + 1})`;
    return match;
  });
}

export default function App() {
  const [activeTab, setActiveTab] = useState(() => {
    try {
      const saved = localStorage.getItem('docask_active_tab');
      return ALL_TABS.some(t => t.id === saved) ? saved : 'chat';
    } catch {
      return 'chat';
    }
  });

  const [theme, setTheme] = useState(() => {
    try {
      const saved = localStorage.getItem('docask_theme');
      if (saved === 'light' || saved === 'dark') return saved;
      return window.matchMedia?.('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
    } catch {
      return 'dark';
    }
  });

  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [docs, setDocs] = useState([]);
  const [docsLoading, setDocsLoading] = useState(true);
  const [selectedDocIds, setSelectedDocIds] = useState([]);
  const [pageMin, setPageMin] = useState('');
  const [pageMax, setPageMax] = useState('');
  const [dragOver, setDragOver] = useState(false);
  const [uploadProgress, setUploadProgress] = useState([]);

  const [searchCfg, setSearchCfg] = useState(DEFAULT_SEARCH);
  const [showSearchPopover, setShowSearchPopover] = useState(false);
  const [showMoreMenu, setShowMoreMenu] = useState(false);

  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState('');
  const [streaming, setStreaming] = useState(false);
  const [expandedMetrics, setExpandedMetrics] = useState({});
  const [sourceDrawerChunk, setSourceDrawerChunk] = useState(null);

  const [urlInput, setUrlInput] = useState('');
  const [summaryModal, setSummaryModal] = useState(null);

  const [compareQuery, setCompareQuery] = useState('');
  const [compareResult, setCompareResult] = useState(null);
  const [compareLoading, setCompareLoading] = useState(false);

  const [showSettings, setShowSettings] = useState(false);
  const [showInsightsMenu, setShowInsightsMenu] = useState(false);
  const [apiKeyInput, setApiKeyInput] = useState(() => getStoredGeminiKey());
  const [serverKeyConfigured, setServerKeyConfigured] = useState(false);
  const [adminRequired, setAdminRequired] = useState(false);
  const [adminTokenInput, setAdminTokenInput] = useState(() => getStoredAdminToken());
  const [keyStatus, setKeyStatus] = useState('');
  const [docSuggestions, setDocSuggestions] = useState([]);
  const [pendingDeleteMap, setPendingDeleteMap] = useState({});

  const [evalData, setEvalData] = useState(null);
  const [evalLoading, setEvalLoading] = useState(false);
  const [evalError, setEvalError] = useState('');
  const [expData, setExpData] = useState(null);
  const [expLoading, setExpLoading] = useState(false);
  const [expError, setExpError] = useState('');
  const [tracesData, setTracesData] = useState(null);
  const [tracesLoading, setTracesLoading] = useState(false);
  const [tracesError, setTracesError] = useState('');
  const [failureFilter, setFailureFilter] = useState('all');

  const [toasts, setToasts] = useState([]);

  const abortRef = useRef(null);
  const fileInputRef = useRef(null);
  const textareaRef = useRef(null);

  function addToast(message, type = 'info', { actionLabel = null, onAction = null, durationMs = 4500 } = {}) {
    const id = `t_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    setToasts(prev => [...prev, { id, message, type, actionLabel, onAction }]);
    setTimeout(() => {
      setToasts(prev => prev.filter(t => t.id !== id));
    }, durationMs);
  }

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      localStorage.setItem('docask_theme', theme);
    } catch {}
  }, [theme]);

  useEffect(() => {
    try {
      localStorage.setItem('docask_active_tab', activeTab);
    } catch {}
  }, [activeTab]);

  useEffect(() => {
    function onKeyDown(e) {
      if (e.key === 'Escape') {
        setShowSearchPopover(false);
        setShowMoreMenu(false);
        setSourceDrawerChunk(null);
        setSummaryModal(null);
        setShowSettings(false);
        setShowInsightsMenu(false);
      }
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  async function loadDocuments() {
    setDocsLoading(true);
    try {
      const data = await apiFetch('/documents');
      setDocs(data.documents || []);
    } catch (err) {
      addToast(err.message, 'err');
    } finally {
      setDocsLoading(false);
    }
  }

  async function loadKeyStatus() {
    try {
      const data = await apiFetch('/config/key');
      setServerKeyConfigured(Boolean(data?.configured));
      setAdminRequired(Boolean(data?.adminRequired));
    } catch {}
  }

  useEffect(() => {
    loadDocuments();
    loadKeyStatus();
  }, []);

  function loadEval() {
    setEvalLoading(true);
    setEvalError('');
    apiFetch('/eval/results')
      .then(setEvalData)
      .catch(err => setEvalError(err.message))
      .finally(() => setEvalLoading(false));
  }

  function loadExperiments() {
    setExpLoading(true);
    setExpError('');
    apiFetch('/experiments/results')
      .then(setExpData)
      .catch(err => setExpError(err.message))
      .finally(() => setExpLoading(false));
  }

  function loadTraces() {
    setTracesLoading(true);
    setTracesError('');
    apiFetch('/traces')
      .then(setTracesData)
      .catch(err => setTracesError(err.message))
      .finally(() => setTracesLoading(false));
  }

  useEffect(() => {
    if (activeTab === 'evaluation' && !evalData && !evalLoading) loadEval();
    if (activeTab === 'experiments' && !expData && !expLoading) loadExperiments();
    if (activeTab === 'traces' && getStoredAdminToken()) loadTraces();
  }, [activeTab]);

  const visibleDocs = docs.filter(d => !pendingDeleteMap[d.document_id]);
  const hasKey = Boolean(getStoredGeminiKey().trim() || serverKeyConfigured);
  const hasDocs = visibleDocs.length > 0;
  const composerDisabledReason = !hasDocs ? 'Upload a document first' : '';

  useEffect(() => {
    if (!visibleDocs.length) {
      setDocSuggestions([]);
      return;
    }
    const targetId = selectedDocIds.length === 1 ? selectedDocIds[0] : visibleDocs[0].document_id;
    const localDoc = visibleDocs.find(d => d.document_id === targetId);
    if (localDoc?.suggestions?.length > 0) {
      setDocSuggestions(localDoc.suggestions.slice(0, 3));
      return;
    }
    apiFetch(`/documents/${targetId}/suggestions`)
      .then(data => setDocSuggestions((data?.suggestions || []).slice(0, 3)))
      .catch(() => setDocSuggestions([]));
  }, [docs, selectedDocIds, pendingDeleteMap]);

  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    setUploadProgress(files.map(f => ({ name: f.name, status: 'uploading' })));
    try {
      const form = new FormData();
      files.forEach(f => form.append('files', f));
      const data = await apiFetch('/ingest/files', { method: 'POST', body: form });
      const results = data.results || [];
      setUploadProgress(results.map(r => ({ name: r.fileName, status: r.status })));
      const s = data.summary || {};
      addToast(`Uploaded ${s.indexed || 0} indexed, ${s.duplicate || 0} duplicate, ${s.failed || 0} failed`, s.failed ? 'err' : 'ok');
      await loadDocuments();
    } catch (err) {
      setUploadProgress([]);
      addToast(err.message, 'err');
    } finally {
      setTimeout(() => setUploadProgress([]), 3500);
    }
  }

  async function handleUrlIngest(e) {
    e.preventDefault();
    if (!urlInput.trim()) return;
    try {
      await apiFetch('/ingest/url', {
        method: 'POST',
        body: JSON.stringify({ content: urlInput.trim() })
      });
      setUrlInput('');
      addToast('URL / text indexed', 'ok');
      await loadDocuments();
    } catch (err) {
      addToast(err.message, 'err');
    }
  }

  function handleDeleteDoc(documentId, filename = 'this document') {
    if (typeof window !== 'undefined' && !window.confirm(`Delete "${filename}"?`)) return;
    if (pendingDeleteMap[documentId]) return;

    const timer = setTimeout(async () => {
      try {
        await apiFetch(`/documents/${documentId}`, { method: 'DELETE' });
        setSelectedDocIds(prev => prev.filter(id => id !== documentId));
        setPendingDeleteMap(prev => {
          const next = { ...prev };
          delete next[documentId];
          return next;
        });
        await loadDocuments();
      } catch (err) {
        setPendingDeleteMap(prev => {
          const next = { ...prev };
          delete next[documentId];
          return next;
        });
        addToast(err.message, 'err');
      }
    }, 8000);

    setPendingDeleteMap(prev => ({ ...prev, [documentId]: timer }));
    addToast(`Deleted "${middleEllipsis(filename, 22)}"`, 'info', {
      durationMs: 8000,
      actionLabel: 'Undo',
      onAction: () => {
        clearTimeout(timer);
        setPendingDeleteMap(prev => {
          const next = { ...prev };
          delete next[documentId];
          return next;
        });
        addToast('Restore complete', 'ok');
      }
    });
  }

  async function handleSummarizeDoc(documentId) {
    try {
      addToast('Generating map-reduce summary...', 'info');
      const data = await apiFetch(`/summarize/${documentId}`, { method: 'POST' });
      setSummaryModal(data);
    } catch (err) {
      addToast(err.message, 'err');
    }
  }

  function resizeTextarea(el) {
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }

  async function handleSendQuery(e, customQuestion = null) {
    if (e) e.preventDefault();
    const q = (customQuestion ?? question).trim();
    if (!q || streaming || composerDisabledReason) return;
    if (!hasKey) {
      setKeyStatus('Add your Gemini API key to send questions.');
      setShowSettings(true);
      return;
    }

    setActiveTab('chat');
    if (!customQuestion) {
      setQuestion('');
      if (textareaRef.current) textareaRef.current.style.height = 'auto';
    }

    const userMsg = { id: `u_${Date.now()}`, role: 'user', content: q };
    const assistantId = `a_${Date.now()}`;
    setMessages(prev => [
      ...prev,
      userMsg,
      { id: assistantId, role: 'assistant', content: '', streaming: true }
    ]);
    setStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const body = {
        question: q,
        mode: searchCfg.mode,
        fusionMethod: searchCfg.fusionMethod,
        alpha: Number(searchCfg.alpha),
        topK: Number(searchCfg.topK),
        rerank: searchCfg.rerank,
        style: searchCfg.style,
        marks: Number(searchCfg.marks || 5),
        language: searchCfg.language,
        documentIds: selectedDocIds.length ? selectedDocIds : undefined,
        pageMin: selectedDocIds.length === 1 && pageMin ? Number(pageMin) : null,
        pageMax: selectedDocIds.length === 1 && pageMax ? Number(pageMax) : null,
        stream: true,
        verify: false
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
                m.id === assistantId ? { ...m, content: payload.answer, revisedAfterStream: true } : m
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
                      followUps: payload.followUps || [],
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
      if (err.name === 'AbortError') {
        setMessages(prev => prev.map(m => (m.id === assistantId ? { ...m, streaming: false } : m)));
      } else {
        addToast(err.message, 'err');
        setMessages(prev => prev.filter(m => m.id !== assistantId));
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
    }
  }

  async function handleVerifyAnswer(msg) {
    if (!msg?.question || streaming) return;
    setStreaming(true);
    try {
      const data = await apiFetch('/query', {
        method: 'POST',
        body: JSON.stringify({
          question: msg.question,
          mode: searchCfg.mode,
          fusionMethod: searchCfg.fusionMethod,
          alpha: Number(searchCfg.alpha),
          topK: Number(searchCfg.topK),
          rerank: searchCfg.rerank,
          style: searchCfg.style,
          marks: Number(searchCfg.marks || 5),
          language: searchCfg.language,
          documentIds: selectedDocIds.length ? selectedDocIds : undefined,
          verify: true,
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
                followUps: data.followUps || [],
                degraded: data.degraded,
                degradedReasons: data.degradedReasons
              }
            : m
        )
      );
      addToast('Verification complete', 'ok');
    } catch (err) {
      addToast(err.message, 'err');
    } finally {
      setStreaming(false);
    }
  }

  async function handleRunCompare(qOverride = null) {
    const q = (qOverride ?? compareQuery).trim();
    if (!q || compareLoading) return;
    setCompareLoading(true);
    try {
      const data = await apiFetch('/compare', {
        method: 'POST',
        body: JSON.stringify({
          question: q,
          topK: Number(searchCfg.topK),
          fusionMethod: searchCfg.fusionMethod,
          alpha: Number(searchCfg.alpha),
          rerank: searchCfg.rerank,
          documentIds: selectedDocIds.length ? selectedDocIds : undefined
        })
      });
      setCompareResult(data);
    } catch (err) {
      addToast(err.message, 'err');
    } finally {
      setCompareLoading(false);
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
      setServerKeyConfigured(true);
      setKeyStatus(`Verified (${data.model}, ${data.latencyMs}ms). Saved in browser.`);
      addToast('Gemini API key verified', 'ok');
    } catch (err) {
      setKeyStatus(`Error: ${err.message}`);
    }
  }

  function handleTabKeyDown(e, idx) {
    if (e.key === 'ArrowRight') {
      e.preventDefault();
      setActiveTab(PRIMARY_TABS[(idx + 1) % PRIMARY_TABS.length].id);
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      setActiveTab(PRIMARY_TABS[(idx - 1 + PRIMARY_TABS.length) % PRIMARY_TABS.length].id);
    }
  }

  return (
    <div className="app-shell">
      {sidebarOpen && <div className="sidebar-backdrop" onClick={() => setSidebarOpen(false)} />}

      <aside className={`sidebar ${sidebarOpen ? 'open' : ''}`} aria-label="Documents sidebar">
        <div className="brand">
          <div className="brand-title">
            <BookOpen size={16} />
            <span>DocAsk</span>
          </div>
          <button
            className="icon-btn mobile-only"
            aria-label="Close sidebar"
            onClick={() => setSidebarOpen(false)}
          >
            <X size={16} />
          </button>
        </div>

        <div
          className={`dropzone ${dragOver ? 'drag-over' : ''}`}
          onDragOver={e => { e.preventDefault(); setDragOver(true); }}
          onDragLeave={() => setDragOver(false)}
          onDrop={e => {
            e.preventDefault();
            setDragOver(false);
            uploadFiles(e.dataTransfer.files);
          }}
        >
          <button
            type="button"
            className="btn full-width"
            onClick={() => fileInputRef.current?.click()}
          >
            <Upload size={14} /> Upload PDF / TXT / MD
          </button>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".pdf,.txt,.md"
            hidden
            onChange={e => {
              uploadFiles(e.target.files);
              e.target.value = '';
            }}
          />
          <div className="dropzone-hint">or drag and drop files here</div>
        </div>

        {uploadProgress.length > 0 && (
          <div className="progress-list" aria-live="polite">
            {uploadProgress.map((p, idx) => (
              <div key={`${p.name}-${idx}`} className="progress-item">
                <span className="doc-name">{p.name}</span>
                <span>{p.status}</span>
              </div>
            ))}
          </div>
        )}

        <form onSubmit={handleUrlIngest} className="field-group">
          <label htmlFor="url-ingest-input">Ingest Web URL or Text</label>
          <div className="url-row">
            <input
              id="url-ingest-input"
              type="text"
              placeholder="https://... or paste text"
              value={urlInput}
              onChange={e => setUrlInput(e.target.value)}
            />
            <button type="submit" className="btn" aria-label="Ingest URL or text" title="Ingest URL or text">
              <Globe size={14} />
            </button>
          </div>
        </form>

        <div className="section-header">
          <span>
            {selectedDocIds.length === 0
              ? `Documents (${visibleDocs.length})`
              : `Selected (${selectedDocIds.length}/${visibleDocs.length})`}
          </span>
          {selectedDocIds.length > 0 && (
            <button className="btn btn-ghost btn-sm" onClick={() => setSelectedDocIds([])}>
              All documents
            </button>
          )}
        </div>

        <div className="doc-list">
          {docsLoading ? (
            <>
              <div className="skeleton" style={{ height: 48 }} />
              <div className="skeleton" style={{ height: 48 }} />
            </>
          ) : visibleDocs.length === 0 ? (
            <p className="muted">No documents uploaded yet.</p>
          ) : (
            visibleDocs.map(doc => {
              const checked = selectedDocIds.includes(doc.document_id);
              const sizeStr = formatFileSize(doc.file_size_bytes || doc.char_count);
              return (
                <div key={doc.document_id} className="doc-row">
                  <div className="doc-row-top">
                    <span className="doc-name" title={doc.filename}>
                      <FileText size={14} style={{ verticalAlign: '-2px', marginRight: 6 }} />
                      {middleEllipsis(doc.filename, 26)}
                    </span>
                    <div className="row-gap" style={{ gap: 2 }}>
                      <button
                        className="icon-btn"
                        aria-label={`Summarize ${doc.filename}`}
                        title="Summarize"
                        onClick={() => handleSummarizeDoc(doc.document_id)}
                      >
                        <List size={14} />
                      </button>
                      <button
                        className="icon-btn"
                        aria-label={`Delete ${doc.filename}`}
                        title="Delete"
                        onClick={() => handleDeleteDoc(doc.document_id, doc.filename)}
                      >
                        <Trash2 size={14} />
                      </button>
                    </div>
                  </div>
                  <div className="doc-row-bottom">
                    <span className="doc-meta">
                      {sizeStr ? `${sizeStr} · ` : ''}{doc.num_pages}p · {doc.chunk_count} chunks · Indexed
                    </span>
                    <label className="chk-inline">
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() =>
                          setSelectedDocIds(prev =>
                            checked ? prev.filter(id => id !== doc.document_id) : [...prev, doc.document_id]
                          )
                        }
                      />
                      Ask only this
                    </label>
                  </div>
                </div>
              );
            })
          )}
        </div>

        {selectedDocIds.length === 1 && (
          <div className="page-filter">
            <label>Page range filter</label>
            <div className="row-gap">
              <input
                type="number"
                min="1"
                aria-label="Minimum page"
                placeholder="Min p."
                value={pageMin}
                onChange={e => setPageMin(e.target.value)}
              />
              <input
                type="number"
                min="1"
                aria-label="Maximum page"
                placeholder="Max p."
                value={pageMax}
                onChange={e => setPageMax(e.target.value)}
              />
            </div>
          </div>
        )}
      </aside>

      <main className="main-pane">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="icon-btn mobile-only"
              aria-label="Open documents sidebar"
              onClick={() => setSidebarOpen(true)}
            >
              <Menu size={16} />
            </button>
            <div className="tabs" role="tablist" aria-label="Workspace views">
              {PRIMARY_TABS.map((t, idx) => (
                <button
                  key={t.id}
                  role="tab"
                  aria-selected={activeTab === t.id}
                  className={`tab-btn ${activeTab === t.id ? 'active' : ''}`}
                  onClick={() => {
                    setActiveTab(t.id);
                    setShowInsightsMenu(false);
                  }}
                  onKeyDown={e => handleTabKeyDown(e, idx)}
                >
                  {t.label}
                </button>
              ))}
              <div className="popover-anchor">
                <button
                  type="button"
                  className={`tab-btn ${INSIGHTS_TABS.some(t => t.id === activeTab) ? 'active' : ''}`}
                  aria-expanded={showInsightsMenu}
                  aria-haspopup="menu"
                  onClick={() => setShowInsightsMenu(s => !s)}
                >
                  Project insights <ChevronDown size={13} style={{ verticalAlign: '-2px' }} />
                </button>
                {showInsightsMenu && (
                  <div className="popover-menu" role="menu" style={{ top: 'calc(100% + 4px)', left: 0, right: 'auto' }}>
                    {INSIGHTS_TABS.map(t => (
                      <button
                        key={t.id}
                        type="button"
                        role="menuitem"
                        className={`btn btn-ghost btn-sm ${activeTab === t.id ? 'active' : ''}`}
                        style={{ justifyContent: 'flex-start' }}
                        onClick={() => {
                          setActiveTab(t.id);
                          setShowInsightsMenu(false);
                        }}
                      >
                        {t.label}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>

          <div className="topbar-right">
            <button
              className={`key-chip ${hasKey ? 'ok' : 'missing'}`}
              onClick={() => setShowSettings(true)}
              aria-label="API Key Settings"
              title={hasKey ? 'Gemini API Key Connected' : 'Add Gemini API Key'}
            >
              <Settings size={14} />
              <span className="key-chip-label">{hasKey ? 'Connected' : 'Not connected'}</span>
            </button>
            <button
              className="icon-btn"
              aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
              title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
              onClick={() => setTheme(t => (t === 'dark' ? 'light' : 'dark'))}
            >
              {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
            </button>
          </div>
        </header>

        {activeTab === 'chat' && (
          <div className="chat-layout">
            <div className="messages-scroll" aria-live="polite">
              <div className="messages-inner">
                {messages.length === 0 ? (
                  <div className="empty-state">
                    <FileText size={24} />
                    <h3>Ask a question about your documents</h3>
                    <p className="muted">
                      Answers include page references you can open.
                    </p>
                    {!hasDocs && (
                      <button className="btn btn-primary" onClick={() => fileInputRef.current?.click()}>
                        <Upload size={14} /> Upload a document
                      </button>
                    )}
                    {hasDocs && docSuggestions.length > 0 && (
                      <div className="example-list">
                        {docSuggestions.map(ex => (
                          <button
                            key={ex}
                            className="btn full-width"
                            style={{ justifyContent: 'flex-start', textAlign: 'left' }}
                            onClick={() => handleSendQuery(null, ex)}
                          >
                            {ex}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                ) : (
                  messages.map(msg => {
                    const showMet = Boolean(expandedMetrics[msg.id]);
                    const uniqueCitations = dedupeChunksByFilePage(msg.retrievedChunks || []).slice(0, 5);
                    const formattedContent = msg.role === 'assistant' && !msg.streaming
                      ? formatInlineCitations(msg.content || '', uniqueCitations)
                      : (msg.content || (msg.streaming ? 'Thinking...' : ''));
                    const stageLat = msg.metrics?.latency || {};
                    const stageEntries = [
                      ['Rewrite', stageLat.rewrite || 0],
                      ['Embed', stageLat.embedQuery || 0],
                      ['Retrieve', stageLat.retrieve || 0],
                      ['Grade', stageLat.grade || 0],
                      ['Generate', stageLat.generate || 0],
                      ['Guardrail', stageLat.guardrail || 0]
                    ].filter(([, ms]) => ms > 0);
                    const stageSum = stageEntries.reduce((s, [, ms]) => s + ms, 0) || 1;
                    return (
                      <div key={msg.id} className={`msg msg-${msg.role}`}>
                        {msg.role === 'assistant' && msg.wasRewritten && (
                          <div className="rewritten-note">Searched for: {msg.rewrittenQuery}</div>
                        )}
                        <div className="msg-body">
                          <ReactMarkdown
                            components={{
                              a: ({ href, children, ...props }) => {
                                if (href && href.startsWith('#cite-')) {
                                  const idx = Number(href.slice(6)) - 1;
                                  const target = uniqueCitations[idx];
                                  return (
                                    <button
                                      type="button"
                                      className="citation-link"
                                      onClick={() => target && setSourceDrawerChunk(target)}
                                      title={target ? `${target.file}, p.${target.page}` : 'Open source'}
                                    >
                                      [{children}]
                                    </button>
                                  );
                                }
                                return <a href={href} target="_blank" rel="noreferrer" {...props}>{children}</a>;
                              }
                            }}
                          >
                            {formattedContent}
                          </ReactMarkdown>
                        </div>

                        {msg.role === 'assistant' && !msg.streaming && (
                          <>
                            {uniqueCitations.length > 0 && (
                              <div className="citation-row">
                                {uniqueCitations.map((c, idx) => (
                                  <button
                                    key={`${c.chunkId}-${idx}`}
                                    className="citation-chip"
                                    onClick={() => setSourceDrawerChunk(c)}
                                  >
                                    Source {idx + 1} - {c.file}, p.{c.page}
                                  </button>
                                ))}
                              </div>
                            )}

                            {msg.followUps?.length > 0 && (
                              <div className="followup-row">
                                {msg.followUps.map((fu, idx) => (
                                  <button
                                    key={idx}
                                    className="btn btn-sm"
                                    onClick={() => handleSendQuery(null, fu)}
                                  >
                                    {fu}
                                  </button>
                                ))}
                              </div>
                            )}

                            <div className="msg-footer">
                              <div className="msg-actions">
                                {msg.replacedAfterStream && (
                                  <span className="badge badge-warn">Revised after verification</span>
                                )}
                                {msg.degraded && (
                                  <span className="badge badge-warn" title={(msg.degradedReasons || []).join(', ')}>
                                    <AlertTriangle size={12} /> Degraded
                                  </span>
                                )}
                                {msg.metrics?.quality?.judged ? (
                                  <span className="badge badge-ok">
                                    <CheckCircle2 size={12} /> Faithfulness {fmtPct(msg.metrics.quality.faithfulness)}
                                  </span>
                                ) : (
                                  <button
                                    className="btn btn-sm"
                                    disabled={streaming}
                                    onClick={() => handleVerifyAnswer(msg)}
                                  >
                                    <RefreshCw size={12} /> Verify answer
                                  </button>
                                )}
                                <button
                                  className="btn btn-ghost btn-sm"
                                  onClick={() =>
                                    setExpandedMetrics(prev => ({ ...prev, [msg.id]: !prev[msg.id] }))
                                  }
                                >
                                  {showMet ? <ChevronUp size={12} /> : <ChevronDown size={12} />} Metrics
                                </button>
                              </div>

                              <div className="msg-actions">
                                <button
                                  className="icon-btn"
                                  aria-label="Copy answer"
                                  title="Copy answer"
                                  onClick={() => {
                                    navigator.clipboard?.writeText(msg.content || '');
                                    addToast('Copied to clipboard', 'ok');
                                  }}
                                >
                                  <Copy size={14} />
                                </button>
                                <button
                                  className="icon-btn"
                                  aria-label="Thumbs up"
                                  title="Helpful"
                                  onClick={() =>
                                    apiFetch('/feedback', {
                                      method: 'POST',
                                      body: JSON.stringify({ messageId: msg.messageId || msg.id, rating: 'up', question: msg.question })
                                    }).then(() => addToast('Feedback saved', 'ok')).catch(() => {})
                                  }
                                >
                                  <ThumbsUp size={14} />
                                </button>
                                <button
                                  className="icon-btn"
                                  aria-label="Thumbs down"
                                  title="Not helpful"
                                  onClick={() =>
                                    apiFetch('/feedback', {
                                      method: 'POST',
                                      body: JSON.stringify({ messageId: msg.messageId || msg.id, rating: 'down', question: msg.question })
                                    }).then(() => addToast('Feedback saved', 'ok')).catch(() => {})
                                  }
                                >
                                  <ThumbsDown size={14} />
                                </button>
                              </div>
                            </div>

                            {showMet && msg.metrics && (
                              <div className="metrics-grid">
                                <div className="metric-item">
                                  <span className="metric-item-label">Time</span>
                                  <span className="metric-item-val">{fmtMs(msg.metrics.latency?.total)}</span>
                                </div>
                                <div className="metric-item">
                                  <span className="metric-item-label">Sources</span>
                                  <span className="metric-item-val">{msg.metrics.retrieval?.chunksRetrieved ?? 0}</span>
                                </div>
                                <div className="metric-item">
                                  <span className="metric-item-label">Method</span>
                                  <span className="metric-item-val">{msg.metrics.retrieval?.mode}</span>
                                </div>
                                <div className="metric-item">
                                  <span className="metric-item-label">Faithfulness</span>
                                  <span className="metric-item-val">
                                    {msg.metrics.quality?.judged ? fmtPct(msg.metrics.quality.faithfulness) : 'Not judged'}
                                  </span>
                                </div>
                                {stageEntries.length > 0 && (
                                  <div className="stage-bar" title={stageEntries.map(([k, v]) => `${k}: ${v}ms`).join(' · ')}>
                                    {stageEntries.map(([label, ms]) => (
                                      <div
                                        key={label}
                                        className="stage-seg"
                                        style={{ width: `${Math.max(4, Math.round((ms / stageSum) * 100))}%` }}
                                        title={`${label}: ${ms} ms`}
                                      />
                                    ))}
                                  </div>
                                )}
                              </div>
                            )}
                          </>
                        )}
                      </div>
                    );
                  })
                )}
              </div>
            </div>

            <div className="composer-dock">
              <form onSubmit={handleSendQuery} className="composer-inner">
                <div className="composer-toolbar">
                  <div className="popover-anchor row-gap" style={{ alignItems: 'center' }}>
                    <button
                      type="button"
                      className="btn btn-sm"
                      aria-expanded={showSearchPopover}
                      onClick={() => {
                        setShowSearchPopover(s => !s);
                        setShowMoreMenu(false);
                      }}
                    >
                      <SlidersHorizontal size={13} /> Search settings
                    </button>
                    <span className="badge badge-accent">
                      {searchCfg.mode === 'hybrid' ? 'Smart' : searchCfg.mode === 'keyword' ? 'Exact' : 'Meaning'} · {searchCfg.topK}p{searchCfg.rerank ? ' · Rerank' : ''}
                    </span>

                    {showSearchPopover && (
                      <div className="popover" role="dialog" aria-label="Search settings">
                        <div className="row-between">
                          <strong>Search settings</strong>
                          <button
                            type="button"
                            className="btn btn-ghost btn-sm"
                            onClick={() => setSearchCfg(DEFAULT_SEARCH)}
                          >
                            Reset to defaults
                          </button>
                        </div>

                        <div className="popover-field">
                          <label htmlFor="cfg-mode">Search method</label>
                          <select
                            id="cfg-mode"
                            value={searchCfg.mode}
                            onChange={e => setSearchCfg(c => ({ ...c, mode: e.target.value }))}
                          >
                            <option value="hybrid">Smart (recommended)</option>
                            <option value="keyword">Exact words</option>
                            <option value="semantic">By meaning</option>
                          </select>
                          <span className="help-text">Combines exact-word and meaning search by default.</span>
                        </div>

                        <div className="popover-field">
                          <label htmlFor="cfg-topk">Pages to use</label>
                          <input
                            id="cfg-topk"
                            type="number"
                            min="1"
                            max="20"
                            value={searchCfg.topK}
                            onChange={e => setSearchCfg(c => ({ ...c, topK: Number(e.target.value) || 5 }))}
                          />
                          <span className="help-text">Number of passages passed to answer generation.</span>
                        </div>

                        <div className="row-gap">
                          <div className="popover-field" style={{ flex: 1 }}>
                            <label htmlFor="cfg-style">Answer style</label>
                            <select
                              id="cfg-style"
                              value={searchCfg.style}
                              onChange={e => setSearchCfg(c => ({ ...c, style: e.target.value }))}
                            >
                              <option value="simple">Simple</option>
                              <option value="detailed">Detailed</option>
                              <option value="step-by-step">Step-by-step</option>
                              <option value="exam">Exam</option>
                            </select>
                          </div>
                          {searchCfg.style === 'exam' && (
                            <div className="popover-field" style={{ width: 84 }}>
                              <label htmlFor="cfg-marks">Marks</label>
                              <select
                                id="cfg-marks"
                                value={searchCfg.marks}
                                onChange={e => setSearchCfg(c => ({ ...c, marks: Number(e.target.value) }))}
                              >
                                <option value={2}>2</option>
                                <option value={5}>5</option>
                                <option value={10}>10</option>
                              </select>
                            </div>
                          )}
                          <div className="popover-field" style={{ flex: 1 }}>
                            <label htmlFor="cfg-lang">Language</label>
                            <select
                              id="cfg-lang"
                              value={searchCfg.language}
                              onChange={e => setSearchCfg(c => ({ ...c, language: e.target.value }))}
                            >
                              <option value="english">English</option>
                              <option value="hindi">Hindi</option>
                              <option value="hinglish">Hinglish</option>
                            </select>
                          </div>
                        </div>

                        <details className="advanced-acc">
                          <summary>Advanced</summary>
                          <div style={{ display: 'flex', flexDirection: 'column', gap: 10, marginTop: 8 }}>
                            <div className="popover-field">
                              <label htmlFor="cfg-fusion">Fusion</label>
                              <select
                                id="cfg-fusion"
                                value={searchCfg.fusionMethod}
                                onChange={e => setSearchCfg(c => ({ ...c, fusionMethod: e.target.value }))}
                              >
                                <option value="rrf">Combines exact-word and meaning search</option>
                                <option value="weighted">Weighted balance</option>
                              </select>
                              <span className="help-text">How smart search merges keyword and meaning ranks.</span>
                            </div>
                            {searchCfg.fusionMethod === 'weighted' && (
                              <div className="popover-field">
                                <label htmlFor="cfg-alpha">Meaning weight ({searchCfg.alpha})</label>
                                <input
                                  id="cfg-alpha"
                                  type="range"
                                  min="0"
                                  max="1"
                                  step="0.1"
                                  value={searchCfg.alpha}
                                  onChange={e => setSearchCfg(c => ({ ...c, alpha: Number(e.target.value) }))}
                                />
                              </div>
                            )}
                            <div className="popover-field">
                              <label className="chk-row-aligned">
                                <span>LLM reranking</span>
                                <input
                                  type="checkbox"
                                  checked={searchCfg.rerank}
                                  onChange={e => setSearchCfg(c => ({ ...c, rerank: e.target.checked }))}
                                />
                              </label>
                              <span className="help-text">Re-scores top candidates in one Gemini batch call.</span>
                            </div>
                          </div>
                        </details>
                      </div>
                    )}
                  </div>

                  <div className="popover-anchor">
                    <button
                      type="button"
                      className="btn btn-sm"
                      aria-label="More actions"
                      aria-expanded={showMoreMenu}
                      onClick={() => {
                        setShowMoreMenu(m => !m);
                        setShowSearchPopover(false);
                      }}
                    >
                      <MoreVertical size={13} /> More
                    </button>
                    {showMoreMenu && (
                      <div className="popover-menu" role="menu">
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          style={{ justifyContent: 'flex-start' }}
                          onClick={() => {
                            setShowMoreMenu(false);
                            setCompareQuery(question);
                            setActiveTab('compare');
                            if (question.trim()) handleRunCompare(question);
                          }}
                        >
                          Compare modes
                        </button>
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          style={{ justifyContent: 'flex-start' }}
                          onClick={() => {
                            setShowMoreMenu(false);
                            setMessages([]);
                          }}
                        >
                          Clear chat
                        </button>
                      </div>
                    )}
                  </div>
                </div>

                <div className="composer-row">
                  <textarea
                    ref={textareaRef}
                    rows={1}
                    className="composer-textarea"
                    aria-label="Ask a question about your documents"
                    placeholder="Ask a question about your documents"
                    value={question}
                    disabled={Boolean(composerDisabledReason)}
                    onChange={e => {
                      setQuestion(e.target.value);
                      resizeTextarea(e.target);
                    }}
                    onKeyDown={e => {
                      if (e.key === 'Enter' && !e.shiftKey) {
                        e.preventDefault();
                        handleSendQuery();
                      }
                    }}
                  />
                  {streaming ? (
                    <button
                      type="button"
                      className="btn"
                      aria-label="Stop generating"
                      onClick={() => abortRef.current?.abort()}
                    >
                      <Square size={14} /> Stop
                    </button>
                  ) : (
                    <button
                      type="submit"
                      className="btn btn-primary"
                      disabled={Boolean(composerDisabledReason) || !question.trim()}
                      title={composerDisabledReason || 'Send message'}
                    >
                      <Send size={14} /> Send
                    </button>
                  )}
                </div>
                {composerDisabledReason && (
                  <div className="disabled-hint">{composerDisabledReason}</div>
                )}
              </form>
            </div>
          </div>
        )}

        {activeTab !== 'chat' && (
          <div className="content-scroll">
            <Suspense fallback={<div className="content-container"><div className="skeleton" style={{ height: 120 }} /></div>}>
              {activeTab === 'compare' && (
                <CompareTabView
                  compareQuery={compareQuery}
                  setCompareQuery={setCompareQuery}
                  compareResult={compareResult}
                  compareLoading={compareLoading}
                  onRunCompare={() => handleRunCompare()}
                  hasDocs={hasDocs}
                  hasKey={hasKey}
                />
              )}
              {activeTab === 'evaluation' && (
                <EvalTabView
                  evalData={evalData}
                  evalLoading={evalLoading}
                  evalError={evalError}
                  onRetryEval={loadEval}
                  failureFilter={failureFilter}
                  setFailureFilter={setFailureFilter}
                />
              )}
              {activeTab === 'experiments' && (
                <ExperimentsTabView
                  expData={expData}
                  expLoading={expLoading}
                  expError={expError}
                  onRetryExp={loadExperiments}
                />
              )}
              {activeTab === 'traces' && (
                <TracesTabView
                  tracesData={tracesData}
                  tracesLoading={tracesLoading}
                  tracesError={tracesError}
                  adminRequired={adminRequired}
                  hasAdminToken={Boolean(getStoredAdminToken())}
                  onSaveAdminToken={tok => {
                    setStoredAdminToken(tok);
                    setAdminTokenInput(tok);
                    loadTraces();
                  }}
                  onRetryTraces={loadTraces}
                />
              )}
            </Suspense>
          </div>
        )}
      </main>

      {sourceDrawerChunk && (
        <div className="drawer-backdrop" onClick={() => setSourceDrawerChunk(null)}>
          <aside className="drawer" aria-label="Source excerpt" onClick={e => e.stopPropagation()}>
            <div className="row-between">
              <h3 style={{ margin: 0 }}>{sourceDrawerChunk.file}</h3>
              <button className="icon-btn" aria-label="Close source drawer" onClick={() => setSourceDrawerChunk(null)}>
                <X size={16} />
              </button>
            </div>
            <div className="badge-row">
              <span className="badge">Page {sourceDrawerChunk.page}</span>
              <span className="badge">Score: {Number(sourceDrawerChunk.fusedScore ?? sourceDrawerChunk.similarity ?? 0).toFixed(4)}</span>
            </div>
            <p style={{ whiteSpace: 'pre-wrap', margin: 0, fontSize: 14 }}>
              {highlightKeywords(sourceDrawerChunk.text || sourceDrawerChunk.content, sourceDrawerChunk.matchedKeywords)}
            </p>
          </aside>
        </div>
      )}

      {summaryModal && (
        <div className="modal-backdrop" onClick={() => setSummaryModal(null)}>
          <div className="modal modal-lg" onClick={e => e.stopPropagation()}>
            <div className="row-between">
              <h3 style={{ margin: 0 }}>Summary: {summaryModal.filename}</h3>
              <button className="icon-btn" aria-label="Close summary" onClick={() => setSummaryModal(null)}>
                <X size={16} />
              </button>
            </div>
            <p className="muted">{summaryModal.sections_processed} section(s) · {summaryModal.word_count} words · {fmtMs(summaryModal.latency_ms)}</p>
            <div className="msg-body">
              <ReactMarkdown>{summaryModal.summary}</ReactMarkdown>
            </div>
          </div>
        </div>
      )}

      {showSettings && (
        <div className="modal-backdrop" onClick={() => setShowSettings(false)}>
          <form className="modal" onClick={e => e.stopPropagation()} onSubmit={handleSaveAndTestKey}>
            <div className="row-between">
              <h3 style={{ margin: 0 }}>API Key & Admin Settings</h3>
              <button type="button" className="icon-btn" aria-label="Close settings" onClick={() => setShowSettings(false)}>
                <X size={16} />
              </button>
            </div>
            <p className="muted">Stored only in browser localStorage and sent per request via <code>x-gemini-key</code>.</p>
            <div className="field-group">
              <label htmlFor="settings-gemini-key">Gemini API Key</label>
              <input
                id="settings-gemini-key"
                type="password"
                value={apiKeyInput}
                onChange={e => setApiKeyInput(e.target.value)}
                placeholder="AIza..."
              />
            </div>
            {adminRequired && (
              <div className="field-group">
                <label htmlFor="settings-admin-token">Admin Token (for Traces)</label>
                <input
                  id="settings-admin-token"
                  type="password"
                  value={adminTokenInput}
                  onChange={e => setAdminTokenInput(e.target.value)}
                  placeholder="ADMIN_TOKEN"
                />
              </div>
            )}
            {keyStatus && <p className="muted">{keyStatus}</p>}
            <div className="row-between">
              <button type="button" className="btn" onClick={() => setShowSettings(false)}>Close</button>
              <button type="submit" className="btn btn-primary">Save & Verify</button>
            </div>
          </form>
        </div>
      )}

      {toasts.length > 0 && (
        <div className="toast-stack" role="status" aria-live="polite">
          {toasts.map(t => (
            <div key={t.id} className={`toast ${t.type}`}>
              <span>{t.message}</span>
              {t.actionLabel && t.onAction && (
                <button
                  className="btn btn-sm"
                  onClick={() => {
                    t.onAction();
                    setToasts(prev => prev.filter(x => x.id !== t.id));
                  }}
                >
                  {t.actionLabel}
                </button>
              )}
              <button
                className="icon-btn"
                aria-label="Dismiss notification"
                onClick={() => setToasts(prev => prev.filter(x => x.id !== t.id))}
              >
                <X size={14} />
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
