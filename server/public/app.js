import React, { useState, useEffect, Component } from 'react';
import { createRoot } from 'react-dom/client';
import htm from 'htm';
import { api } from './lib/api.js';
import { Header } from './components/Header.js';
import { Sidebar } from './components/Sidebar.js';
import { Dropzone } from './components/Dropzone.js';
import { ChatView } from './components/ChatView.js';
import { SummaryView } from './components/SummaryView.js';
import { EvaluationView } from './components/EvaluationView.js';
import { ExperimentsView } from './components/ExperimentsView.js';
import { DemoView } from './components/DemoView.js';
import { HowItWorks } from './components/HowItWorks.js';
import { TraceDrawer } from './components/TraceDrawer.js';
import { Toast } from './components/Toast.js';

const html = htm.bind(React.createElement);
const VALID_TABS = new Set(['chat', 'documents', 'summary', 'evaluation', 'experiments', 'demo', 'how-it-works']);

class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }
  static getDerivedStateFromError(error) {
    return { error };
  }
  render() {
    if (this.state.error) {
      return html`
        <div class="page-container">
          <div class="panel">
            <h2 style=${{ fontSize: '16px', marginBottom: '8px' }}>Something went wrong</h2>
            <p style=${{ color: 'var(--text-secondary)', marginBottom: '12px' }}>${this.state.error.message}</p>
            <button type="button" class="btn-primary" onClick=${() => this.setState({ error: null })}>Retry</button>
          </div>
        </div>
      `;
    }
    return this.props.children;
  }
}

function getInitialTheme() {
  const saved = localStorage.getItem('docask_theme');
  if (saved === 'light' || saved === 'dark') return saved;
  return window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
}

function App() {
  const [theme, setTheme] = useState(getInitialTheme);
  const [activeTab, setActiveTab] = useState(() => {
    const saved = localStorage.getItem('docask_active_tab');
    return VALID_TABS.has(saved) ? saved : 'documents';
  });
  const [tabInitialized, setTabInitialized] = useState(false);

  const [documents, setDocuments] = useState([]);
  const [docsLoading, setDocsLoading] = useState(true);
  const [networkError, setNetworkError] = useState('');
  const [scopedDocIds, setScopedDocIds] = useState([]);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  const [apiKeyValue, setApiKeyValue] = useState(() => localStorage.getItem('docask_gemini_key') || '');
  const [keyStatus, setKeyStatus] = useState({ configured: false, preview: null });
  const [keyPopoverOpen, setKeyPopoverOpen] = useState(false);

  const [messages, setMessages] = useState([]);
  const [streaming, setStreaming] = useState(false);
  const [activeTrace, setActiveTrace] = useState(null);
  const [toasts, setToasts] = useState([]);

  function notify(message, type = 'success') {
    const id = `${Date.now()}-${Math.random()}`;
    setToasts(prev => [...prev, { id, message, type }]);
    setTimeout(() => setToasts(prev => prev.filter(t => t.id !== id)), 4000);
  }

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('docask_theme', theme);
  }, [theme]);

  function selectTab(nextTab) {
    if (!VALID_TABS.has(nextTab)) return;
    setActiveTab(nextTab);
    localStorage.setItem('docask_active_tab', nextTab);
  }

  async function refreshKeyStatus() {
    try {
      const status = await api.getKeyStatus();
      setKeyStatus(status);
    } catch {}
  }

  async function loadDocuments({ applyDefaultTab = false } = {}) {
    setDocsLoading(true);
    setNetworkError('');
    try {
      const data = await api.getDocuments();
      const list = data.documents || [];
      setDocuments(list);

      if (applyDefaultTab && !tabInitialized) {
        const saved = localStorage.getItem('docask_active_tab');
        if (!VALID_TABS.has(saved)) {
          selectTab(list.length === 0 ? 'documents' : 'chat');
        }
        setTabInitialized(true);
      }
    } catch (err) {
      setNetworkError(err.message || 'Unable to reach server.');
    } finally {
      setDocsLoading(false);
    }
  }

  async function loadChatHistory() {
    try {
      const data = await api.getChatHistory();
      if (Array.isArray(data)) setMessages(data);
    } catch {}
  }

  useEffect(() => {
    loadDocuments({ applyDefaultTab: true });
    loadChatHistory();
    refreshKeyStatus();
  }, []);

  async function saveKey(key) {
    await api.saveKey(key);
    localStorage.setItem('docask_gemini_key', key);
    setApiKeyValue(key);
    await refreshKeyStatus();
    setKeyPopoverOpen(false);
    notify('Gemini API key saved.', 'success');
  }

  async function testKey(key) {
    const data = await api.testKey(key);
    notify(`Key verified (${data.latencyMs}ms).`, 'success');
  }

  async function deleteDocument(docId) {
    try {
      await api.deleteDocument(docId);
      setScopedDocIds(prev => prev.filter(id => id !== docId));
      notify('Document deleted.', 'success');
      await loadDocuments();
    } catch (err) {
      notify(err.message, 'error');
    }
  }

  function toggleScope(docId) {
    setScopedDocIds(prev =>
      prev.includes(docId) ? prev.filter(id => id !== docId) : [...prev, docId]
    );
  }

  async function openTrace(traceId) {
    try {
      const data = await api.getTraceById(traceId);
      setActiveTrace(data.trace);
    } catch (err) {
      notify(err.message, 'error');
    }
  }

  async function sendQuery(queryParams) {
    const userMsg = { messageId: `u_${Date.now()}`, role: 'user', content: queryParams.question };
    const placeholderId = `a_${Date.now()}`;
    const assistantMsg = {
      messageId: placeholderId,
      role: 'assistant',
      content: '',
      question: queryParams.question,
      sources: [],
      metrics: null
    };

    setMessages(prev => [...prev, userMsg, assistantMsg]);
    setStreaming(true);

    try {
      await api.streamQuery(
        {
          ...queryParams,
          documentIds: scopedDocIds.length > 0 ? scopedDocIds : undefined
        },
        {
          onToken: token => {
            setMessages(prev =>
              prev.map(m => m.messageId === placeholderId ? { ...m, content: m.content + token } : m)
            );
          },
          onDone: payload => {
            setMessages(prev =>
              prev.map(m =>
                m.messageId === placeholderId
                  ? {
                      ...m,
                      messageId: payload.messageId || placeholderId,
                      traceId: payload.traceId,
                      cached: payload.cached,
                      latencySavedMs: payload.latencySavedMs,
                      rewrittenQuery: payload.rewrittenQuery,
                      wasRewritten: payload.wasRewritten,
                      content: payload.answer,
                      followUps: payload.followUps || [],
                      sources: payload.retrieved_chunks || [],
                      metrics: payload.metrics || null,
                      question: queryParams.question
                    }
                  : m
              )
            );
          }
        }
      );
    } catch (err) {
      notify(err.message, 'error');
      setMessages(prev =>
        prev.map(m => m.messageId === placeholderId ? { ...m, content: `Error: ${err.message}` } : m)
      );
    } finally {
      setStreaming(false);
    }
  }

  async function clearChat() {
    try {
      await api.clearChatHistory();
      setMessages([]);
      notify('Chat cleared.', 'success');
    } catch (err) {
      notify(err.message, 'error');
    }
  }

  async function submitFeedback(msg, rating) {
    try {
      await api.sendFeedback({
        messageId: msg.messageId,
        question: msg.question || '',
        rating,
        mode: msg.metrics?.retrieval?.mode || 'hybrid'
      });
      notify('Feedback saved.', 'success');
    } catch (err) {
      notify(err.message || 'Could not save feedback.', 'error');
    }
  }

  return html`
    <${ErrorBoundary}>
      <div class="app-shell">
        <${Sidebar}
          documents=${documents}
          loading=${docsLoading}
          scopedDocIds=${scopedDocIds}
          onToggleScope=${toggleScope}
          onDelete=${deleteDocument}
          onGoUpload=${() => selectTab('documents')}
          mobileOpen=${mobileSidebarOpen}
          onCloseMobile=${() => setMobileSidebarOpen(false)}
        />

        <div class="main-pane">
          <${Header}
            activeTab=${activeTab}
            onSelectTab=${selectTab}
            theme=${theme}
            onToggleTheme=${() => setTheme(theme === 'dark' ? 'light' : 'dark')}
            keyStatus=${keyStatus}
            apiKeyValue=${apiKeyValue}
            onSaveKey=${saveKey}
            onTestKey=${testKey}
            onToggleSidebar=${() => setMobileSidebarOpen(!mobileSidebarOpen)}
            keyPopoverOpen=${keyPopoverOpen}
            setKeyPopoverOpen=${setKeyPopoverOpen}
          />

          <div class="main-scroll">
            <div class="page-container">
              ${networkError && html`
                <div class="panel" style=${{ marginBottom: '16px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderColor: 'var(--status-err)' }}>
                  <span>${networkError}</span>
                  <button type="button" class="btn-secondary" onClick=${() => loadDocuments()}>Retry</button>
                </div>
              `}

              ${activeTab === 'chat' && html`
                <${ChatView}
                  documents=${documents}
                  scopedDocIds=${scopedDocIds}
                  keyConfigured=${keyStatus.configured}
                  messages=${messages}
                  streaming=${streaming}
                  onSendQuery=${sendQuery}
                  onClearChat=${clearChat}
                  onFeedback=${submitFeedback}
                  onInspectTrace=${openTrace}
                  onGoUpload=${() => selectTab('documents')}
                  onOpenKeyPopover=${() => setKeyPopoverOpen(true)}
                  notify=${notify}
                />
              `}

              ${activeTab === 'documents' && html`
                <${Dropzone}
                  onIngestComplete=${async ({ switchToChat = true } = {}) => {
                    await loadDocuments();
                    if (switchToChat) selectTab('chat');
                  }}
                  notify=${notify}
                />
              `}

              ${activeTab === 'summary' && html`
                <${SummaryView}
                  documents=${documents}
                  keyConfigured=${keyStatus.configured}
                  onGoUpload=${() => selectTab('documents')}
                  onOpenKeyPopover=${() => setKeyPopoverOpen(true)}
                  notify=${notify}
                />
              `}

              ${activeTab === 'evaluation' && html`
                <${EvaluationView} onInspectTrace=${openTrace} />
              `}

              ${activeTab === 'experiments' && html`
                <${ExperimentsView} notify=${notify} />
              `}

              ${activeTab === 'demo' && html`
                <${DemoView}
                  documents=${documents}
                  keyConfigured=${keyStatus.configured}
                  onGoUpload=${() => selectTab('documents')}
                  onOpenKeyPopover=${() => setKeyPopoverOpen(true)}
                  onInspectTrace=${openTrace}
                  notify=${notify}
                />
              `}

              ${activeTab === 'how-it-works' && html`
                <${HowItWorks} />
              `}
            </div>
          </div>
        </div>
      </div>

      <${TraceDrawer} trace=${activeTrace} onClose=${() => setActiveTrace(null)} />
      <${Toast}
        toasts=${toasts}
        onDismiss=${id => setToasts(prev => prev.filter(t => t.id !== id))}
      />
    </${ErrorBoundary}>
  `;
}

createRoot(document.getElementById('root')).render(html`<${App} />`);
