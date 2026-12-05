import React, { useState, useEffect } from 'react';
import htm from 'htm';
import ReactMarkdown from 'react-markdown';
import { Copy, Download } from 'lucide-react';
import { api } from '../lib/api.js';

const html = htm.bind(React.createElement);

export function SummaryView({
  documents,
  keyConfigured,
  onGoUpload,
  onOpenKeyPopover,
  notify
}) {
  const [selectedId, setSelectedId] = useState('');
  const [summary, setSummary] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!selectedId && documents.length > 0) {
      setSelectedId(documents[0].document_id);
    }
  }, [documents, selectedId]);

  async function generate() {
    if (!selectedId) {
      setError('Select a document first.');
      return;
    }
    setError('');
    setLoading(true);
    try {
      const data = await api.summarize(selectedId);
      setSummary(data.summary);
    } catch (err) {
      setError(err.message);
      notify(err.message, 'error');
    } finally {
      setLoading(false);
    }
  }

  function downloadMd() {
    const doc = documents.find(d => d.document_id === selectedId);
    const name = (doc?.filename || 'summary').replace(/\.[^.]+$/, '') + '-summary.md';
    const blob = new Blob([summary], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = name;
    a.click();
    URL.revokeObjectURL(url);
  }

  return html`
    <div>
      <div class="page-header">
        <h1 class="page-title">Summary</h1>
        <p class="page-subtitle">Generate an overview and key takeaways for any uploaded document.</p>
      </div>

      ${documents.length === 0 ? html`
        <div class="panel">
          <p style=${{ color: 'var(--text-secondary)', marginBottom: '12px' }}>
            There are no documents to summarize yet. Upload a PDF, text file, or web link first.
          </p>
          <button type="button" class="btn-primary" onClick=${onGoUpload}>Upload a document</button>
        </div>
      ` : !keyConfigured ? html`
        <div class="panel">
          <p style=${{ color: 'var(--text-secondary)', marginBottom: '12px' }}>
            Connect your Gemini API key to generate summaries.
          </p>
          <button type="button" class="btn-primary" onClick=${onOpenKeyPopover}>Connect Gemini key</button>
        </div>
      ` : html`
        <div>
          <div class="panel" style=${{ marginBottom: '16px' }}>
            <label class="field-label" for="summary-select">Document</label>
            <div style=${{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
              <select
                id="summary-select"
                class="input-control"
                style=${{ flex: 1, minWidth: '220px' }}
                value=${selectedId}
                onChange=${e => setSelectedId(e.target.value)}
              >
                ${documents.map(d => html`
                  <option key=${d.document_id} value=${d.document_id}>${d.filename}</option>
                `)}
              </select>
              <button type="button" class="btn-primary" onClick=${generate} disabled=${loading || !selectedId}>
                ${loading ? 'Generating...' : 'Generate summary'}
              </button>
            </div>
            ${error && html`<div class="field-error">${error}</div>`}
          </div>

          ${loading && html`
            <div class="panel">
              <div class="skeleton-line" style=${{ width: '60%' }} />
              <div class="skeleton-line" style=${{ width: '95%' }} />
              <div class="skeleton-line" style=${{ width: '88%' }} />
              <div class="skeleton-line" style=${{ width: '75%' }} />
            </div>
          `}

          ${!loading && summary && html`
            <div class="panel">
              <div style=${{ display: 'flex', justifyContent: 'flex-end', gap: '8px', marginBottom: '12px' }}>
                <button
                  type="button"
                  class="btn-secondary"
                  onClick=${() => { navigator.clipboard.writeText(summary); notify('Summary copied.', 'success'); }}
                >
                  <${Copy} size=${14} strokeWidth=${1.75} />
                  Copy
                </button>
                <button type="button" class="btn-secondary" onClick=${downloadMd}>
                  <${Download} size=${14} strokeWidth=${1.75} />
                  Download .md
                </button>
              </div>
              <div class="markdown-body">
                <${ReactMarkdown}>${summary}<//>
              </div>
            </div>
          `}
        </div>
      `}
    </div>
  `;
}
