import React, { useState, useRef } from 'react';
import htm from 'htm';
import { Upload, X, FileText, RotateCcw } from 'lucide-react';
import { api } from '../lib/api.js';

const html = htm.bind(React.createElement);

const ALLOWED_EXTS = ['.pdf', '.txt', '.md'];
const MAX_BYTES = 20 * 1024 * 1024;
const MAX_FILES = 10;

function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function Dropzone({ onIngestComplete, notify }) {
  const [mode, setMode] = useState('file'); // 'file' | 'link'
  const [dragging, setDragging] = useState(false);
  const [queue, setQueue] = useState([]); // { id, file, status: 'queued'|'uploading'|'indexed'|'duplicate'|'failed', detail, error }
  const [uploading, setUploading] = useState(false);
  const [fileError, setFileError] = useState('');

  const [linkTitle, setLinkTitle] = useState('');
  const [linkContent, setLinkContent] = useState('');
  const [linkError, setLinkError] = useState('');
  const [linkBusy, setLinkBusy] = useState(false);

  const inputRef = useRef(null);

  function addFiles(fileList) {
    setFileError('');
    const next = [];
    for (const file of Array.from(fileList || [])) {
      if (queue.length + next.length >= MAX_FILES) {
        setFileError(`Maximum ${MAX_FILES} files per batch.`);
        break;
      }
      const nameLower = file.name.toLowerCase();
      const validExt = ALLOWED_EXTS.some(ext => nameLower.endsWith(ext));
      if (!validExt) {
        setFileError(`"${file.name}" is not supported. Use .pdf, .txt, or .md.`);
        continue;
      }
      if (file.size === 0) {
        setFileError(`"${file.name}" is empty.`);
        continue;
      }
      if (file.size > MAX_BYTES) {
        setFileError(`"${file.name}" exceeds the 20 MB limit.`);
        continue;
      }
      next.push({
        id: `${file.name}-${file.size}-${Date.now()}-${Math.random()}`,
        file,
        status: 'queued',
        detail: '',
        error: ''
      });
    }
    if (next.length > 0) {
      setQueue(prev => [...prev, ...next]);
    }
  }

  function removeFile(id) {
    setQueue(prev => prev.filter(item => item.id !== id));
  }

  async function uploadItems(targetIds) {
    const items = queue.filter(q => targetIds.includes(q.id));
    if (items.length === 0 || uploading) return;

    setUploading(true);
    setFileError('');
    setQueue(prev =>
      prev.map(q => targetIds.includes(q.id) ? { ...q, status: 'uploading', error: '', detail: '' } : q)
    );

    try {
      const fd = new FormData();
      for (const item of items) {
        fd.append('files', item.file);
      }

      const data = await api.ingestFiles(fd);
      const results = data.results || [];

      setQueue(prev =>
        prev.map(q => {
          if (!targetIds.includes(q.id)) return q;
          const match = results.find(r => r.fileName === q.file.name);
          if (!match) return { ...q, status: 'failed', error: 'No result returned.' };
          if (match.status === 'indexed') {
            return { ...q, status: 'indexed', detail: `${match.pages}p · ${match.chunks} sections · ${match.ms}ms`, error: '' };
          }
          if (match.status === 'duplicate') {
            return { ...q, status: 'duplicate', detail: 'Already in library', error: '' };
          }
          return { ...q, status: 'failed', error: match.error || 'Failed to process file' };
        })
      );

      const s = data.summary || { indexed: 0, duplicate: 0, failed: 0 };
      if (s.indexed > 0) {
        notify(`Indexed ${s.indexed} ${s.indexed === 1 ? 'file' : 'files'}.`, 'success');
      }
      if (s.duplicate > 0) {
        notify(`${s.duplicate} duplicate ${s.duplicate === 1 ? 'file' : 'files'} skipped.`, 'success');
      }
      if (s.failed > 0) {
        notify(`${s.failed} ${s.failed === 1 ? 'file' : 'files'} failed.`, 'error');
      }

      if (s.indexed > 0) {
        await onIngestComplete({ switchToChat: s.failed === 0 });
      }
    } catch (err) {
      setQueue(prev =>
        prev.map(q => targetIds.includes(q.id) ? { ...q, status: 'failed', error: err.message } : q)
      );
      notify(err.message, 'error');
    } finally {
      setUploading(false);
    }
  }

  function uploadAll() {
    const pending = queue.filter(q => q.status === 'queued' || q.status === 'failed').map(q => q.id);
    uploadItems(pending);
  }

  function retryFailed() {
    const failedIds = queue.filter(q => q.status === 'failed').map(q => q.id);
    uploadItems(failedIds);
  }

  async function handleLinkSubmit(e) {
    e.preventDefault();
    const raw = linkContent.trim();
    if (!raw) {
      setLinkError('Paste a web link or some text.');
      return;
    }
    if ((raw.startsWith('http://') || raw.startsWith('https://')) && raw.includes(' ')) {
      setLinkError('Enter a single valid URL without spaces.');
      return;
    }
    setLinkError('');
    setLinkBusy(true);

    try {
      const data = await api.ingestUrlOrText({
        content: raw,
        title: linkTitle.trim() || undefined
      });
      setLinkTitle('');
      setLinkContent('');
      notify(`Added "${data.filename}" (${data.num_chunks} sections).`, 'success');
      await onIngestComplete({ switchToChat: true });
    } catch (err) {
      setLinkError(err.message);
      notify(err.message, 'error');
    } finally {
      setLinkBusy(false);
    }
  }

  const pendingCount = queue.filter(q => q.status === 'queued' || q.status === 'failed').length;
  const failedCount = queue.filter(q => q.status === 'failed').length;

  return html`
    <div>
      <div class="page-header">
        <h1 class="page-title">Documents</h1>
        <p class="page-subtitle">Upload PDFs, text files, or paste a link.</p>
      </div>

      <div class="segmented" role="tablist" aria-label="Upload method">
        <button
          type="button"
          role="tab"
          aria-selected=${mode === 'file'}
          class="segmented-btn ${mode === 'file' ? 'active' : ''}"
          onClick=${() => setMode('file')}
        >
          Upload file
        </button>
        <button
          type="button"
          role="tab"
          aria-selected=${mode === 'link'}
          class="segmented-btn ${mode === 'link' ? 'active' : ''}"
          onClick=${() => setMode('link')}
        >
          Add link or text
        </button>
      </div>

      ${mode === 'file' ? html`
        <div class="panel">
          <div
            class="dropzone ${dragging ? 'dragging' : ''}"
            tabIndex=${0}
            role="button"
            aria-label="Drop PDF, text, or markdown files here or press Enter to browse"
            onDragEnter=${e => { e.preventDefault(); setDragging(true); }}
            onDragOver=${e => { e.preventDefault(); setDragging(true); }}
            onDragLeave=${e => { e.preventDefault(); setDragging(false); }}
            onDrop=${e => {
              e.preventDefault();
              setDragging(false);
              addFiles(e.dataTransfer.files);
            }}
            onClick=${() => inputRef.current?.click()}
            onKeyDown=${e => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                inputRef.current?.click();
              }
            }}
          >
            <div style=${{ color: 'var(--text-secondary)', marginBottom: '8px' }}>
              <${Upload} size=${20} strokeWidth=${1.75} />
            </div>
            <div style=${{ fontWeight: 500 }}>Drag and drop up to 10 files here, or click to browse</div>
            <div style=${{ color: 'var(--text-secondary)', fontSize: '14px', marginTop: '4px' }}>
              PDF, TXT, or Markdown up to 20 MB each
            </div>
            <input
              ref=${inputRef}
              type="file"
              multiple
              accept=".pdf,.txt,.md"
              style=${{ display: 'none' }}
              onChange=${e => { addFiles(e.target.files); e.target.value = ''; }}
            />
          </div>

          ${fileError && html`<div class="field-error">${fileError}</div>`}

          ${queue.map(item => html`
            <div key=${item.id} class="file-queue-item" data-testid="file-queue-item">
              <div style=${{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px' }}>
                <div style=${{ display: 'flex', alignItems: 'center', gap: '8px', minWidth: 0 }}>
                  <${FileText} size=${16} strokeWidth=${1.75} />
                  <span style=${{ fontWeight: 500, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>${item.file.name}</span>
                  <span style=${{ color: 'var(--text-secondary)', fontSize: '12px' }}>${formatSize(item.file.size)}</span>
                </div>
                <div style=${{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <span
                    class="step-tag ${item.status === 'indexed' || item.status === 'duplicate' ? 'done' : item.status === 'uploading' ? 'active' : ''}"
                    style=${item.status === 'failed' ? { borderColor: 'var(--status-err)', color: 'var(--status-err)' } : undefined}
                  >
                    ${item.status === 'queued'
                      ? 'Queued'
                      : item.status === 'uploading'
                        ? 'Uploading'
                        : item.status === 'indexed'
                          ? 'Indexed'
                          : item.status === 'duplicate'
                            ? 'Duplicate'
                            : 'Failed'}
                  </span>
                  ${!uploading && html`
                    <button type="button" class="btn-icon" aria-label=${`Remove ${item.file.name}`} onClick=${() => removeFile(item.id)}>
                      <${X} size=${14} strokeWidth=${1.75} />
                    </button>
                  `}
                </div>
              </div>

              ${item.detail && html`<div style=${{ fontSize: '12px', color: 'var(--text-secondary)' }}>${item.detail}</div>`}
              ${item.error && html`<div class="field-error" style=${{ marginTop: 0 }}>${item.error}</div>`}
            </div>
          `)}

          <div style=${{ marginTop: '16px', display: 'flex', justifyContent: 'flex-end', gap: '8px' }}>
            ${failedCount > 0 && !uploading && html`
              <button type="button" class="btn-secondary" onClick=${retryFailed}>
                <${RotateCcw} size=${14} strokeWidth=${1.75} />
                Retry failed
              </button>
            `}
            <button
              type="button"
              class="btn-primary"
              disabled=${pendingCount === 0 || uploading}
              onClick=${uploadAll}
            >
              ${uploading ? 'Uploading...' : 'Upload all'}
            </button>
          </div>
        </div>
      ` : html`
        <form class="panel" onSubmit=${handleLinkSubmit}>
          <div style=${{ marginBottom: '16px' }}>
            <label class="field-label" for="link-title">Title (optional)</label>
            <input
              id="link-title"
              type="text"
              class="input-control"
              placeholder="e.g., Q4 Architecture Notes"
              value=${linkTitle}
              onInput=${e => setLinkTitle(e.target.value)}
            />
          </div>
          <div style=${{ marginBottom: '16px' }}>
            <label class="field-label" for="link-body">Web link or text</label>
            <textarea
              id="link-body"
              rows="6"
              class="input-control"
              placeholder="https://... or paste text directly"
              value=${linkContent}
              onInput=${e => { setLinkContent(e.target.value); setLinkError(''); }}
            />
            ${linkError && html`<div class="field-error">${linkError}</div>`}
          </div>

          <div style=${{ display: 'flex', justifyContent: 'flex-end' }}>
            <button type="submit" class="btn-primary" disabled=${linkBusy}>
              ${linkBusy ? 'Adding...' : 'Add to library'}
            </button>
          </div>
        </form>
      `}
    </div>
  `;
}
