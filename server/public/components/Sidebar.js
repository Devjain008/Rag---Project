import React from 'react';
import htm from 'htm';
import { FileText, Globe, File, Trash2, Upload } from 'lucide-react';

const html = htm.bind(React.createElement);

function DocIcon({ type }) {
  if (type === 'url') return html`<${Globe} size=${16} strokeWidth=${1.75} />`;
  if (type === 'pdf') return html`<${FileText} size=${16} strokeWidth=${1.75} />`;
  return html`<${File} size=${16} strokeWidth=${1.75} />`;
}

export function DocumentRow({ doc, selected, onToggleScope, onDelete }) {
  const pagesLabel = doc.num_pages ? `${doc.num_pages}p` : '1p';
  return html`
    <div
      class="doc-row ${selected ? 'selected' : ''}"
      onClick=${() => onToggleScope(doc.document_id)}
      role="checkbox"
      aria-checked=${selected}
      tabIndex=${0}
      onKeyDown=${e => {
        if (e.key === ' ' || e.key === 'Enter') {
          e.preventDefault();
          onToggleScope(doc.document_id);
        }
      }}
    >
      <input
        type="checkbox"
        checked=${selected}
        onChange=${() => {}}
        tabIndex=${-1}
        aria-label=${`Include ${doc.filename} in chat scope`}
        style=${{ marginTop: '3px', accentColor: 'var(--accent)' }}
      />
      <span style=${{ color: 'var(--text-secondary)', marginTop: '2px', flexShrink: 0 }}>
        <${DocIcon} type=${doc.document_type} />
      </span>
      <div class="doc-row-main">
        <div class="doc-row-name" title=${doc.filename}>${doc.filename}</div>
        <div class="doc-row-meta">
          ${pagesLabel} · ${doc.chunk_count} sections
        </div>
      </div>
      <button
        type="button"
        class="btn-icon"
        aria-label=${`Delete ${doc.filename}`}
        onClick=${e => {
          e.stopPropagation();
          onDelete(doc.document_id);
        }}
      >
        <${Trash2} size=${14} strokeWidth=${1.75} />
      </button>
    </div>
  `;
}

export function Sidebar({
  documents,
  loading,
  scopedDocIds,
  onToggleScope,
  onDelete,
  onGoUpload,
  mobileOpen,
  onCloseMobile
}) {
  return html`
    <aside class="sidebar ${mobileOpen ? 'open' : ''}" aria-label="Documents">
      <div class="sidebar-top">
        <span class="sidebar-heading">Documents</span>
        <button
          type="button"
          class="btn-secondary"
          style=${{ padding: '5px 10px', fontSize: '12px' }}
          onClick=${() => { onGoUpload(); onCloseMobile(); }}
        >
          <${Upload} size=${14} strokeWidth=${1.75} />
          Upload
        </button>
      </div>

      <div class="sidebar-list">
        ${loading && html`
          <div style=${{ padding: '8px' }}>
            <div class="skeleton-line" style=${{ height: '42px' }} />
            <div class="skeleton-line" style=${{ height: '42px' }} />
          </div>
        `}

        ${!loading && documents.length === 0 && html`
          <div style=${{ padding: '20px 12px', color: 'var(--text-secondary)', fontSize: '14px' }}>
            <p style=${{ marginBottom: '12px' }}>
              No documents yet. Upload a PDF, text file, or web link to ask questions against it.
            </p>
            <button type="button" class="btn-primary" style=${{ width: '100%' }} onClick=${() => { onGoUpload(); onCloseMobile(); }}>
              Upload a document
            </button>
          </div>
        `}

        ${documents.map(doc => html`
          <${DocumentRow}
            key=${doc.document_id}
            doc=${doc}
            selected=${scopedDocIds.includes(doc.document_id)}
            onToggleScope=${onToggleScope}
            onDelete=${onDelete}
          />
        `)}
      </div>
    </aside>
  `;
}
