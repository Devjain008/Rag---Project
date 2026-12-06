import React, { useState, useRef, useEffect } from 'react';
import htm from 'htm';
import ReactMarkdown from 'react-markdown';
import {
  Send,
  Copy,
  RotateCcw,
  ThumbsUp,
  ThumbsDown,
  FileText,
  X,
  SlidersHorizontal,
  Activity
} from 'lucide-react';

const html = htm.bind(React.createElement);

function highlightText(text, keywords = []) {
  if (!text || !keywords || keywords.length === 0) return text;
  const clean = keywords.map(k => k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).filter(Boolean);
  if (clean.length === 0) return text;
  const re = new RegExp(`(${clean.join('|')})`, 'gi');
  return text.split(re).map((part, idx) =>
    re.test(part) ? html`<mark key=${idx} class="hl">${part}</mark>` : part
  );
}

export function CitationChip({ chunk, onOpen }) {
  const label = `${chunk.file || chunk.source || 'Document'} - p. ${chunk.page || 1}`;
  return html`
    <button type="button" class="citation-chip" onClick=${() => onOpen(chunk)}>
      <${FileText} size=${12} strokeWidth=${1.75} />
      <span>${label}</span>
    </button>
  `;
}

export function SourceDrawer({ chunk, onClose }) {
  if (!chunk) return null;
  return html`
    <div class="drawer-backdrop" onClick=${onClose}>
      <div class="drawer" role="dialog" aria-label="Source passage" onClick=${e => e.stopPropagation()}>
        <div style=${{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
          <h2 style=${{ fontSize: '16px', fontWeight: 600 }}>Source passage</h2>
          <button type="button" class="btn-icon" onClick=${onClose} aria-label="Close source drawer">
            <${X} size=${16} strokeWidth=${1.75} />
          </button>
        </div>

        <div style=${{ fontSize: '14px', color: 'var(--text-secondary)', marginBottom: '12px' }}>
          ${chunk.file || chunk.source} · Page ${chunk.page || 1}
          ${chunk.rank != null ? ` · Rank #${chunk.rank}` : ''}
        </div>

        ${(chunk.semanticScore != null || chunk.bm25Score != null || chunk.fusedScore != null) && html`
          <div style=${{ display: 'flex', gap: '12px', fontSize: '12px', color: 'var(--text-secondary)', marginBottom: '16px', flexWrap: 'wrap' }}>
            ${chunk.semanticScore != null && html`<span>Semantic: ${(chunk.semanticScore * 100).toFixed(0)}%</span>`}
            ${chunk.bm25Score != null && html`<span>Keyword: ${(chunk.bm25Score * 100).toFixed(0)}%</span>`}
            ${chunk.fusedScore != null && html`<span>Combined: ${(chunk.fusedScore * 100).toFixed(0)}%</span>`}
            ${chunk.rerankScore != null && html`<span>Rerank: ${(chunk.rerankScore * 100).toFixed(0)}%</span>`}
          </div>
        `}

        <div class="panel" style=${{ padding: '14px', whiteSpace: 'pre-wrap' }}>
          ${highlightText(chunk.text || chunk.content, chunk.matchedKeywords)}
        </div>
      </div>
    </div>
  `;
}

export function Message({
  message,
  onSelectCitation,
  onInspectTrace,
  onCopy,
  onRegenerate,
  onFollowUp,
  onFeedback
}) {
  const [expanded, setExpanded] = useState(false);

  if (message.role === 'user') {
    return html`<div class="msg-user">${message.content}</div>`;
  }

  const isRefusal =
    message.metrics?.quality?.refused ||
    (message.content || '').toLowerCase().includes('does not contain information to answer');

  const sources = Array.isArray(message.sources) ? message.sources : [];
  const followUps = Array.isArray(message.followUps) ? message.followUps : [];
  const totalMs = message.metrics?.latency?.total;
  const modeUsed = message.metrics?.retrieval?.mode;
  const faithful = message.metrics?.quality?.faithfulness;
  const relevancy = message.metrics?.quality?.answerRelevancy;
  const hasFooterData = totalMs != null && modeUsed;

  const footerParts = [];
  if (totalMs != null) footerParts.push(`${(totalMs / 1000).toFixed(2)} s`);
  if (sources.length > 0) footerParts.push(`${sources.length} ${sources.length === 1 ? 'source' : 'sources'}`);
  if (modeUsed) footerParts.push(modeUsed);

  return html`
    <div class="msg-assistant">
      ${message.wasRewritten && message.rewrittenQuery && html`
        <div style=${{ fontSize: '12px', color: 'var(--text-secondary)', marginBottom: '6px' }}>
          Searched for: <em>${message.rewrittenQuery}</em>
        </div>
      `}

      ${isRefusal ? html`
        <div class="msg-refusal">
          <div class="markdown-body">
            <${ReactMarkdown}>${message.content}<//>
          </div>
          <div style=${{ fontSize: '14px', color: 'var(--text-secondary)', marginTop: '6px' }}>
            Try rephrasing or select a different document.
          </div>
        </div>
      ` : html`
        <div class="markdown-body">
          ${message.content
            ? html`<${ReactMarkdown}>${message.content}<//>`
            : html`<div style=${{ color: 'var(--text-secondary)' }}>Generating answer...</div>`}
        </div>
      `}

      ${sources.length > 0 && html`
        <div class="citation-row">
          ${sources.map((c, idx) => html`
            <${CitationChip} key=${c.chunkId || idx} chunk=${c} onOpen=${onSelectCitation} />
          `)}
        </div>
      `}

      ${followUps.length > 0 && html`
        <div style=${{ display: 'flex', flexWrap: 'wrap', gap: '6px', marginTop: '10px' }}>
          ${followUps.map((fu, idx) => html`
            <button key=${idx} type="button" class="btn-secondary" style=${{ fontSize: '12px', padding: '4px 10px' }} onClick=${() => onFollowUp(fu)}>
              ${fu}
            </button>
          `)}
        </div>
      `}

      ${message.content && html`
        <div style=${{ display: 'flex', alignItems: 'center', gap: '6px', marginTop: '8px', flexWrap: 'wrap' }}>
          <button type="button" class="btn-icon" onClick=${() => onCopy(message.content)} aria-label="Copy answer" title="Copy">
            <${Copy} size=${14} strokeWidth=${1.75} />
          </button>
          ${message.question && html`
            <button type="button" class="btn-icon" onClick=${() => onRegenerate(message.question)} aria-label="Regenerate answer" title="Regenerate">
              <${RotateCcw} size=${14} strokeWidth=${1.75} />
            </button>
          `}
          <button type="button" class="btn-icon" onClick=${() => onFeedback(message, 'up')} aria-label="Helpful" title="Helpful">
            <${ThumbsUp} size=${14} strokeWidth=${1.75} />
          </button>
          <button type="button" class="btn-icon" onClick=${() => onFeedback(message, 'down')} aria-label="Not helpful" title="Not helpful">
            <${ThumbsDown} size=${14} strokeWidth=${1.75} />
          </button>
          ${message.traceId && html`
            <button type="button" class="btn-secondary" style=${{ fontSize: '12px', padding: '3px 8px' }} onClick=${() => onInspectTrace(message.traceId)}>
              <${Activity} size=${12} strokeWidth=${1.75} />
              Trace
            </button>
          `}
          ${faithful != null && html`
            <span class="step-tag">Faithfulness ${(faithful * 100).toFixed(0)}%</span>
          `}
          ${relevancy != null && html`
            <span class="step-tag">Relevancy ${(relevancy * 100).toFixed(0)}%</span>
          `}
          ${message.cached && html`
            <span class="step-tag done">Cached (saved ${message.latencySavedMs || 0}ms)</span>
          `}
        </div>
      `}

      ${hasFooterData && html`
        <div class="quiet-footer">
          <button type="button" class="quiet-footer-btn" onClick=${() => setExpanded(!expanded)}>
            ${footerParts.join(' - ')} ${sources.length > 0 ? (expanded ? ' (hide details)' : ' (details)') : ''}
          </button>

          ${expanded && sources.length > 0 && html`
            <div style=${{ marginTop: '8px', overflowX: 'auto' }}>
              <table class="data-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Source</th>
                    <th>Semantic</th>
                    <th>Keyword</th>
                    <th>Combined</th>
                    <th>Used</th>
                  </tr>
                </thead>
                <tbody>
                  ${sources.map((s, idx) => html`
                    <tr key=${s.chunkId || idx} style=${{ cursor: 'pointer' }} onClick=${() => onSelectCitation(s)}>
                      <td>${s.rank ?? idx + 1}</td>
                      <td>${s.file || s.source}, p.${s.page || 1}</td>
                      <td>${s.semanticScore != null ? `${(s.semanticScore * 100).toFixed(0)}%` : '-'}</td>
                      <td>${s.bm25Score != null ? `${(s.bm25Score * 100).toFixed(0)}%` : '-'}</td>
                      <td>${s.fusedScore != null ? `${(s.fusedScore * 100).toFixed(0)}%` : '-'}</td>
                      <td>${s.used === false ? 'No' : 'Yes'}</td>
                    </tr>
                  `)}
                </tbody>
              </table>
            </div>
          `}
        </div>
      `}
    </div>
  `;
}

export function ChatView({
  documents,
  scopedDocIds,
  keyConfigured,
  messages,
  streaming,
  onSendQuery,
  onClearChat,
  onFeedback,
  onInspectTrace,
  onGoUpload,
  onOpenKeyPopover,
  notify
}) {
  const [input, setInput] = useState('');
  const [showOptions, setShowOptions] = useState(false);
  const [mode, setMode] = useState('hybrid');
  const [topK, setTopK] = useState(5);
  const [rerank, setRerank] = useState(false);
  const [multiQuery, setMultiQuery] = useState(false);
  const [style, setStyle] = useState('simple');
  const [marks, setMarks] = useState(5);
  const [language, setLanguage] = useState('english');
  const [pageMin, setPageMin] = useState('');
  const [pageMax, setPageMax] = useState('');
  const [selectedChunk, setSelectedChunk] = useState(null);
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, streaming]);

  const canAsk = documents.length > 0 && keyConfigured && !streaming;

  const examples = documents.length > 0
    ? [
        `Summarize the key points in ${documents[0].filename}`,
        'What does ERR-4096 mean?',
        'What is the average waiting time under SJF?'
      ]
    : [];

  function submit(questionOverride = null) {
    const q = (questionOverride ?? input).trim();
    if (!q || !canAsk) return;
    if (!questionOverride) setInput('');
    onSendQuery({
      question: q,
      mode,
      topK: Number(topK),
      rerank,
      multiQuery,
      style,
      marks: Number(marks),
      language,
      pageMin: pageMin ? Number(pageMin) : null,
      pageMax: pageMax ? Number(pageMax) : null
    });
  }

  return html`
    <div class="chat-wrapper">
      <div style=${{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px', flexWrap: 'wrap', gap: '8px' }}>
        <div style=${{ fontSize: '14px', color: 'var(--text-secondary)' }}>
          ${scopedDocIds.length > 0
            ? `Searching ${scopedDocIds.length} selected ${scopedDocIds.length === 1 ? 'document' : 'documents'}`
            : `Searching all ${documents.length} ${documents.length === 1 ? 'document' : 'documents'}`}
        </div>
        <div style=${{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          <select class="input-control" style=${{ width: 'auto', padding: '5px 8px', fontSize: '13px' }} value=${style} onChange=${e => setStyle(e.target.value)} aria-label="Answer style">
            <option value="simple">Simple</option>
            <option value="detailed">Detailed</option>
            <option value="step-by-step">Step-by-step</option>
            <option value="exam">Exam answer</option>
          </select>
          ${style === 'exam' && html`
            <select class="input-control" style=${{ width: 'auto', padding: '5px 8px', fontSize: '13px' }} value=${marks} onChange=${e => setMarks(Number(e.target.value))} aria-label="Exam marks">
              <option value="2">2 marks</option>
              <option value="5">5 marks</option>
              <option value="10">10 marks</option>
            </select>
          `}
          <select class="input-control" style=${{ width: 'auto', padding: '5px 8px', fontSize: '13px' }} value=${language} onChange=${e => setLanguage(e.target.value)} aria-label="Answer language">
            <option value="english">English</option>
            <option value="hindi">Hindi</option>
            <option value="hinglish">Hinglish</option>
          </select>
          <button type="button" class="btn-secondary" onClick=${() => setShowOptions(!showOptions)}>
            <${SlidersHorizontal} size=${14} strokeWidth=${1.75} />
            Options
          </button>
          ${messages.length > 0 && html`
            <button type="button" class="btn-secondary" onClick=${onClearChat}>Clear chat</button>
          `}
        </div>
      </div>

      ${showOptions && html`
        <div class="panel" style=${{ marginBottom: '12px', padding: '12px 16px', display: 'flex', gap: '16px', flexWrap: 'wrap', alignItems: 'center' }}>
          <div>
            <label class="field-label" style=${{ fontSize: '12px', marginBottom: '4px' }} for="chat-mode">Search mode</label>
            <select id="chat-mode" class="input-control" style=${{ width: 'auto', padding: '6px 10px' }} value=${mode} onChange=${e => setMode(e.target.value)}>
              <option value="hybrid">Hybrid</option>
              <option value="semantic">Semantic</option>
              <option value="keyword">Keyword</option>
            </select>
          </div>
          <div>
            <label class="field-label" style=${{ fontSize: '12px', marginBottom: '4px' }} for="chat-topk">Sources: ${topK}</label>
            <input id="chat-topk" type="range" min="1" max="10" value=${topK} onInput=${e => setTopK(Number(e.target.value))} />
          </div>
          <div>
            <label class="field-label" style=${{ fontSize: '12px', marginBottom: '4px' }} for="page-min">Page range</label>
            <div style=${{ display: 'flex', gap: '4px', alignItems: 'center' }}>
              <input id="page-min" type="number" min="1" placeholder="Min" class="input-control" style=${{ width: '68px', padding: '5px 8px' }} value=${pageMin} onInput=${e => setPageMin(e.target.value)} />
              <span>-</span>
              <input aria-label="Max page" type="number" min="1" placeholder="Max" class="input-control" style=${{ width: '68px', padding: '5px 8px' }} value=${pageMax} onInput=${e => setPageMax(e.target.value)} />
            </div>
          </div>
          <label style=${{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '14px', cursor: 'pointer', marginTop: '16px' }}>
            <input type="checkbox" checked=${rerank} onChange=${e => setRerank(e.target.checked)} style=${{ accentColor: 'var(--accent)' }} />
            Rerank
          </label>
          <label style=${{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '14px', cursor: 'pointer', marginTop: '16px' }}>
            <input type="checkbox" checked=${multiQuery} onChange=${e => setMultiQuery(e.target.checked)} style=${{ accentColor: 'var(--accent)' }} />
            Multi-query
          </label>
        </div>
      `}

      <div class="chat-messages" aria-live="polite">
        ${messages.length === 0 && html`
          <div class="panel">
            <h2 style=${{ fontSize: '16px', fontWeight: 600, marginBottom: '6px' }}>Ask about your documents</h2>
            ${documents.length === 0 ? html`
              <div>
                <p style=${{ color: 'var(--text-secondary)', marginBottom: '12px' }}>
                  You need at least one document in your library before asking questions.
                </p>
                <button type="button" class="btn-primary" onClick=${onGoUpload}>Upload a document</button>
              </div>
            ` : !keyConfigured ? html`
              <div>
                <p style=${{ color: 'var(--text-secondary)', marginBottom: '12px' }}>
                  Add your Gemini API key to start asking questions.
                </p>
                <button type="button" class="btn-primary" onClick=${onOpenKeyPopover}>Connect Gemini key</button>
              </div>
            ` : html`
              <div>
                <p style=${{ color: 'var(--text-secondary)', marginBottom: '12px' }}>
                  Try one of these questions or write your own below.
                </p>
                <div style=${{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
                  ${examples.map((ex, i) => html`
                    <button key=${i} type="button" class="btn-secondary" onClick=${() => submit(ex)}>
                      ${ex}
                    </button>
                  `)}
                </div>
              </div>
            `}
          </div>
        `}

        ${messages.map((m, idx) => html`
          <${Message}
            key=${m.messageId || idx}
            message=${m}
            onSelectCitation=${setSelectedChunk}
            onInspectTrace=${onInspectTrace}
            onCopy=${text => { navigator.clipboard.writeText(text); notify('Copied to clipboard.', 'success'); }}
            onRegenerate=${q => submit(q)}
            onFollowUp=${q => submit(q)}
            onFeedback=${onFeedback}
          />
        `)}
        <div ref=${endRef} />
      </div>

      <div class="composer">
        <textarea
          rows="2"
          aria-label="Ask a question"
          disabled=${!canAsk}
          placeholder=${
            documents.length === 0
              ? 'Upload a document first to ask questions.'
              : !keyConfigured
                ? 'Connect your Gemini key in the top bar to ask questions.'
                : 'Ask a question... (Enter to send, Shift+Enter for new line)'
          }
          value=${input}
          onInput=${e => setInput(e.target.value)}
          onKeyDown=${e => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault();
              submit();
            }
          }}
        />
        <div style=${{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span style=${{ fontSize: '12px', color: 'var(--text-secondary)' }}>
            ${documents.length === 0
              ? 'No documents uploaded.'
              : !keyConfigured
                ? 'Gemini key not connected.'
                : 'Answers are grounded in your uploaded documents.'}
          </span>
          <button type="button" class="btn-primary" disabled=${!canAsk || !input.trim()} onClick=${() => submit()}>
            <${Send} size=${14} strokeWidth=${1.75} />
            ${streaming ? 'Working...' : 'Send'}
          </button>
        </div>
      </div>

      <${SourceDrawer} chunk=${selectedChunk} onClose=${() => setSelectedChunk(null)} />
    </div>
  `;
}
