import React, { useState, useRef, useEffect } from 'react';
import htm from 'htm';
import { KeyRound, Sun, Moon, Eye, EyeOff, Menu, ExternalLink } from 'lucide-react';

const html = htm.bind(React.createElement);

const TABS = [
  { id: 'chat', label: 'Chat' },
  { id: 'documents', label: 'Documents' },
  { id: 'summary', label: 'Summary' },
  { id: 'evaluation', label: 'Evaluation' },
  { id: 'experiments', label: 'Experiments' },
  { id: 'demo', label: 'Demo' },
  { id: 'how-it-works', label: 'How it works' }
];

export function Header({
  activeTab,
  onSelectTab,
  theme,
  onToggleTheme,
  keyStatus,
  apiKeyValue,
  onSaveKey,
  onTestKey,
  onToggleSidebar,
  keyPopoverOpen,
  setKeyPopoverOpen
}) {
  const [draftKey, setDraftKey] = useState(apiKeyValue || '');
  const [showKey, setShowKey] = useState(false);
  const [testing, setTesting] = useState(false);
  const [saving, setSaving] = useState(false);
  const [keyError, setKeyError] = useState('');
  const popoverRef = useRef(null);

  useEffect(() => {
    setDraftKey(apiKeyValue || '');
  }, [apiKeyValue]);

  useEffect(() => {
    function handleOutside(e) {
      if (keyPopoverOpen && popoverRef.current && !popoverRef.current.contains(e.target)) {
        setKeyPopoverOpen(false);
      }
    }
    document.addEventListener('mousedown', handleOutside);
    return () => document.removeEventListener('mousedown', handleOutside);
  }, [keyPopoverOpen, setKeyPopoverOpen]);

  async function handleSave() {
    if (!draftKey.trim()) {
      setKeyError('Enter a Gemini API key first.');
      return;
    }
    setKeyError('');
    setSaving(true);
    try {
      await onSaveKey(draftKey.trim());
    } catch (err) {
      setKeyError(err.message);
    } finally {
      setSaving(false);
    }
  }

  async function handleTest() {
    setKeyError('');
    setTesting(true);
    try {
      await onTestKey(draftKey.trim());
    } catch (err) {
      setKeyError(err.message);
    } finally {
      setTesting(false);
    }
  }

  return html`
    <header class="topbar">
      <div class="topbar-left">
        <button
          type="button"
          class="btn-icon mobile-only"
          onClick=${onToggleSidebar}
          aria-label="Toggle documents sidebar"
        >
          <${Menu} size=${16} strokeWidth=${1.75} />
        </button>
        <span class="app-title">DocAsk</span>
        <nav class="nav-tabs" aria-label="Primary navigation">
          ${TABS.map(t => html`
            <button
              key=${t.id}
              type="button"
              class="nav-tab ${activeTab === t.id ? 'active' : ''}"
              aria-current=${activeTab === t.id ? 'page' : undefined}
              onClick=${() => onSelectTab(t.id)}
            >
              ${t.label}
            </button>
          `)}
        </nav>
      </div>

      <div class="topbar-right" ref=${popoverRef}>
        <button
          type="button"
          class="key-btn"
          aria-expanded=${keyPopoverOpen}
          onClick=${() => setKeyPopoverOpen(!keyPopoverOpen)}
        >
          <span class="key-dot ${keyStatus.configured ? 'ok' : 'warn'}" />
          <${KeyRound} size=${14} strokeWidth=${1.75} />
          <span>Gemini key: ${keyStatus.configured ? 'Connected' : 'Not connected'}</span>
        </button>

        <button
          type="button"
          class="btn-icon"
          onClick=${onToggleTheme}
          aria-label=${theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
          title=${theme === 'dark' ? 'Light theme' : 'Dark theme'}
        >
          <${theme === 'dark' ? Sun : Moon} size=${16} strokeWidth=${1.75} />
        </button>

        ${keyPopoverOpen && html`
          <div class="popover" role="dialog" aria-label="Gemini API key settings">
            <div style=${{ fontWeight: 600, marginBottom: '8px' }}>Gemini API key</div>
            <div style=${{ position: 'relative', display: 'flex', gap: '6px', marginBottom: '8px' }}>
              <input
                type=${showKey ? 'text' : 'password'}
                class="input-control"
                aria-label="Gemini API key input"
                placeholder="AIza..."
                value=${draftKey}
                onInput=${e => { setDraftKey(e.target.value); setKeyError(''); }}
              />
              <button
                type="button"
                class="btn-secondary"
                onClick=${() => setShowKey(!showKey)}
                aria-label=${showKey ? 'Hide API key' : 'Show API key'}
              >
                <${showKey ? EyeOff : Eye} size=${16} strokeWidth=${1.75} />
              </button>
            </div>
            ${keyError && html`<div class="field-error" style=${{ marginBottom: '8px' }}>${keyError}</div>`}
            <div style=${{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px' }}>
              <a
                href="https://aistudio.google.com/app/apikey"
                target="_blank"
                rel="noreferrer"
                style=${{ fontSize: '12px', color: 'var(--accent)', display: 'inline-flex', alignItems: 'center', gap: '4px', textDecoration: 'none' }}
              >
                Get a key <${ExternalLink} size=${12} strokeWidth=${1.75} />
              </a>
              <div style=${{ display: 'flex', gap: '6px' }}>
                <button type="button" class="btn-secondary" onClick=${handleTest} disabled=${testing}>
                  ${testing ? 'Testing...' : 'Test'}
                </button>
                <button type="button" class="btn-primary" onClick=${handleSave} disabled=${saving}>
                  ${saving ? 'Saving...' : 'Save'}
                </button>
              </div>
            </div>
          </div>
        `}
      </div>
    </header>
  `;
}
