import React from 'react';
import htm from 'htm';
import { CheckCircle2, AlertCircle, X } from 'lucide-react';

const html = htm.bind(React.createElement);

export function Toast({ toasts, onDismiss }) {
  if (!toasts || toasts.length === 0) return null;

  return html`
    <div class="toast-stack" role="status" aria-live="polite">
      ${toasts.map(t => html`
        <div key=${t.id} class="toast-item ${t.type === 'error' ? 'err' : 'ok'}">
          <${t.type === 'error' ? AlertCircle : CheckCircle2} size=${16} strokeWidth=${1.75} />
          <span style=${{ flex: 1 }}>${t.message}</span>
          <button class="btn-icon" onClick=${() => onDismiss(t.id)} aria-label="Dismiss notification">
            <${X} size=${14} strokeWidth=${1.75} />
          </button>
        </div>
      `)}
    </div>
  `;
}
