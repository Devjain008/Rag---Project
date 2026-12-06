/**
 * Centralized API client used by all frontend components.
 * - Uses configurable base URL (window.__API_BASE_URL__ or relative /api proxy)
 * - Checks Content-Type before calling response.json()
 * - Surfaces readable errors when HTML or non-JSON is returned
 */

export function getApiBaseUrl() {
  if (typeof window !== 'undefined' && window.__API_BASE_URL__) {
    return String(window.__API_BASE_URL__).replace(/\/+$/, '');
  }
  return '';
}

export async function apiRequest(path, options = {}) {
  const baseUrl = getApiBaseUrl();
  const url = path.startsWith('http') ? path : `${baseUrl}${path}`;

  const res = await fetch(url, options);
  const contentType = (res.headers.get('content-type') || '').toLowerCase();

  if (!contentType.includes('application/json')) {
    const rawText = await res.text();
    const snippet = rawText.replace(/\s+/g, ' ').slice(0, 140);
    const isHtml = contentType.includes('text/html') || rawText.trimStart().startsWith('<');
    const hint = isHtml ? ' API returned HTML. Check API URL/proxy.' : '';
    throw new Error(`HTTP ${res.status} (${contentType || 'unknown'}): ${snippet}.${hint}`);
  }

  const payload = await res.json();

  if (!res.ok || payload?.ok === false) {
    const msg = payload?.error?.message || payload?.error || `Request failed with status ${res.status}`;
    const err = new Error(msg);
    err.status = res.status;
    err.code = payload?.error?.code;
    throw err;
  }

  return payload?.ok === true ? payload.data : payload;
}

export async function apiStreamQuery(body, { onToken, onDone } = {}) {
  const baseUrl = getApiBaseUrl();
  const res = await fetch(`${baseUrl}/api/query`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...body, stream: true })
  });

  const contentType = (res.headers.get('content-type') || '').toLowerCase();
  if (!res.ok || contentType.includes('application/json') || contentType.includes('text/html')) {
    if (contentType.includes('application/json')) {
      const payload = await res.json();
      throw new Error(payload?.error?.message || `Query failed (${res.status})`);
    }
    const raw = await res.text();
    const snippet = raw.replace(/\s+/g, ' ').slice(0, 140);
    throw new Error(`HTTP ${res.status}: ${snippet}. API returned HTML. Check API URL/proxy.`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const events = buffer.split('\n\n');
    buffer = events.pop() || '';

    for (const ev of events) {
      const lines = ev.split('\n');
      const eventLine = lines.find(l => l.startsWith('event:'));
      const dataLine = lines.find(l => l.startsWith('data:'));
      if (!eventLine || !dataLine) continue;

      const name = eventLine.replace('event:', '').trim();
      const data = JSON.parse(dataLine.replace('data:', '').trim());
      if (name === 'token' && onToken) onToken(data.token);
      else if (name === 'done' && onDone) onDone(data);
      else if (name === 'error') throw new Error(data?.error?.message || data?.error || 'Stream error');
    }
  }
}

export const api = {
  getDocuments: () => apiRequest('/api/documents'),
  deleteDocument: id => apiRequest(`/api/documents/${id}`, { method: 'DELETE' }),
  ingestFiles: formData => apiRequest('/api/ingest/files', { method: 'POST', body: formData }),
  ingestUrlOrText: body =>
    apiRequest('/api/ingest/url', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    }),
  summarize: docId => apiRequest(`/api/summarize/${docId}`, { method: 'POST' }),
  getChatHistory: () => apiRequest('/api/chat-history'),
  clearChatHistory: () => apiRequest('/api/chat-history', { method: 'DELETE' }),
  sendFeedback: body =>
    apiRequest('/api/feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    }),
  getKeyStatus: () => apiRequest('/api/config/key'),
  saveKey: apiKey =>
    apiRequest('/api/config/key', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ apiKey })
    }),
  testKey: apiKey =>
    apiRequest('/api/config/test', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(apiKey ? { apiKey } : {})
    }),
  getHealth: () => apiRequest('/api/health'),
  getEvalResults: () => apiRequest('/api/eval/results'),
  getExperimentsResults: () => apiRequest('/api/experiments/results'),
  applyExperimentConfig: config =>
    apiRequest('/api/experiments/apply-config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ config })
    }),
  getBenchmarksResults: () => apiRequest('/api/benchmarks/results'),
  getSettings: () => apiRequest('/api/config/settings'),
  getTraces: () => apiRequest('/api/traces'),
  getTraceById: id => apiRequest(`/api/traces/${id}`),
  compareModes: body =>
    apiRequest('/api/compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    }),
  streamQuery: apiStreamQuery
};
