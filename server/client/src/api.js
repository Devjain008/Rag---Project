const API_BASE = '/api';

export function getStoredGeminiKey() {
  try {
    return localStorage.getItem('docask_gemini_key') || '';
  } catch {
    return '';
  }
}

export function setStoredGeminiKey(key) {
  try {
    if (key) localStorage.setItem('docask_gemini_key', key.trim());
    else localStorage.removeItem('docask_gemini_key');
  } catch {}
}

export function getStoredOwnerId() {
  try {
    let id = localStorage.getItem('docask_owner_id');
    if (!id) {
      id = `usr_${Math.random().toString(36).slice(2, 10)}`;
      localStorage.setItem('docask_owner_id', id);
    }
    return id;
  } catch {
    return 'default';
  }
}

export function getStoredAdminToken() {
  try {
    return localStorage.getItem('docask_admin_token') || '';
  } catch {
    return '';
  }
}

export function setStoredAdminToken(token) {
  try {
    if (token) localStorage.setItem('docask_admin_token', token.trim());
    else localStorage.removeItem('docask_admin_token');
  } catch {}
}

export function buildHeaders(extra = {}) {
  const headers = { ...extra };
  const key = getStoredGeminiKey();
  if (key) headers['x-gemini-key'] = key;
  const ownerId = getStoredOwnerId();
  if (ownerId) headers['x-owner-id'] = ownerId;
  const adminToken = getStoredAdminToken();
  if (adminToken) headers['x-admin-token'] = adminToken;
  return headers;
}

export async function apiFetch(path, options = {}) {
  const isFormData = options.body instanceof FormData;
  const baseHeaders = isFormData ? {} : { 'Content-Type': 'application/json' };
  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: buildHeaders({ ...baseHeaders, ...(options.headers || {}) })
  });
  const json = await res.json().catch(() => ({ ok: false, error: { message: `HTTP ${res.status}` } }));
  if (!res.ok || json.ok === false) {
    throw new Error(json?.error?.message || `Request failed (${res.status})`);
  }
  return json.data;
}
