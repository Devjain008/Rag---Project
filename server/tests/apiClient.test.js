import { describe, it, expect, vi, afterEach } from 'vitest';
import { apiRequest } from '../public/lib/api.js';

describe('Frontend api.js client', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('throws a readable error when server returns HTML instead of JSON', async () => {
    vi.stubGlobal('fetch', async () => ({
      ok: true,
      status: 200,
      headers: { get: () => 'text/html; charset=utf-8' },
      text: async () => '<!DOCTYPE html><html><body>SPA Fallback</body></html>'
    }));

    await expect(apiRequest('/api/ingest/file')).rejects.toThrow(
      /API returned HTML\. Check API URL\/proxy\./
    );
  });

  it('returns parsed data when ok:true JSON is returned', async () => {
    vi.stubGlobal('fetch', async () => ({
      ok: true,
      status: 200,
      headers: { get: () => 'application/json' },
      json: async () => ({ ok: true, data: { chunks: 5 } })
    }));

    const data = await apiRequest('/api/ingest/file');
    expect(data).toEqual({ chunks: 5 });
  });

  it('throws server error message when ok:false JSON is returned', async () => {
    vi.stubGlobal('fetch', async () => ({
      ok: false,
      status: 415,
      headers: { get: () => 'application/json' },
      json: async () => ({ ok: false, error: { code: 'UNSUPPORTED_MEDIA_TYPE', message: 'Unsupported file type' } })
    }));

    await expect(apiRequest('/api/ingest/file')).rejects.toThrow('Unsupported file type');
  });
});
