import { describe, it, expect, vi, afterEach } from 'vitest';
import { apiFetch } from '../client/src/api.js';

describe('Frontend api.js client', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('throws a readable error when server returns HTML instead of JSON', async () => {
    vi.stubGlobal('fetch', async () => ({
      ok: true,
      status: 200,
      headers: { get: () => 'text/html; charset=utf-8' },
      json: async () => {
        throw new SyntaxError('Unexpected token <');
      }
    }));

    await expect(apiFetch('/ingest/file')).rejects.toThrow(/HTTP 200/);
  });

  it('returns parsed data when ok:true JSON is returned', async () => {
    vi.stubGlobal('fetch', async () => ({
      ok: true,
      status: 200,
      headers: { get: () => 'application/json' },
      json: async () => ({ ok: true, data: { chunks: 5 } })
    }));

    const data = await apiFetch('/ingest/file');
    expect(data).toEqual({ chunks: 5 });
  });

  it('throws server error message when ok:false JSON is returned', async () => {
    vi.stubGlobal('fetch', async () => ({
      ok: false,
      status: 415,
      headers: { get: () => 'application/json' },
      json: async () => ({ ok: false, error: { code: 'UNSUPPORTED_MEDIA_TYPE', message: 'Unsupported file type' } })
    }));

    await expect(apiFetch('/ingest/file')).rejects.toThrow('Unsupported file type');
  });
});
