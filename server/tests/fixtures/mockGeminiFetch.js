import { vi } from 'vitest';

function hashEmbed(text) {
  const vec = new Array(768).fill(0);
  const tokens = String(text || '').toLowerCase().split(/\s+/).filter(Boolean);
  for (const tok of tokens) {
    let h = 0;
    for (let i = 0; i < tok.length; i++) h = (h * 31 + tok.charCodeAt(i)) | 0;
    vec[Math.abs(h) % 768] += 1;
  }
  const norm = Math.sqrt(vec.reduce((s, v) => s + v * v, 0)) || 1;
  return vec.map(v => v / norm);
}

export function installGeminiFetchMock() {
  vi.stubGlobal('fetch', async (url, options = {}) => {
    const u = String(url);
    if (u.includes('generativelanguage.googleapis.com')) {
      const body = options.body ? JSON.parse(options.body) : {};
      if (u.includes(':batchEmbedContents')) {
        const requests = body.requests || [];
        return {
          ok: true,
          status: 200,
          json: async () => ({
            embeddings: requests.map(r => ({
              values: hashEmbed(r?.content?.parts?.[0]?.text || '')
            }))
          })
        };
      }
      if (u.includes(':embedContent')) {
        const txt = body?.content?.parts?.[0]?.text || '';
        return {
          ok: true,
          status: 200,
          json: async () => ({
            embedding: { values: hashEmbed(txt) }
          })
        };
      }
    }
    throw new Error(`Unexpected fetch in test: ${u}`);
  });
}
