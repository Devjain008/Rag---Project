import { describe, it, expect, beforeAll, afterAll, vi } from 'vitest';
import request from 'supertest';

vi.mock('@google/generative-ai', () => ({
  GoogleGenerativeAI: class {
    getGenerativeModel() {
      return {
        generateContent: async () => ({ response: { text: () => 'Mocked answer.' } })
      };
    }
  }
}));

import { createApp } from '../src/app.js';
import { vectorStore } from '../src/vectorstore/index.js';
import { installGeminiFetchMock } from './fixtures/mockGeminiFetch.js';
import { startTestMongo, stopTestMongo } from './fixtures/mongoTestHelper.js';

let app;

beforeAll(async () => {
  installGeminiFetchMock();
  process.env.GEMINI_API_KEY = 'test-gemini-key';
  await startTestMongo();
  await vectorStore.initFromDatabase();
  app = createApp();
}, 30000);

afterAll(async () => {
  await stopTestMongo();
});

describe('API Integration: Ingest -> Query (Guardrail) -> Delete', () => {
  it('ingests text, refuses out-of-scope query with full metrics, and deletes doc', async () => {
    const uniqueText = `Integration test note ${Date.now()}: HNSW graphs achieve logarithmic O(log N) search latency.`;
    const ingestRes = await request(app)
      .post('/api/ingest/url')
      .send({
        title: 'Integration Test Doc',
        content: uniqueText,
        source_type: 'text'
      });

    expect(ingestRes.status).toBe(201);
    expect(ingestRes.body.ok).toBe(true);
    expect(ingestRes.body.data.document_id).toBeTruthy();
    expect(ingestRes.body.data.metrics.chunksCreated).toBeGreaterThanOrEqual(1);

    const docId = ingestRes.body.data.document_id;

    const queryRes = await request(app)
      .post('/api/query')
      .send({
        question: 'What is the capital city of Mars?',
        mode: 'keyword',
        documentIds: [docId],
        verify: false
      });

    expect(queryRes.status).toBe(200);
    expect(queryRes.body.ok).toBe(true);
    expect(queryRes.body.data.refused).toBe(true);
    expect(queryRes.body.data.metrics).toBeDefined();
    expect(queryRes.body.data.metrics.latency.total).toBeGreaterThanOrEqual(0);
    expect(queryRes.body.data.metrics.retrieval.mode).toBe('keyword');

    const delRes = await request(app).delete(`/api/documents/${docId}`);
    expect(delRes.status).toBe(200);
    expect(delRes.body.ok).toBe(true);
  });
});
