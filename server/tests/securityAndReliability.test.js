import { describe, it, expect, beforeAll, afterAll, afterEach, vi } from 'vitest';
import request from 'supertest';
import PDFDocument from 'pdfkit';
import { installGeminiFetchMock } from './fixtures/mockGeminiFetch.js';

vi.mock('@google/generative-ai', () => ({
  GoogleGenerativeAI: class {
    getGenerativeModel() {
      return {
        generateContent: async prompt => {
          const text = String(prompt || '');
          if (text.includes('QUANTUM_LATTICE_7742')) {
            return { response: { text: () => 'Section summary including QUANTUM_LATTICE_7742.' } };
          }
          if (text.includes('Combine these section summaries')) {
            return { response: { text: () => 'Combined Executive Summary: Key fact QUANTUM_LATTICE_7742.' } };
          }
          if (text.includes('Section Summary')) {
            return { response: { text: () => 'General section summary.' } };
          }
          if (text.includes('Faithfulness judge')) {
            return { response: { text: () => '{"faithfulness": 0.95, "supported": 1, "total": 1, "reason": "Supported"}' } };
          }
          if (text.includes('Relevancy judge')) {
            return { response: { text: () => '{"relevancy": 0.94, "reason": "Relevant"}' } };
          }
          if (text.includes('lossless compression')) {
            return {
              response: {
                text: () => JSON.stringify({
                  answerable: true,
                  answer: 'There is no information loss during lossless compression.',
                  citations: [{ index: 0, page: 1 }]
                }),
                usageMetadata: { promptTokenCount: 80, candidatesTokenCount: 20 }
              }
            };
          }
          return {
            response: {
              text: () => JSON.stringify({
                answerable: true,
                answer: 'Grounded test answer.',
                citations: [{ index: 0, page: 1 }]
              }),
              usageMetadata: { promptTokenCount: 60, candidatesTokenCount: 15 }
            }
          };
        }
      };
    }
  }
}));

import { createApp } from '../src/app.js';
import { vectorStore } from '../src/vectorstore/index.js';
import { BM25Index } from '../src/vectorstore/bm25.js';
import { WebLoader } from '../src/loaders/webLoader.js';
import { DocumentSummarizer } from '../src/rag/summarizer.js';
import { DocumentModel } from '../src/models/Document.js';
import { ChunkModel } from '../src/models/Chunk.js';
import { env } from '../src/config/env.js';
import { startTestMongo, stopTestMongo } from './fixtures/mongoTestHelper.js';

const ADMIN_TOKEN = 'test-admin-secret';
let app;

beforeAll(async () => {
  installGeminiFetchMock();
  process.env.GEMINI_API_KEY = 'test-gemini-key';
  env.ADMIN_TOKEN = ADMIN_TOKEN;
  await startTestMongo();
  await vectorStore.initFromDatabase();
  app = createApp();
}, 30000);

afterAll(async () => {
  await stopTestMongo();
});

afterEach(async () => {
  const docs = await DocumentModel.find({});
  for (const d of docs) {
    await DocumentModel.deleteOne({ documentId: d.documentId });
    await ChunkModel.deleteByDocumentId(d.documentId);
    vectorStore.removeDocument(d.documentId);
  }
});

describe('Security, Storage, Summary, Guardrail & Multilingual Tests', () => {
  it('summarizes a 100-page synthetic doc via map-reduce and retains unique fact on page 100', async () => {
    const chunks = [];
    for (let p = 1; p <= 100; p++) {
      const fact = p === 100 ? ' Unique final fact: QUANTUM_LATTICE_7742.' : '';
      chunks.push({
        chunkId: `c_${p}`,
        page: p,
        content: `Page ${p} technical specification covering distributed consensus and storage engines.${fact}`
      });
    }
    const summarizer = new DocumentSummarizer({ apiKey: 'test-gemini-key' });
    const result = await summarizer.summarize(chunks, '100-Page Spec', { apiKey: 'test-gemini-key' });

    expect(result.sectionsProcessed).toBeGreaterThanOrEqual(2);
    expect(Array.isArray(result.sectionSummaries)).toBe(true);
    expect(result.sectionSummaries.some(s => s.pageRange.endsWith('-100') || s.pageRange.includes('100'))).toBe(true);
    expect(result.summary).toContain('QUANTUM_LATTICE_7742');
  });

  it('ingests a 400-page generated PDF with split Document/Chunk storage and GET /documents omits embeddings', async () => {
    const pdfBuffer = await new Promise((resolve, reject) => {
      const doc = new PDFDocument({ autoFirstPage: false });
      const bufs = [];
      doc.on('data', b => bufs.push(b));
      doc.on('end', () => resolve(Buffer.concat(bufs)));
      doc.on('error', reject);
      for (let p = 1; p <= 400; p++) {
        doc.addPage();
        doc.text(`Synthetic 400-page benchmark page ${p} with topic index ${p * 7}.`);
      }
      doc.end();
    });

    const up = await request(app)
      .post('/api/ingest/files')
      .set('x-owner-id', 'owner-400p')
      .attach('files', pdfBuffer, { filename: 'large_400p.pdf', contentType: 'application/pdf' });

    expect(up.status).toBe(200);
    expect(up.body.data.results[0].pages).toBe(400);
    expect(up.body.data.results[0].chunks).toBe(400);

    const listRes = await request(app).get('/api/documents').set('x-owner-id', 'owner-400p');
    expect(listRes.status).toBe(200);
    expect(listRes.body.data.documents[0].chunks).toBeUndefined();
    expect(listRes.body.data.documents[0].embedding).toBeUndefined();
  }, 20000);

  it('rejects loopback, private IPv4/IPv6, metadata, DNS-to-private, and redirects in WebLoader SSRF guard', async () => {
    await expect(WebLoader.load('http://127.0.0.1:8080/secret')).rejects.toThrow(/Blocked/i);
    await expect(WebLoader.load('http://10.0.0.1/internal')).rejects.toThrow(/Blocked/i);
    await expect(WebLoader.load('http://[::1]:8080/')).rejects.toThrow(/Blocked/i);
    await expect(WebLoader.load('http://169.254.169.254/latest/meta-data/')).rejects.toThrow(/Blocked/i);

    const mockDnsPrivate = async () => [{ address: '192.168.1.50', family: 4 }];
    await expect(
      WebLoader.load('https://evil.example.com/', { dnsLookup: mockDnsPrivate })
    ).rejects.toThrow(/Blocked/i);

    const mockDnsPublic = async () => [{ address: '93.184.216.34', family: 4 }];
    const mockRedirectToLocal = {
      get: async () => ({
        status: 302,
        headers: { location: 'http://127.0.0.1/admin' },
        data: ''
      })
    };
    await expect(
      WebLoader.load('https://public.example.com/', { dnsLookup: mockDnsPublic, httpClient: mockRedirectToLocal })
    ).rejects.toThrow(/Blocked/i);
  });

  it('enforces ownerId isolation across documents (404 for cross-owner) and ADMIN_TOKEN (401)', async () => {
    const up = await request(app)
      .post('/api/ingest/url')
      .set('x-owner-id', 'owner-a')
      .send({ title: 'Secret Note', content: 'Owner A private architecture notes.', source_type: 'text' });
    expect(up.status).toBe(201);
    const docId = up.body.data.document_id;

    const listB = await request(app).get('/api/documents').set('x-owner-id', 'owner-b');
    expect(listB.status).toBe(200);
    expect(listB.body.data.documents).toHaveLength(0);

    const delB = await request(app).delete(`/api/documents/${docId}`).set('x-owner-id', 'owner-b');
    expect(delB.status).toBe(404);

    const tracesNoAuth = await request(app).get('/api/traces');
    expect(tracesNoAuth.status).toBe(401);

    const tracesOk = await request(app).get('/api/traces').set('x-admin-token', ADMIN_TOKEN);
    expect(tracesOk.status).toBe(200);
  });

  it('does NOT refuse a valid structured answer containing the phrase "no information"', async () => {
    const up = await request(app)
      .post('/api/ingest/url')
      .send({
        title: 'Compression Spec',
        content: 'Lossless compression preserves all original bits so there is no information loss.',
        source_type: 'text'
      });
    expect(up.status).toBe(201);
    const docId = up.body.data.document_id;

    const q = await request(app).post('/api/query').send({
      question: 'Does lossless compression lose data?',
      mode: 'keyword',
      documentIds: [docId],
      verify: false
    });
    expect(q.status).toBe(200);
    expect(q.body.data.refused).toBe(false);
    expect(q.body.data.answer).toContain('no information');
  });

  it('skips judge by default (verify=false) and runs judge + followUps when verify=true', async () => {
    const up = await request(app)
      .post('/api/ingest/url')
      .send({
        title: 'Verify Flag Doc',
        content: 'Raft uses randomized election timeouts between 150ms and 300ms.',
        source_type: 'text'
      });
    expect(up.status).toBe(201);
    const docId = up.body.data.document_id;

    const qDefault = await request(app).post('/api/query').send({
      question: 'What election timeout does Raft use?',
      mode: 'hybrid',
      documentIds: [docId]
    });
    expect(qDefault.status).toBe(200);
    expect(qDefault.body.data.refused).toBe(false);
    expect(qDefault.body.data.metrics.quality.judged).toBe(false);

    const qVerified = await request(app).post('/api/query').send({
      question: 'What election timeout does Raft use?',
      mode: 'hybrid',
      documentIds: [docId],
      verify: true
    });
    expect(qVerified.status).toBe(200);
    expect(qVerified.body.data.refused).toBe(false);
    expect(qVerified.body.data.metrics.quality.judged).toBe(true);
    expect(qVerified.body.data.metrics.quality.faithfulness).toBeGreaterThan(0.8);
  });

  it('tokenizes Unicode Devanagari (Hindi) text in BM25 and retrieves matching chunks', () => {
    const bm25 = new BM25Index();
    bm25.addChunk({ chunkId: 'hi_1', documentId: 'd1', content: 'वितरित प्रणाली में सहमति एल्गोरिदम राफ्ट का उपयोग करता है' });
    bm25.addChunk({ chunkId: 'en_1', documentId: 'd2', content: 'Distributed systems use Raft consensus algorithm' });
    const { ranked } = bm25.scoreQuery('सहमति राफ्ट');
    expect(ranked.length).toBeGreaterThanOrEqual(1);
    expect(ranked[0].chunkId).toBe('hi_1');
  });

  it('rejects spoofed PDF without %PDF- magic bytes and binary content disguised as .txt', async () => {
    const fakePdf = await request(app)
      .post('/api/ingest/files')
      .attach('files', Buffer.from('not really a pdf file'), {
        filename: 'spoof.pdf',
        contentType: 'application/pdf'
      });
    expect(fakePdf.status).toBe(200);
    expect(fakePdf.body.data.summary.failed).toBe(1);
    expect(fakePdf.body.data.results[0].error).toMatch(/Invalid PDF file signature/i);

    const fakeTxt = await request(app)
      .post('/api/ingest/files')
      .attach('files', Buffer.from('%PDF-1.4\x00binary'), {
        filename: 'spoof.txt',
        contentType: 'text/plain'
      });
    expect(fakeTxt.status).toBe(200);
    expect(fakeTxt.body.data.summary.failed).toBe(1);
    expect(fakeTxt.body.data.results[0].error).toMatch(/Binary content rejected/i);
  });
});
