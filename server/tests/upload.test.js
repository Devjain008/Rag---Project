import { describe, it, expect, beforeAll, afterAll, afterEach, vi } from 'vitest';
import request from 'supertest';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { buildFixturePdf } from './fixtures/buildFixturePdf.js';

// Mock @google/generative-ai so no live Gemini calls happen during tests
vi.mock('@google/generative-ai', () => {
  return {
    GoogleGenerativeAI: class {
      getGenerativeModel({ model }) {
        if (model.includes('embedding')) {
          return {
            embedContent: async text => {
              const vec = new Array(768).fill(0);
              const tokens = (text || '').toLowerCase().split(/\s+/);
              for (const tok of tokens) {
                let h = 0;
                for (let i = 0; i < tok.length; i++) h = (h * 31 + tok.charCodeAt(i)) | 0;
                vec[Math.abs(h) % 768] += 1;
              }
              return { embedding: { values: vec } };
            }
          };
        }
        return {
          generateContent: async () => ({
            response: { text: () => 'Mocked grounded answer.' }
          })
        };
      }
    }
  };
});

import { createApp } from '../src/app.js';
import { vectorStore } from '../src/vectorstore/index.js';
import { DocumentModel } from '../src/models/Document.js';
import { ChunkModel } from '../src/models/Chunk.js';
import { installGeminiFetchMock } from './fixtures/mockGeminiFetch.js';
import { startTestMongo, stopTestMongo } from './fixtures/mongoTestHelper.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FIXTURE_PDF = path.join(__dirname, 'fixtures/OS_Lab_Manual_Test.pdf');

let app;

beforeAll(async () => {
  installGeminiFetchMock();
  if (!fs.existsSync(FIXTURE_PDF)) {
    await buildFixturePdf(FIXTURE_PDF);
  }
  process.env.GEMINI_API_KEY = 'test-gemini-key';
  await startTestMongo();
  await vectorStore.initFromDatabase();
  app = createApp();
}, 30000);

afterAll(async () => {
  await stopTestMongo();
});

afterEach(async () => {
  process.env.GEMINI_API_KEY = 'test-gemini-key';
  const docs = await DocumentModel.find({});
  for (const d of docs) {
    await DocumentModel.deleteOne({ documentId: d.documentId });
    await ChunkModel.deleteByDocumentId(d.documentId);
    vectorStore.removeDocument(d.documentId);
  }
});

describe('Upload, Validation, Multi-File Batch & JSON Error Handling', () => {
  it('1. Upload valid PDF -> 200, JSON, ok:true, chunks > 0', async () => {
    const res = await request(app)
      .post('/api/ingest/files')
      .attach('files', FIXTURE_PDF);

    expect(res.status).toBe(200);
    expect(res.headers['content-type']).toMatch(/application\/json/);
    expect(res.body.ok).toBe(true);
    expect(res.body.data.summary.indexed).toBe(1);
    expect(res.body.data.results[0].chunks).toBeGreaterThan(0);
    expect(res.body.data.results[0].pages).toBe(8);
  });

  it('2. Upload 3 files (pdf, txt, md) -> 3 indexed', async () => {
    const res = await request(app)
      .post('/api/ingest/files')
      .attach('files', FIXTURE_PDF)
      .attach('files', Buffer.from(`Text doc ${Date.now()} content.`), { filename: 'notes.txt', contentType: 'text/plain' })
      .attach('files', Buffer.from(`# Markdown ${Date.now()}\nContent here.`), { filename: 'readme.md', contentType: 'text/markdown' });

    expect(res.status).toBe(200);
    expect(res.body.ok).toBe(true);
    expect(res.body.data.summary.total).toBe(3);
    expect(res.body.data.summary.indexed).toBe(3);
    expect(res.body.data.summary.failed).toBe(0);
  });

  it('3. Upload .exe -> 415 JSON error', async () => {
    const res = await request(app)
      .post('/api/ingest/files')
      .attach('files', Buffer.from('MZ executable'), { filename: 'malware.exe', contentType: 'application/x-msdownload' });

    expect(res.status).toBe(415);
    expect(res.headers['content-type']).toMatch(/application\/json/);
    expect(res.body.ok).toBe(false);
    expect(res.body.error.code).toBe('UNSUPPORTED_MEDIA_TYPE');
  });

  it('4. Upload file over the limit -> 413 JSON error', async () => {
    const oversized = Buffer.alloc(21 * 1024 * 1024, 'a');
    const res = await request(app)
      .post('/api/ingest/files')
      .attach('files', oversized, { filename: 'huge.txt', contentType: 'text/plain' });

    expect(res.status).toBe(413);
    expect(res.headers['content-type']).toMatch(/application\/json/);
    expect(res.body.ok).toBe(false);
    expect(res.body.error.code).toBe('LIMIT_FILE_SIZE');
  });

  it('5. Upload with no file -> 400 JSON error', async () => {
    const res = await request(app).post('/api/ingest/files');

    expect(res.status).toBe(400);
    expect(res.headers['content-type']).toMatch(/application\/json/);
    expect(res.body.ok).toBe(false);
    expect(res.body.error.code).toBe('NO_FILES');
  });

  it('6. Unknown route /api/nope -> 404 JSON (NOT HTML)', async () => {
    const res = await request(app).get('/api/nope');

    expect(res.status).toBe(404);
    expect(res.headers['content-type']).toMatch(/application\/json/);
    expect(res.body.ok).toBe(false);
    expect(res.body.error.code).toBe('NOT_FOUND');
  });

  it('7. Missing API key -> 401 JSON', async () => {
    process.env.GEMINI_API_KEY = '';
    const res = await request(app)
      .post('/api/ingest/files')
      .attach('files', FIXTURE_PDF);

    expect(res.status).toBe(401);
    expect(res.headers['content-type']).toMatch(/application\/json/);
    expect(res.body.ok).toBe(false);
    expect(res.body.error.code).toBe('MISSING_API_KEY');
    expect(res.body.error.message).toMatch(/Add your Gemini API key/i);
  });

  it('8. Batch with one corrupt PDF -> others indexed, corrupt one status "failed"', async () => {
    const res = await request(app)
      .post('/api/ingest/files')
      .attach('files', Buffer.from(`Valid text ${Date.now()}`), { filename: 'good.txt', contentType: 'text/plain' })
      .attach('files', Buffer.from('NOT A REAL PDF'), { filename: 'corrupt.pdf', contentType: 'application/pdf' });

    expect(res.status).toBe(200);
    expect(res.body.ok).toBe(true);
    expect(res.body.data.summary.indexed).toBe(1);
    expect(res.body.data.summary.failed).toBe(1);

    const corrupt = res.body.data.results.find(r => r.fileName === 'corrupt.pdf');
    expect(corrupt.status).toBe('failed');
    expect(corrupt.error).toBeTruthy();
  });

  it('9. Same file twice -> second is "duplicate"', async () => {
    const content = Buffer.from(`Repeated file content ${Date.now()}`);
    const res = await request(app)
      .post('/api/ingest/files')
      .attach('files', content, { filename: 'first.txt', contentType: 'text/plain' })
      .attach('files', content, { filename: 'second.txt', contentType: 'text/plain' });

    expect(res.status).toBe(200);
    expect(res.body.ok).toBe(true);
    expect(res.body.data.summary.indexed).toBe(1);
    expect(res.body.data.summary.duplicate).toBe(1);
    expect(res.body.data.results[1].status).toBe('duplicate');
  });

  it('10. OS_Lab_Manual_Test.pdf retrieval hits p.7 for ERR-4096, p.2 for SJF, and refuses Prime Minister', async () => {
    const up = await request(app).post('/api/ingest/files').attach('files', FIXTURE_PDF);
    const docId = up.body.data.results[0].documentId;

    const q1 = await request(app).post('/api/query').send({
      question: 'What does ERR-4096 mean?',
      mode: 'keyword',
      documentIds: [docId],
      verify: false
    });
    expect(q1.status).toBe(200);
    expect(q1.body.data.retrieved_chunks[0].page).toBe(7);

    const q2 = await request(app).post('/api/query').send({
      question: 'What is the average waiting time under SJF?',
      mode: 'keyword',
      documentIds: [docId],
      verify: false
    });
    expect(q2.status).toBe(200);
    expect(q2.body.data.retrieved_chunks[0].page).toBe(2);

    const q3 = await request(app).post('/api/query').send({
      question: 'What is the Prime Minister of India?',
      mode: 'keyword',
      documentIds: [docId],
      verify: false
    });
    expect(q3.status).toBe(200);
    expect(q3.body.data.refused).toBe(true);
  });
});
