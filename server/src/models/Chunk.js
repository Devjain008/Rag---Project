import mongoose from 'mongoose';
import { dbState, getFallbackStore, scheduleSave } from '../db/connection.js';

export function floatsToBuffer(arr = []) {
  const f32 = new Float32Array(arr);
  return Buffer.from(f32.buffer, f32.byteOffset, f32.byteLength);
}

export function bufferToFloats(buf) {
  if (!buf) return [];
  if (Array.isArray(buf)) return buf;
  if (typeof buf === 'string') {
    const raw = Buffer.from(buf, 'base64');
    return Array.from(new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4));
  }
  const b = Buffer.isBuffer(buf) ? buf : Buffer.from(buf.buffer || buf);
  return Array.from(new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4));
}

const ChunkSchema = new mongoose.Schema({
  chunkId: { type: String, required: true, unique: true, index: true },
  documentId: { type: String, required: true, index: true },
  ownerId: { type: String, default: 'default', index: true },
  filename: { type: String, required: true },
  chunkIndex: { type: Number, required: true },
  page: { type: Number, default: 1 },
  section: { type: String, default: '' },
  type: { type: String, default: 'text' },
  content: { type: String, required: true },
  charCount: { type: Number, default: 0 },
  embedding: { type: Buffer, required: true },
  embeddingModel: { type: String, default: 'gemini-embedding-001' },
  embeddingDim: { type: Number, default: 768 },
  metadata: { type: mongoose.Schema.Types.Mixed, default: {} }
});

const MongooseChunk = mongoose.models.Chunk || mongoose.model('Chunk', ChunkSchema);

export const ChunkModel = {
  async insertMany(chunks = []) {
    if (!chunks || chunks.length === 0) return [];
    if (dbState.mode === 'mongodb') {
      const docs = chunks.map(c => ({
        ...c,
        embedding: Buffer.isBuffer(c.embedding) ? c.embedding : floatsToBuffer(c.embedding)
      }));
      await MongooseChunk.insertMany(docs, { ordered: false });
      return chunks;
    }
    const store = getFallbackStore();
    for (const c of chunks) {
      const encoded = Array.isArray(c.embedding)
        ? floatsToBuffer(c.embedding).toString('base64')
        : Buffer.isBuffer(c.embedding)
          ? c.embedding.toString('base64')
          : c.embedding;
      store.chunks.push({ ...c, embedding: encoded });
    }
    scheduleSave('chunks');
    return chunks;
  },

  async findByQuery(query = {}) {
    if (dbState.mode === 'mongodb') {
      const rows = await MongooseChunk.find(query).lean();
      return rows.map(r => ({ ...r, embedding: bufferToFloats(r.embedding) }));
    }
    const store = getFallbackStore();
    return store.chunks
      .filter(c => Object.entries(query).every(([k, v]) => c[k] === v))
      .map(c => ({ ...c, embedding: bufferToFloats(c.embedding) }));
  },

  async deleteByDocumentId(documentId) {
    if (dbState.mode === 'mongodb') {
      const res = await MongooseChunk.deleteMany({ documentId });
      return { deletedCount: res.deletedCount || 0 };
    }
    const store = getFallbackStore();
    const before = store.chunks.length;
    store.chunks = store.chunks.filter(c => c.documentId !== documentId);
    const deletedCount = before - store.chunks.length;
    if (deletedCount > 0) scheduleSave('chunks');
    return { deletedCount };
  }
};
