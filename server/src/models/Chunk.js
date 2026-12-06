import mongoose from 'mongoose';

function floatsToBuffer(vec) {
  if (Buffer.isBuffer(vec)) return vec;
  const f32 = vec instanceof Float32Array ? vec : new Float32Array(vec || []);
  return Buffer.from(f32.buffer, f32.byteOffset, f32.byteLength);
}

function bufferToFloats(buf) {
  if (!buf) return [];
  if (Array.isArray(buf)) return buf;
  if (buf instanceof Float32Array) return Array.from(buf);
  const b = Buffer.isBuffer(buf) ? buf : Buffer.from(buf.buffer || buf);
  const view = new Float32Array(b.buffer, b.byteOffset, Math.floor(b.byteLength / 4));
  return Array.from(view);
}

const chunkSchema = new mongoose.Schema(
  {
    chunkId: { type: String, required: true, unique: true, index: true },
    documentId: { type: String, required: true, index: true },
    ownerId: { type: String, default: 'default', index: true },
    chunkIndex: { type: Number, required: true },
    page: { type: Number, default: 1 },
    section: { type: String, default: 'general' },
    type: { type: String, default: 'text' },
    content: { type: String, required: true },
    charCount: { type: Number, default: 0 },
    embedding: { type: Buffer, required: true },
    embeddingModel: { type: String, default: 'gemini-embedding-001' },
    embeddingDim: { type: Number, default: 768 },
    metadata: { type: mongoose.Schema.Types.Mixed, default: {} }
  },
  { timestamps: true }
);

const ChunkDoc = mongoose.models.Chunk || mongoose.model('Chunk', chunkSchema);

export const ChunkModel = {
  async insertMany(chunks = []) {
    if (!chunks.length) return [];
    const docs = chunks.map(c => ({
      ...c,
      embedding: floatsToBuffer(c.embedding)
    }));
    await ChunkDoc.insertMany(docs, { ordered: false });
    return chunks;
  },

  async findByQuery(query = {}) {
    const rows = await ChunkDoc.find(query).sort({ chunkIndex: 1 }).lean();
    return rows.map(r => ({
      ...r,
      embedding: bufferToFloats(r.embedding)
    }));
  },

  async deleteByDocumentId(documentId, ownerId = null) {
    const query = ownerId ? { documentId, ownerId } : { documentId };
    const res = await ChunkDoc.deleteMany(query);
    return { deletedCount: res.deletedCount || 0 };
  }
};
