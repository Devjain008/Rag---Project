import mongoose from 'mongoose';
import { dbState, getFallbackStore, saveFallbackStore } from '../db/connection.js';

const ChunkSchema = new mongoose.Schema({
  chunkId: { type: String, required: true },
  content: { type: String, required: true },
  chunkIndex: { type: Number, required: true },
  page: { type: Number, default: 1 },
  charCount: { type: Number, default: 0 },
  embedding: { type: [Number], required: true },
  metadata: { type: mongoose.Schema.Types.Mixed, default: {} }
}, { _id: false });

const DocumentSchema = new mongoose.Schema({
  documentId: { type: String, required: true, unique: true, index: true },
  filename: { type: String, required: true },
  documentType: { type: String, enum: ['pdf', 'text', 'url'], default: 'text' },
  sourceUrl: { type: String, default: null },
  contentHash: { type: String, index: true },
  numPages: { type: Number, default: 1 },
  charCount: { type: Number, default: 0 },
  numChunks: { type: Number, default: 0 },
  ingestionMetrics: { type: mongoose.Schema.Types.Mixed, default: {} },
  chunks: [ChunkSchema],
  createdAt: { type: Date, default: Date.now }
});

const MongooseDocument = mongoose.models.Document || mongoose.model('Document', DocumentSchema);

export const DocumentModel = {
  async create(data) {
    const doc = {
      ...data,
      createdAt: data.createdAt || new Date()
    };
    if (dbState.mode === 'mongodb') {
      const created = await MongooseDocument.create(doc);
      return created.toObject();
    }
    const store = getFallbackStore();
    store.documents.push(doc);
    saveFallbackStore();
    return doc;
  },

  async findOne(query = {}) {
    if (dbState.mode === 'mongodb') {
      return MongooseDocument.findOne(query).lean();
    }
    const store = getFallbackStore();
    return store.documents.find(doc =>
      Object.entries(query).every(([k, v]) => doc[k] === v)
    ) || null;
  },

  async find(query = {}) {
    if (dbState.mode === 'mongodb') {
      return MongooseDocument.find(query).lean();
    }
    const store = getFallbackStore();
    if (!query || Object.keys(query).length === 0) {
      return [...store.documents];
    }
    return store.documents.filter(doc =>
      Object.entries(query).every(([k, v]) => {
        if (v && typeof v === 'object' && Array.isArray(v.$in)) {
          return v.$in.includes(doc[k]);
        }
        return doc[k] === v;
      })
    );
  },

  async deleteOne(query = {}) {
    if (dbState.mode === 'mongodb') {
      const res = await MongooseDocument.deleteOne(query);
      return { deletedCount: res.deletedCount || 0 };
    }
    const store = getFallbackStore();
    const before = store.documents.length;
    store.documents = store.documents.filter(doc =>
      !Object.entries(query).every(([k, v]) => doc[k] === v)
    );
    const deletedCount = before - store.documents.length;
    if (deletedCount > 0) saveFallbackStore();
    return { deletedCount };
  },

  async countDocuments() {
    if (dbState.mode === 'mongodb') {
      return MongooseDocument.countDocuments();
    }
    return getFallbackStore().documents.length;
  }
};
