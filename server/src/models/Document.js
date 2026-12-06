import mongoose from 'mongoose';

const documentSchema = new mongoose.Schema(
  {
    documentId: { type: String, required: true, unique: true, index: true },
    ownerId: { type: String, default: 'default', index: true },
    filename: { type: String, required: true },
    documentType: { type: String, enum: ['pdf', 'text', 'url'], default: 'text' },
    sourceUrl: { type: String, default: null },
    contentHash: { type: String, required: true, index: true },
    numPages: { type: Number, default: 1 },
    charCount: { type: Number, default: 0 },
    fileSizeBytes: { type: Number, default: 0 },
    numChunks: { type: Number, default: 0 },
    suggestions: { type: [String], default: [] },
    embeddingModel: { type: String, default: 'gemini-embedding-001' },
    embeddingDim: { type: Number, default: 768 },
    ingestionMetrics: { type: mongoose.Schema.Types.Mixed, default: {} }
  },
  { timestamps: true }
);

documentSchema.index({ ownerId: 1, contentHash: 1 }, { unique: true });

export const DocumentModel =
  mongoose.models.Document || mongoose.model('Document', documentSchema);
