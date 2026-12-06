import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { connectDatabase, flushStore } from './connection.js';
import { DocumentModel } from '../models/Document.js';
import { ChunkModel } from '../models/Chunk.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const LEGACY_STORE = path.resolve(__dirname, '../../data/store.json');

export async function migrateLegacyDocuments() {
  await connectDatabase();
  if (!fs.existsSync(LEGACY_STORE)) {
    console.log('No legacy data/store.json found. Nothing to migrate.');
    return { migratedDocs: 0, migratedChunks: 0 };
  }

  const raw = JSON.parse(fs.readFileSync(LEGACY_STORE, 'utf-8'));
  const legacyDocs = Array.isArray(raw.documents) ? raw.documents : [];
  let migratedDocs = 0;
  let migratedChunks = 0;

  for (const doc of legacyDocs) {
    const existing = await DocumentModel.findOne({ documentId: doc.documentId });
    if (existing) continue;

    const inlineChunks = Array.isArray(doc.chunks) ? doc.chunks : [];
    const { chunks: _omit, ...docMeta } = doc;
    await DocumentModel.create({
      ownerId: doc.ownerId || 'default',
      embeddingModel: doc.embeddingModel || 'gemini-embedding-001',
      embeddingDim: doc.embeddingDim || (inlineChunks[0]?.embedding?.length || 768),
      ...docMeta
    });
    migratedDocs++;

    if (inlineChunks.length > 0) {
      await ChunkModel.insertMany(
        inlineChunks.map(c => ({
          ...c,
          documentId: doc.documentId,
          ownerId: doc.ownerId || 'default',
          filename: doc.filename,
          embeddingModel: doc.embeddingModel || 'gemini-embedding-001',
          embeddingDim: c.embedding?.length || 768
        }))
      );
      migratedChunks += inlineChunks.length;
    }
  }

  await flushStore();
  console.log(`Migrated ${migratedDocs} documents and ${migratedChunks} chunks.`);
  return { migratedDocs, migratedChunks };
}

if (process.argv[1] && path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url))) {
  migrateLegacyDocuments().catch(err => {
    console.error('Migration failed:', err);
    process.exit(1);
  });
}
