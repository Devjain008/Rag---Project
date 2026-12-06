import mongoose from 'mongoose';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { env } from '../config/env.js';
import { logger } from '../utils/logger.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DATA_DIR = path.resolve(__dirname, '../../data');

const FILES = {
  documents: path.join(DATA_DIR, 'documents.json'),
  chunks: path.join(DATA_DIR, 'chunks.json'),
  chatHistories: path.join(DATA_DIR, 'chat_history.json'),
  feedbacks: path.join(DATA_DIR, 'feedback.json')
};

export const dbState = {
  mode: 'json-file', // 'mongodb' | 'json-file'
  connected: false
};

const fallbackData = {
  documents: [],
  chunks: [],
  chatHistories: [],
  feedbacks: []
};

const pendingTimers = new Map();
const dirtyKeys = new Set();

function ensureDataDir() {
  if (!fs.existsSync(DATA_DIR)) {
    fs.mkdirSync(DATA_DIR, { recursive: true });
  }
}

export function loadFallbackStore() {
  ensureDataDir();
  for (const [key, filePath] of Object.entries(FILES)) {
    try {
      if (fs.existsSync(filePath)) {
        const raw = fs.readFileSync(filePath, 'utf-8');
        const parsed = JSON.parse(raw);
        fallbackData[key] = Array.isArray(parsed) ? parsed : [];
      } else {
        fallbackData[key] = [];
      }
    } catch (err) {
      logger.warn({ key, err: err.message }, 'Failed to read JSON store file; starting empty');
      fallbackData[key] = [];
    }
  }
  return fallbackData;
}

async function writeAtomicJson(filePath, data) {
  ensureDataDir();
  const tmpPath = `${filePath}.${process.pid}.${Date.now()}.tmp`;
  await fs.promises.writeFile(tmpPath, JSON.stringify(data));
  await fs.promises.rename(tmpPath, filePath);
}

/**
 * Debounced (500ms) atomic async write for a single collection key.
 * Never pretty-prints and never rewrites chunks/embeddings when chat_history changes.
 */
export function scheduleSave(key) {
  if (!FILES[key]) return;
  dirtyKeys.add(key);
  if (pendingTimers.has(key)) {
    clearTimeout(pendingTimers.get(key));
  }
  const timer = setTimeout(() => {
    pendingTimers.delete(key);
    dirtyKeys.delete(key);
    writeAtomicJson(FILES[key], fallbackData[key]).catch(err => {
      logger.warn({ key, err: err.message }, 'Failed to persist JSON store');
    });
  }, 500);
  if (typeof timer.unref === 'function') timer.unref();
  pendingTimers.set(key, timer);
}

export async function flushStore() {
  for (const [key, timer] of pendingTimers.entries()) {
    clearTimeout(timer);
    pendingTimers.delete(key);
    dirtyKeys.add(key);
  }
  const keys = Array.from(dirtyKeys);
  dirtyKeys.clear();
  await Promise.all(keys.map(k => writeAtomicJson(FILES[k], fallbackData[k])));
}

export function getFallbackStore() {
  return fallbackData;
}

export async function connectDatabase() {
  const uri = process.env.MONGODB_URI || env.MONGODB_URI;
  if (uri) {
    try {
      await mongoose.connect(uri, { serverSelectionTimeoutMS: 5000 });
      dbState.mode = 'mongodb';
      dbState.connected = true;
      logger.info({ mode: 'mongodb' }, 'Connected to MongoDB');
      return dbState;
    } catch (err) {
      logger.warn({ err: err.message }, 'MongoDB connection failed; falling back to JSON store');
    }
  }

  loadFallbackStore();
  dbState.mode = 'json-file';
  dbState.connected = true;
  logger.info(
    { mode: 'json-file', docsLoaded: fallbackData.documents.length, chunksLoaded: fallbackData.chunks.length },
    'Using debounced atomic JSON store'
  );
  return dbState;
}
