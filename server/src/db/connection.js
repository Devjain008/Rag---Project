import mongoose from 'mongoose';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { env } from '../config/env.js';
import { logger } from '../utils/logger.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DATA_DIR = path.resolve(__dirname, '../../data');
const FALLBACK_STORE_PATH = path.join(DATA_DIR, 'store.json');

export const dbState = {
  mode: 'memory-disk', // 'mongodb' | 'memory-disk'
  connected: false
};

const fallbackData = {
  documents: [],
  chatHistories: [],
  feedbacks: []
};

export function loadFallbackStore() {
  try {
    if (!fs.existsSync(DATA_DIR)) {
      fs.mkdirSync(DATA_DIR, { recursive: true });
    }
    if (fs.existsSync(FALLBACK_STORE_PATH)) {
      const raw = fs.readFileSync(FALLBACK_STORE_PATH, 'utf-8');
      const parsed = JSON.parse(raw);
      fallbackData.documents = Array.isArray(parsed.documents) ? parsed.documents : [];
      fallbackData.chatHistories = Array.isArray(parsed.chatHistories) ? parsed.chatHistories : [];
      fallbackData.feedbacks = Array.isArray(parsed.feedbacks) ? parsed.feedbacks : [];
    }
  } catch (err) {
    logger.warn({ err: err.message }, 'Failed to read fallback JSON store; starting fresh');
  }
  return fallbackData;
}

export function saveFallbackStore() {
  try {
    if (!fs.existsSync(DATA_DIR)) {
      fs.mkdirSync(DATA_DIR, { recursive: true });
    }
    fs.writeFileSync(FALLBACK_STORE_PATH, JSON.stringify(fallbackData, null, 2));
  } catch (err) {
    logger.warn({ err: err.message }, 'Failed to persist fallback JSON store');
  }
}

export function getFallbackStore() {
  return fallbackData;
}

export async function connectDatabase() {
  const uri = env.MONGODB_URI;
  if (uri) {
    try {
      await mongoose.connect(uri, { serverSelectionTimeoutMS: 5000 });
      dbState.mode = 'mongodb';
      dbState.connected = true;
      logger.info({ mode: 'mongodb' }, 'Connected to MongoDB');
      return dbState;
    } catch (err) {
      logger.warn({ err: err.message }, 'MongoDB connection failed; falling back to disk-persisted JSON store');
    }
  }

  loadFallbackStore();
  dbState.mode = 'memory-disk';
  dbState.connected = true;
  logger.info({ mode: 'memory-disk', docsLoaded: fallbackData.documents.length }, 'Using disk-persisted JSON store');
  return dbState;
}
