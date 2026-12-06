import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SETTINGS_PATH = path.resolve(__dirname, '../../data/settings.json');

const DEFAULT_SETTINGS = {
  mode: 'hybrid',
  fusionMethod: 'rrf',
  alpha: 0.5,
  topK: 5,
  rerank: false,
  multiQuery: false,
  chunkSize: 500,
  overlap: 50,
  faithfulnessThreshold: 0.7,
  semanticThreshold: 0.35,
  keywordBm25Threshold: 0.1,
  hybridMinSemantic: 0.25,
  hybridMinBm25: 0.1,
  hybridMinFused: 0.008
};

let currentSettings = { ...DEFAULT_SETTINGS };

export function loadRuntimeSettings() {
  try {
    if (fs.existsSync(SETTINGS_PATH)) {
      const parsed = JSON.parse(fs.readFileSync(SETTINGS_PATH, 'utf-8'));
      currentSettings = { ...DEFAULT_SETTINGS, ...parsed };
    }
  } catch {
    currentSettings = { ...DEFAULT_SETTINGS };
  }
  return currentSettings;
}

export function getRuntimeSettings() {
  return { ...currentSettings };
}

export function updateRuntimeSettings(patch = {}) {
  currentSettings = { ...currentSettings, ...patch };
  try {
    const dir = path.dirname(SETTINGS_PATH);
    if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(SETTINGS_PATH, JSON.stringify(currentSettings, null, 2));
  } catch {
    // Ignore write failure on read-only FS
  }
  return { ...currentSettings };
}

loadRuntimeSettings();
