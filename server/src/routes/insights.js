import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { asyncHandler } from '../middleware/errorHandler.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const EVAL_RESULTS_PATH = path.resolve(__dirname, '../../eval/results.json');
const EXP_RESULTS_PATH = path.resolve(__dirname, '../../experiments/results.json');

const router = express.Router();

router.get('/eval/results', asyncHandler(async (_req, res) => {
  if (!fs.existsSync(EVAL_RESULTS_PATH)) {
    return res.json({ ok: true, data: { available: false, results: null } });
  }
  const raw = fs.readFileSync(EVAL_RESULTS_PATH, 'utf-8');
  res.json({ ok: true, data: { available: true, results: JSON.parse(raw) } });
}));

router.get('/experiments/results', asyncHandler(async (_req, res) => {
  if (!fs.existsSync(EXP_RESULTS_PATH)) {
    return res.json({ ok: true, data: { available: false, results: null } });
  }
  const raw = fs.readFileSync(EXP_RESULTS_PATH, 'utf-8');
  res.json({ ok: true, data: { available: true, results: JSON.parse(raw) } });
}));

export default router;
