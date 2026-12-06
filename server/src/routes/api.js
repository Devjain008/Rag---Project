import express from 'express';
import { ownerIdMiddleware, embeddings, ragGraph, summarizer } from './shared.js';
import ingestRoutes from './ingest.js';
import documentsRoutes from './documents.js';
import queryRoutes from './query.js';
import insightsRoutes from './insights.js';
import adminRoutes from './admin.js';
import configRoutes from './config.js';

const router = express.Router();

router.use(ownerIdMiddleware);
router.use(ingestRoutes);
router.use(documentsRoutes);
router.use(queryRoutes);
router.use(insightsRoutes);
router.use(adminRoutes);
router.use(configRoutes);

export { embeddings, ragGraph, summarizer };
export default router;
