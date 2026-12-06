import express from 'express';
import { AppError, asyncHandler } from '../middleware/errorHandler.js';
import { getTraceById, listTraces, getTraceTimingStats } from '../observability/traceStore.js';
import { requireAdminToken } from './shared.js';

const router = express.Router();

router.get('/traces', requireAdminToken, (req, res) => {
  res.json({
    ok: true,
    data: {
      traces: listTraces(50, req.ownerId),
      timingStats: getTraceTimingStats(req.ownerId)
    }
  });
});

router.get('/traces/:id', requireAdminToken, asyncHandler(async (req, res) => {
  const trace = getTraceById(req.params.id, req.ownerId);
  if (!trace) {
    throw new AppError(`Trace ${req.params.id} not found`, 404, 'TRACE_NOT_FOUND');
  }
  res.json({ ok: true, data: { trace } });
}));

export default router;
