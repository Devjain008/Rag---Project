import crypto from 'crypto';

const MAX_TRACES = 200;
const traces = [];
const traceMap = new Map();

export function createTraceId() {
  return `tr_${crypto.randomUUID().slice(0, 12)}`;
}

export function saveTrace(trace) {
  if (!trace || !trace.traceId) return null;
  if (traceMap.has(trace.traceId)) {
    const idx = traces.findIndex(t => t.traceId === trace.traceId);
    if (idx >= 0) traces.splice(idx, 1);
  }
  traces.unshift(trace);
  traceMap.set(trace.traceId, trace);

  while (traces.length > MAX_TRACES) {
    const removed = traces.pop();
    if (removed) traceMap.delete(removed.traceId);
  }
  return trace;
}

export function getTraceById(traceId, ownerId = null) {
  const trace = traceMap.get(traceId) || null;
  if (!trace) return null;
  if (ownerId && trace.ownerId && trace.ownerId !== ownerId) return null;
  return trace;
}

function percentile(sortedValues, p) {
  if (!sortedValues.length) return 0;
  const idx = Math.min(sortedValues.length - 1, Math.max(0, Math.ceil((p / 100) * sortedValues.length) - 1));
  return Number(sortedValues[idx].toFixed(2));
}

export function getTraceTimingStats(ownerId = null) {
  const scoped = ownerId ? traces.filter(t => !t.ownerId || t.ownerId === ownerId) : traces;
  const stages = ['rewrite', 'retrieve', 'rerank', 'grade', 'generate', 'guardrail', 'judge', 'total'];
  const stats = {};
  for (const stage of stages) {
    const vals = scoped
      .map(t => t.timings?.[stage])
      .filter(v => typeof v === 'number' && Number.isFinite(v))
      .sort((a, b) => a - b);
    stats[stage] = {
      count: vals.length,
      p50: percentile(vals, 50),
      p95: percentile(vals, 95)
    };
  }
  return stats;
}

export function listTraces(limit = 50, ownerId = null) {
  const scoped = ownerId ? traces.filter(t => !t.ownerId || t.ownerId === ownerId) : traces;
  return scoped.slice(0, limit).map(t => ({
    traceId: t.traceId,
    ownerId: t.ownerId || 'default',
    question: t.question,
    rewrittenQuery: t.rewrittenQuery,
    mode: t.mode,
    cached: t.cached,
    degraded: Boolean(t.degraded),
    degradedReasons: t.degradedReasons || [],
    refused: t.guardrail?.refused ?? false,
    timings: t.timings || {},
    totalMs: t.timings?.total ?? 0,
    createdAt: t.createdAt
  }));
}
