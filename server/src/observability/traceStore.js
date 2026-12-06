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

export function getTraceById(traceId) {
  return traceMap.get(traceId) || null;
}

export function listTraces(limit = 50) {
  return traces.slice(0, limit).map(t => ({
    traceId: t.traceId,
    question: t.question,
    rewrittenQuery: t.rewrittenQuery,
    mode: t.mode,
    cached: t.cached,
    refused: t.guardrail?.refused ?? false,
    totalMs: t.timings?.total ?? 0,
    createdAt: t.createdAt
  }));
}
