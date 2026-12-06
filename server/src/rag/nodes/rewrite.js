import { rewriteFollowUpQuery } from '../queryRewriter.js';

export async function runRewriteNode(state, { apiKey, modelName }) {
  const start = Date.now();
  const nextDegradedReasons = [...(state.degradedReasons || [])];
  let degraded = Boolean(state.degraded);

  const rewriteRes = await rewriteFollowUpQuery(
    state.question,
    state.history,
    { apiKey, modelName }
  );
  if (rewriteRes.degraded) {
    degraded = true;
    nextDegradedReasons.push(rewriteRes.degradedReason || 'rewrite_fallback');
  }

  const duration = Date.now() - start;
  return {
    rewrittenQuery: rewriteRes.rewrittenQuery,
    wasRewritten: rewriteRes.wasRewritten,
    degraded,
    degradedReasons: nextDegradedReasons,
    stageLatency: { ...state.stageLatency, rewrite: duration },
    executionLog: [
      ...(state.executionLog || []),
      {
        node: 'REWRITE',
        description: rewriteRes.wasRewritten
          ? `Rewrote follow-up to "${rewriteRes.rewrittenQuery}"`
          : 'Standalone query',
        durationMs: duration,
        timestamp: Date.now()
      }
    ]
  };
}
