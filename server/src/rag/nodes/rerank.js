import { rerankCandidates } from '../reranker.js';

export async function runRerankNode(state, { apiKey, modelName }) {
  const start = Date.now();
  if (!state.enableRerank || !state.retrievedDocuments || state.retrievedDocuments.length === 0) {
    return {
      stageLatency: { ...state.stageLatency, rerank: 0 }
    };
  }

  const reranked = await rerankCandidates({
    question: state.rewrittenQuery || state.question,
    candidates: state.retrievedDocuments,
    topK: state.topK,
    apiKey,
    modelName
  });

  const duration = Date.now() - start;
  const nextReasons = [...(state.degradedReasons || [])];
  let degraded = Boolean(state.degraded);
  if (reranked.degraded) {
    degraded = true;
    nextReasons.push(reranked.degradedReason || 'rerank_fallback');
  }

  return {
    retrievedDocuments: reranked,
    degraded,
    degradedReasons: nextReasons,
    stageLatency: { ...state.stageLatency, rerank: duration },
    executionLog: [
      ...(state.executionLog || []),
      {
        node: 'RERANK',
        description: `Reranked top candidates down to ${reranked.length}`,
        durationMs: duration,
        timestamp: Date.now()
      }
    ]
  };
}
