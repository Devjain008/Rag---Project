import { vectorStore } from '../../vectorstore/vectorStore.js';

export async function runRetrieveNode(state, { getQueryEmbedding }) {
  const embedStart = Date.now();
  const queryText = state.rewrittenQuery || state.question;
  let queryEmbedding = null;
  if (state.mode !== 'keyword') {
    const { vector } = await getQueryEmbedding(queryText, state.apiKey);
    queryEmbedding = vector;
  }
  const embedQueryMs = Date.now() - embedStart;

  const retrieveStart = Date.now();
  const candidateLimit = state.enableRerank ? Math.max(20, state.topK * 3) : state.topK;

  const retrievedDocuments = await vectorStore.search({
    queryEmbedding,
    queryText,
    mode: state.mode,
    fusionMethod: state.fusionMethod,
    alpha: state.alpha,
    topK: candidateLimit,
    ownerId: state.ownerId || 'default',
    documentIds: state.documentIds,
    pageMin: state.pageMin,
    pageMax: state.pageMax,
    fileTypes: state.fileTypes
  });

  const retrieveMs = Date.now() - retrieveStart;
  return {
    queryEmbedding,
    retrievedDocuments,
    stageLatency: {
      ...state.stageLatency,
      embedQuery: embedQueryMs,
      retrieve: retrieveMs
    },
    executionLog: [
      ...(state.executionLog || []),
      {
        node: 'RETRIEVE',
        description: `Mode=${state.mode}: retrieved ${retrievedDocuments.length} candidate(s)`,
        durationMs: embedQueryMs + retrieveMs,
        timestamp: Date.now()
      }
    ]
  };
}
