export const RAG_CONFIG = Object.freeze({
  mode: 'hybrid',
  fusionMethod: 'rrf',
  alpha: 0.5,
  topK: 5,
  rerank: false,
  chunkSize: 500,
  overlap: 50,
  faithfulnessThreshold: 0.7,
  semanticThreshold: 0.65,
  keywordBm25Threshold: 0.4,
  hybridMinSemantic: 0.57,
  hybridMinBm25: 0.38,
  hybridMinFused: 0.03
});
