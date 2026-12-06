import { RAG_CONFIG } from '../../config/ragConfig.js';

export function gradeDocuments(retrievedDocuments = [], mode = 'hybrid') {
  return retrievedDocuments.map(doc => {
    let used = false;
    const sem = doc.semanticScore || 0;
    const bm25Norm = doc.bm25Score || 0;
    const rawBm25 = doc.rawBm25Score || 0;
    const hasKwMatch = (doc.matchedKeywords?.length || 0) >= 1;

    if (mode === 'keyword') {
      used = (bm25Norm >= RAG_CONFIG.keywordBm25Threshold || rawBm25 >= 1.5) && hasKwMatch;
    } else if (mode === 'semantic') {
      used = sem >= RAG_CONFIG.semanticThreshold;
    } else {
      const hasSemanticSignal = sem >= RAG_CONFIG.hybridMinSemantic;
      const hasKeywordSignal = (bm25Norm >= RAG_CONFIG.hybridMinBm25 || rawBm25 >= 1.8) && hasKwMatch;
      used = (hasSemanticSignal || hasKeywordSignal) && (doc.fusedScore || 0) >= RAG_CONFIG.hybridMinFused;
    }
    return { ...doc, used };
  });
}

export function runGradeNode(state) {
  const start = Date.now();
  const graded = gradeDocuments(state.retrievedDocuments || [], state.mode);
  const passed = graded.filter(d => d.used);
  const duration = Date.now() - start;

  return {
    retrievedDocuments: graded,
    gradedDocuments: passed,
    hasRelevantContext: passed.length > 0,
    stageLatency: { ...state.stageLatency, grade: duration },
    executionLog: [
      ...(state.executionLog || []),
      {
        node: 'GRADE_DOCUMENTS',
        description: `Graded ${passed.length}/${graded.length} chunk(s) passed threshold`,
        passedCount: passed.length,
        durationMs: duration,
        timestamp: Date.now()
      }
    ]
  };
}
