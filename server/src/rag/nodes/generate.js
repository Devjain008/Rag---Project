import {
  REFUSAL_MESSAGE,
  buildRAGPrompt,
  formatContextExcerpts,
  parseStructuredGenerationJson
} from '../prompts.js';
import { estimateTokens } from '../metrics.js';
import { logger } from '../../utils/logger.js';

export function validateCitations(rawCitations, gradedDocuments) {
  if (!Array.isArray(rawCitations) || !gradedDocuments.length) return [];
  const validChunkIds = new Set(gradedDocuments.map(d => d.chunkId));
  const seen = new Set();

  return rawCitations
    .map(c => {
      if (!c || typeof c !== 'object') return null;
      if (c.chunkId && validChunkIds.has(c.chunkId)) {
        const matched = gradedDocuments.find(d => d.chunkId === c.chunkId);
        return {
          file: matched?.file || c.file || 'Document',
          page: Number(c.page ?? matched?.page ?? 1),
          chunkId: c.chunkId
        };
      }
      if (typeof c.index === 'number' && gradedDocuments[c.index]) {
        const matched = gradedDocuments[c.index];
        return {
          file: matched.file || 'Document',
          page: Number(matched.page ?? 1),
          chunkId: matched.chunkId
        };
      }
      if (c.file && c.page != null) {
        const targetFile = String(c.file).trim().toLowerCase();
        const targetPage = Number(c.page);
        const matched = gradedDocuments.find(
          d =>
            (String(d.file || '').trim().toLowerCase() === targetFile ||
              String(d.metadata?.filename || '').trim().toLowerCase() === targetFile) &&
            Number(d.page) === targetPage
        );
        if (matched) {
          const key = `${matched.file}::${matched.page}`;
          if (seen.has(key)) return null;
          seen.add(key);
          return {
            file: matched.file,
            page: Number(matched.page),
            chunkId: matched.chunkId
          };
        }
      }
      return null;
    })
    .filter(Boolean);
}

export async function runGenerateNode(state, { getLLM, strictRetry = false } = {}) {
  const start = Date.now();
  const onToken = !strictRetry ? state.onToken : null;

  if (!state.hasRelevantContext || !state.gradedDocuments || state.gradedDocuments.length === 0) {
    const duration = Date.now() - start;
    return {
      answer: REFUSAL_MESSAGE,
      structuredAnswerable: false,
      citations: [],
      isFound: false,
      stageLatency: { ...state.stageLatency, generate: duration },
      executionLog: [
        ...(state.executionLog || []),
        {
          node: 'GENERATE',
          description: 'No chunks passed grading. Returned refusal.',
          durationMs: duration,
          timestamp: Date.now()
        }
      ]
    };
  }

  const useJsonOutput = typeof onToken !== 'function' || strictRetry;
  const formattedContext = formatContextExcerpts(state.gradedDocuments);
  const fullPrompt = buildRAGPrompt(state.rewrittenQuery || state.question, formattedContext, {
    style: state.style,
    marks: state.marks,
    language: state.language,
    strictRetry,
    jsonOutput: useJsonOutput
  });
  const promptSent = fullPrompt.slice(0, 2000);
  const inputTokens = (state.inputTokens || 0) + estimateTokens(fullPrompt);
  let outputTokens = state.outputTokens || 0;
  let timeToFirstToken = state.stageLatency?.timeToFirstToken ?? null;
  let answer = REFUSAL_MESSAGE;
  let structuredAnswerable = true;
  let citations = [];
  let streamedToClient = Boolean(state.streamedToClient);

  const llm = getLLM(state.apiKey, { jsonOutput: useJsonOutput });

  if (typeof onToken === 'function' && !strictRetry) {
    streamedToClient = true;
    const streamResult = await llm.generateContentStream(fullPrompt);
    let fullText = '';
    let firstTokenRecorded = false;
    for await (const chunk of streamResult.stream) {
      if (state.abortSignal?.aborted) {
        logger.info({ traceId: state.traceId }, 'Client disconnected; aborting SSE generation');
        break;
      }
      const piece = chunk.text();
      if (piece) {
        if (!firstTokenRecorded) {
          timeToFirstToken = Date.now() - start;
          firstTokenRecorded = true;
        }
        fullText += piece;
        onToken(piece);
      }
    }
    if (!state.abortSignal?.aborted) {
      const finalResp = await streamResult.response;
      const usage = finalResp?.usageMetadata;
      outputTokens += usage?.candidatesTokenCount || estimateTokens(fullText);
    } else {
      outputTokens += estimateTokens(fullText);
    }
    answer = fullText.trim() || REFUSAL_MESSAGE;
    structuredAnswerable = answer.trim() !== REFUSAL_MESSAGE;
  } else {
    const result = await llm.generateContent(fullPrompt);
    const response = await result.response;
    const rawText = response.text().trim();
    const usage = response.usageMetadata;
    outputTokens += usage?.candidatesTokenCount || estimateTokens(rawText);

    const parsed = parseStructuredGenerationJson(rawText);
    if (parsed) {
      structuredAnswerable = parsed.answerable;
      answer = parsed.answerable ? (parsed.answer || REFUSAL_MESSAGE) : REFUSAL_MESSAGE;
      citations = validateCitations(parsed.citations, state.gradedDocuments);
    } else {
      answer = rawText || REFUSAL_MESSAGE;
      structuredAnswerable = answer.trim() !== REFUSAL_MESSAGE;
    }
  }

  const duration = (state.stageLatency?.generate || 0) + (Date.now() - start);
  return {
    promptSent,
    answer,
    structuredAnswerable,
    citations,
    streamedToClient,
    inputTokens,
    outputTokens,
    stageLatency: {
      ...state.stageLatency,
      generate: duration,
      timeToFirstToken
    },
    executionLog: [
      ...(state.executionLog || []),
      {
        node: 'GENERATE',
        description: strictRetry
          ? 'Regenerated answer with stricter citation constraints'
          : `Synthesized answer from ${state.gradedDocuments.length} chunk(s)`,
        durationMs: duration,
        timestamp: Date.now()
      }
    ]
  };
}
