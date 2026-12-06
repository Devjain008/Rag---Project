import { GoogleGenerativeAI } from '@google/generative-ai';
import { computeLexicalGroundedness } from '../../rag/metrics.js';

export function parseJudgeOutput(rawText, field) {
  if (!rawText || typeof rawText !== 'string') return null;
  try {
    const match = rawText.match(/\{[\s\S]*\}/);
    if (!match) return null;
    const parsed = JSON.parse(match[0]);
    if (typeof parsed[field] === 'number' && !Number.isNaN(parsed[field])) {
      return {
        ...parsed,
        [field]: Number(Math.max(0, Math.min(1, parsed[field])).toFixed(3))
      };
    }
    return null;
  } catch {
    return null;
  }
}

export function buildFaithfulnessPrompt(answer, chunks) {
  const ctx = chunks
    .map((c, i) => `[Chunk ${i + 1} | ${c.file || 'doc'}, p.${c.page || 1}]\n${c.text || c.content}`)
    .join('\n\n');
  return `You are a strict RAG Faithfulness judge.
Split the ANSWER into atomic factual claims (ignoring inline citation brackets like [file, p.X] and introductory/transitional phrasing). Check whether each factual claim is directly supported by or reasonably inferred from the CONTEXT.
Return ONLY valid JSON:
{"faithfulness": <supported_claims / total_claims between 0.0 and 1.0>, "supported": <int>, "total": <int>, "reason": "<one sentence>"}

CONTEXT:
${ctx}

ANSWER:
${answer}`;
}

export function buildAnswerRelevancyPrompt(question, answer) {
  return `You are a strict Answer Relevancy judge.
Score how directly and completely the ANSWER addresses the QUESTION (0.0 = completely off-topic, 1.0 = directly answers).
Return ONLY valid JSON:
{"relevancy": <number between 0.0 and 1.0>, "reason": "<one sentence>"}

QUESTION:
${question}

ANSWER:
${answer}`;
}

export async function judgeFaithfulness({ question: _q, answer, chunks, apiKey, modelName = 'gemini-3.5-flash-lite' }) {
  if (!answer || !chunks || chunks.length === 0) {
    return { faithfulness: 0, supported: 0, total: 0, reason: 'No context available', judgedBy: 'deterministic' };
  }

  const fallbackScore = computeLexicalGroundedness(answer, chunks);
  if (!apiKey) {
    return { faithfulness: fallbackScore, supported: null, total: null, reason: 'Lexical claim-overlap fallback', judgedBy: 'deterministic' };
  }

  try {
    const genAI = new GoogleGenerativeAI(apiKey);
    const model = genAI.getGenerativeModel({
      model: modelName,
      generationConfig: { temperature: 0, maxOutputTokens: 256, responseMimeType: 'application/json' }
    });
    const res = await model.generateContent(buildFaithfulnessPrompt(answer, chunks));
    const parsed = parseJudgeOutput(res.response.text(), 'faithfulness');
    if (parsed) {
      return { ...parsed, judgedBy: 'llm' };
    }
  } catch {
    // Fallback below
  }
  return { faithfulness: fallbackScore, supported: null, total: null, reason: 'Lexical fallback after judge error', judgedBy: 'deterministic' };
}

export async function judgeAnswerRelevancy({ question, answer, apiKey, modelName = 'gemini-3.5-flash-lite' }) {
  if (!question || !answer) {
    return { relevancy: 0, reason: 'Empty question or answer', judgedBy: 'deterministic' };
  }

  const qTokens = new Set((question.toLowerCase().match(/[a-z0-9]{3,}/g) || []));
  const aTokens = new Set((answer.toLowerCase().match(/[a-z0-9]{3,}/g) || []));
  let overlap = 0;
  for (const t of qTokens) if (aTokens.has(t)) overlap++;
  const fallback = qTokens.size > 0 ? Number(Math.min(1, 0.3 + 0.7 * (overlap / qTokens.size)).toFixed(3)) : 0.5;

  if (!apiKey) {
    return { relevancy: fallback, reason: 'Token-overlap relevancy fallback', judgedBy: 'deterministic' };
  }

  try {
    const genAI = new GoogleGenerativeAI(apiKey);
    const model = genAI.getGenerativeModel({
      model: modelName,
      generationConfig: { temperature: 0, maxOutputTokens: 200, responseMimeType: 'application/json' }
    });
    const res = await model.generateContent(buildAnswerRelevancyPrompt(question, answer));
    const parsed = parseJudgeOutput(res.response.text(), 'relevancy');
    if (parsed) {
      return { ...parsed, judgedBy: 'llm' };
    }
  } catch {
    // Fallback below
  }
  return { relevancy: fallback, reason: 'Token-overlap fallback after judge error', judgedBy: 'deterministic' };
}

/**
 * Ground-truth page-level Context Precision & Recall.
 */
export function computeContextPrecision(retrievedChunks, expectedFile, expectedPage) {
  if (!retrievedChunks || retrievedChunks.length === 0) return 0;
  const relevant = retrievedChunks.filter(
    c => c.file === expectedFile && Number(c.page) === Number(expectedPage)
  ).length;
  return Number((relevant / retrievedChunks.length).toFixed(4));
}

export function computeContextRecall(retrievedChunks, expectedFile, expectedPage) {
  if (!retrievedChunks || retrievedChunks.length === 0) return 0;
  return retrievedChunks.some(
    c => c.file === expectedFile && Number(c.page) === Number(expectedPage)
  ) ? 1 : 0;
}
