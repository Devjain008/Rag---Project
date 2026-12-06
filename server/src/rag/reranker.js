import { GoogleGenerativeAI } from '@google/generative-ai';
import { logger } from '../utils/logger.js';

export function parseRerankJson(rawText) {
  if (!rawText || typeof rawText !== 'string') return null;
  try {
    const match = rawText.match(/\{[\s\S]*\}|\[[\s\S]*\]/);
    if (!match) return null;
    const parsed = JSON.parse(match[0]);
    const list = Array.isArray(parsed) ? parsed : parsed.scores;
    if (!Array.isArray(list)) return null;
    return list;
  } catch {
    return null;
  }
}

/**
 * Rerank top-N candidates down to top-K using a single batched Gemini scoring call.
 * If Gemini is unavailable or fails, preserves fused retrieval order and marks degraded.
 */
export async function rerankCandidates({
  question,
  candidates = [],
  topK = 5,
  apiKey = '',
  modelName = 'gemini-3.5-flash-lite'
}) {
  if (!candidates || candidates.length === 0) return [];
  if (candidates.length <= 1 || !apiKey) {
    return candidates.slice(0, topK).map((c, i) => ({ ...c, rerankScore: c.fusedScore, rank: i + 1 }));
  }

  try {
    const genAI = new GoogleGenerativeAI(apiKey);
    const model = genAI.getGenerativeModel({
      model: modelName,
      generationConfig: { temperature: 0, maxOutputTokens: 300, responseMimeType: 'application/json' }
    });

    const items = candidates
      .slice(0, 20)
      .map((c, idx) => `[${idx}] (${c.file}, p.${c.page}): ${(c.text || c.content || '').slice(0, 280)}`)
      .join('\n\n');

    const prompt = `Score each passage's relevance (0.0 to 1.0) to the QUESTION.
Return ONLY JSON: {"scores": [{"index": 0, "score": 0.92}, ...]}

QUESTION: ${question}

PASSAGES:
${items}`;

    const res = await model.generateContent(prompt);
    const parsed = parseRerankJson(res.response.text());
    if (parsed && parsed.length > 0) {
      const scoreMap = new Map();
      for (const item of parsed) {
        if (typeof item.index === 'number' && typeof item.score === 'number') {
          scoreMap.set(item.index, Math.max(0, Math.min(1, item.score)));
        }
      }
      if (scoreMap.size > 0) {
        return candidates
          .slice(0, 20)
          .map((c, idx) => ({
            ...c,
            rerankScore: Number((scoreMap.get(idx) ?? c.fusedScore).toFixed(4))
          }))
          .sort((a, b) => b.rerankScore - a.rerankScore)
          .slice(0, topK)
          .map((c, idx) => ({ ...c, rank: idx + 1 }));
      }
    }
  } catch (err) {
    logger.warn({ err: err.message }, 'Gemini rerank failed; preserving fused order');
    const fallback = candidates.slice(0, topK).map((c, i) => ({ ...c, rerankScore: c.fusedScore, rank: i + 1 }));
    fallback.degraded = true;
    fallback.degradedReason = `rerank_fallback: ${err.message}`;
    return fallback;
  }

  return candidates.slice(0, topK).map((c, i) => ({ ...c, rerankScore: c.fusedScore, rank: i + 1 }));
}
