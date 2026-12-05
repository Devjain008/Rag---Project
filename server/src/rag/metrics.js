// Pricing for Gemini 2.5 Flash (USD per 1M tokens)
const MODEL_PRICING = {
  'gemini-3.5-flash-lite': { inputPer1M: 0.10, outputPer1M: 0.40 },
  'gemini-2.5-flash': { inputPer1M: 0.15, outputPer1M: 0.60 },
  'gemini-2.0-flash': { inputPer1M: 0.10, outputPer1M: 0.40 },
  'gemini-1.5-flash': { inputPer1M: 0.075, outputPer1M: 0.30 }
};

export function estimateTokens(text) {
  if (!text || typeof text !== 'string') return 0;
  return Math.ceil(text.length / 4);
}

export function calculateEstimatedCost(model, inputTokens, outputTokens) {
  const rates = MODEL_PRICING[model] || MODEL_PRICING['gemini-2.5-flash'];
  const cost =
    (inputTokens / 1_000_000) * rates.inputPer1M +
    (outputTokens / 1_000_000) * rates.outputPer1M;
  return Number(cost.toFixed(6));
}

/**
 * Deterministic lexical groundedness fallback when LLM-as-judge is skipped or offline.
 * Measures the fraction of non-stopword answer tokens that appear in the retrieved chunks.
 */
export function computeLexicalGroundedness(answer, chunks) {
  if (!answer || !chunks || chunks.length === 0) return 0;
  const contextText = chunks.map(c => (c.text || c.content || '').toLowerCase()).join(' ');
  const contextTokens = new Set(contextText.match(/[a-z0-9]{3,}/g) || []);
  const answerTokens = (answer.toLowerCase().match(/[a-z0-9]{3,}/g) || []);
  if (answerTokens.length === 0) return 0;

  let supported = 0;
  for (const tok of answerTokens) {
    if (contextTokens.has(tok)) supported++;
  }
  return Number(Math.min(1, supported / answerTokens.length).toFixed(3));
}

export function parseJudgeJson(rawText) {
  if (!rawText) return null;
  try {
    const match = rawText.match(/\{[\s\S]*\}/);
    if (!match) return null;
    const parsed = JSON.parse(match[0]);
    if (typeof parsed.groundedness === 'number') {
      return {
        groundedness: Number(Math.max(0, Math.min(1, parsed.groundedness)).toFixed(3)),
        reason: parsed.reason || ''
      };
    }
    return null;
  } catch {
    return null;
  }
}

export function percentile(sortedValues, p) {
  if (!sortedValues || sortedValues.length === 0) return 0;
  const sorted = [...sortedValues].sort((a, b) => a - b);
  const idx = Math.ceil((p / 100) * sorted.length) - 1;
  return sorted[Math.max(0, Math.min(sorted.length - 1, idx))];
}
