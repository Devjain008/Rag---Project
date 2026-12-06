import { GoogleGenerativeAI } from '@google/generative-ai';
import { logger } from '../utils/logger.js';

export function parseRewriteJson(rawText, fallbackQuestion) {
  if (!rawText || typeof rawText !== 'string') {
    return { rewrittenQuery: fallbackQuestion, wasRewritten: false };
  }
  try {
    const match = rawText.match(/\{[\s\S]*\}/);
    if (!match) return { rewrittenQuery: fallbackQuestion, wasRewritten: false };
    const parsed = JSON.parse(match[0]);
    const rewritten = (parsed.rewrittenQuery || parsed.query || '').trim();
    if (!rewritten) return { rewrittenQuery: fallbackQuestion, wasRewritten: false };
    return {
      rewrittenQuery: rewritten,
      wasRewritten: rewritten.toLowerCase() !== (fallbackQuestion || '').trim().toLowerCase()
    };
  } catch {
    return { rewrittenQuery: fallbackQuestion, wasRewritten: false };
  }
}

export function parseMultiQueryJson(rawText, baseQuery) {
  if (!rawText || typeof rawText !== 'string') return [baseQuery];
  try {
    const match = rawText.match(/\{[\s\S]*\}|\[[\s\S]*\]/);
    if (!match) return [baseQuery];
    const parsed = JSON.parse(match[0]);
    const list = Array.isArray(parsed) ? parsed : parsed.queries;
    if (!Array.isArray(list)) return [baseQuery];
    const clean = list
      .map(q => String(q || '').trim())
      .filter(Boolean)
      .slice(0, 3);
    if (clean.length === 0) return [baseQuery];
    if (!clean.some(q => q.toLowerCase() === baseQuery.toLowerCase())) {
      return [baseQuery, ...clean].slice(0, 3);
    }
    return clean;
  } catch {
    return [baseQuery];
  }
}

const PRONOUN_OR_FOLLOWUP_RE = /\b(it|its|they|them|their|this|that|these|those|he|she|his|her|above|previous|more about|what about|elaborate|explain further)\b/i;

export async function rewriteFollowUpQuery(question, history = [], { apiKey = '', modelName = 'gemini-3.5-flash-lite' } = {}) {
  const recentTurns = (history || []).slice(-12);
  if (recentTurns.length === 0) {
    return { rewrittenQuery: question, wasRewritten: false };
  }

  // Only invoke LLM rewrite if question looks like a follow-up or references prior context
  if (!PRONOUN_OR_FOLLOWUP_RE.test(question) && question.split(/\s+/).length >= 6) {
    return { rewrittenQuery: question, wasRewritten: false };
  }

  if (!apiKey) {
    // Deterministic fallback: append last user topic keyword if pronoun detected
    const lastUser = [...recentTurns].reverse().find(m => m.role === 'user');
    if (lastUser && PRONOUN_OR_FOLLOWUP_RE.test(question)) {
      return {
        rewrittenQuery: `${question} (context: ${lastUser.content.slice(0, 120)})`,
        wasRewritten: true
      };
    }
    return { rewrittenQuery: question, wasRewritten: false };
  }

  try {
    const genAI = new GoogleGenerativeAI(apiKey);
    const model = genAI.getGenerativeModel({
      model: modelName,
      generationConfig: { temperature: 0, maxOutputTokens: 150, responseMimeType: 'application/json' }
    });

    const conv = recentTurns
      .map(m => `${m.role === 'user' ? 'User' : 'Assistant'}: ${(m.content || '').slice(0, 240)}`)
      .join('\n');

    const prompt = `Rewrite the FOLLOW-UP QUESTION into a standalone search query using the CONVERSATION HISTORY. If it is already standalone, return it unchanged.
Return ONLY JSON: {"rewrittenQuery": "..."}

CONVERSATION HISTORY:
${conv}

FOLLOW-UP QUESTION:
${question}`;

    const res = await model.generateContent(prompt);
    return parseRewriteJson(res.response.text(), question);
  } catch (err) {
    logger.warn({ err: err.message }, 'Query rewrite failed; using original query');
    return { rewrittenQuery: question, wasRewritten: false, degraded: true, degradedReason: `rewrite_fallback: ${err.message}` };
  }
}

export async function expandMultiQuery(query, { apiKey = '', modelName = 'gemini-3.5-flash-lite' } = {}) {
  if (!apiKey) {
    return [query];
  }
  try {
    const genAI = new GoogleGenerativeAI(apiKey);
    const model = genAI.getGenerativeModel({
      model: modelName,
      generationConfig: { temperature: 0.2, maxOutputTokens: 180, responseMimeType: 'application/json' }
    });
    const prompt = `Generate 2 alternative search paraphrases for the query below to improve document retrieval recall.
Return ONLY JSON: {"queries": ["...", "..."]}

QUERY: ${query}`;
    const res = await model.generateContent(prompt);
    return parseMultiQueryJson(res.response.text(), query);
  } catch (err) {
    logger.warn({ err: err.message }, 'Multi-query expansion failed; using single query');
    const fallback = [query];
    fallback.degraded = true;
    fallback.degradedReason = `multiquery_fallback: ${err.message}`;
    return fallback;
  }
}
