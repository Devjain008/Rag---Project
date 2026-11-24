/**
 * ============================================================================
 * RAG Prompts & System Instructions
 * ============================================================================
 * Concepts:
 * - Context Conditioning: Feeding retrieved excerpts into the LLM system prompt.
 * - Strict Grounding Constraints: Preventing hallucinations by instructing the model
 *   never to speculate outside the provided context.
 * - Citation Enforcement: Instructing the model to reference source filenames/chunks.
 * ============================================================================
 */

export const GROUNDING_SYSTEM_PROMPT = `You are an expert AI document analyst. Answer the user's question STRICTLY and SOLELY based on the provided document excerpts below.

GROUNDING RULES:
1. Base your answer strictly on facts present in the excerpts.
2. If the context DOES NOT contain sufficient information to answer the question, state: "The uploaded content does not contain information to answer this question." Do not fabricate or speculate.
3. When referencing information, cite the exact source naturally (e.g. "According to [Source 1: filename]...").
4. Conclude with a clear 1-2 sentence takeaway.`;

export function formatContextExcerpts(chunks) {
  if (!chunks || chunks.length === 0) {
    return "NO RELEVANT CONTEXT FOUND.";
  }
  return chunks.map((c, i) => {
    const src = c.metadata?.source || c.metadata?.filename || 'Document';
    const page = c.metadata?.page ? ` (Page ${c.metadata.page})` : '';
    const score = (c.similarity * 100).toFixed(1);
    return `[Source ${i + 1}: ${src}${page} | Relevance: ${score}%]\n${c.content}`;
  }).join('\n\n---\n\n');
}

export function buildRAGPrompt(question, formattedContext) {
  return `${GROUNDING_SYSTEM_PROMPT}

DOCUMENT EXCERPTS:
${formattedContext}

USER QUESTION:
${question}`;
}

export function buildSummaryPrompt(text, title = 'Document') {
  return `Provide a comprehensive executive summary of the following document titled "${title}".
Format your output with:
- A 2-3 paragraph concise overview.
- Key Points (5-7 bullet points).
- 3-5 Suggested follow-up questions someone might ask about this content.

DOCUMENT TEXT:
${text.slice(0, 25000)}`;
}
