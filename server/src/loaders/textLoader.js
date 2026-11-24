/**
 * ============================================================================
 * RAG Document Loader: Plain Text Loader
 * ============================================================================
 * Concepts:
 * - Direct ingestion of raw strings or text buffers with metadata tagging.
 * ============================================================================
 */
export class TextLoader {
  /**
   * Load plain string or file buffer
   * @param {string|Buffer} input - Text content or buffer
   * @param {Object} metadata - Optional metadata (e.g. filename)
   * @returns {{ text: string, metadata: Object }}
   */
  static load(input, metadata = {}) {
    const text = typeof input === 'string' ? input : input.toString('utf-8');
    return {
      text: text.trim(),
      metadata: {
        ...metadata,
        sourceType: 'text',
        charCount: text.length
      }
    };
  }
}
