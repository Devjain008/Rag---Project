/**
 * ============================================================================
 * RAG Text Splitter: Recursive Character Text Splitter
 * ============================================================================
 * Concepts (LangChain standard):
 * - Chunking: Splits large documents into manageable pieces so that retrieval
 *   can find specific, targeted answers without exceeding LLM context windows.
 * - Hierarchy of Separators: Tries splitting by paragraphs ("\n\n"), then lines ("\n"),
 *   then sentences (". "), words (" "), and characters ("") to keep semantic units together.
 * - Chunk Overlap: Retains a sliding window of characters from the previous chunk
 *   so boundary context isn't lost during retrieval.
 * ============================================================================
 */
export class RecursiveCharacterTextSplitter {
  /**
   * @param {Object} options
   * @param {number} [options.chunkSize=500] - Target character length per chunk
   * @param {number} [options.chunkOverlap=50] - Number of characters to overlap between adjacent chunks
   * @param {string[]} [options.separators] - Priority list of delimiter strings
   */
  constructor({
    chunkSize = 500,
    chunkOverlap = 50,
    separators = ['\n\n', '\n', '. ', ' ', '']
  } = {}) {
    this.chunkSize = chunkSize;
    this.chunkOverlap = chunkOverlap;
    this.separators = separators;
  }

  /**
   * Split a document text string into an array of chunk objects with metadata
   * @param {string} text - Full raw document text
   * @param {Object} baseMetadata - Metadata to attach to each chunk
   * @returns {Array<{ chunkId: string, chunkIndex: number, content: string, charCount: number, metadata: Object }>}
   */
  splitText(text, baseMetadata = {}) {
    if (!text || !text.trim()) return [];

    let pieces = [text.trim()];

    for (const separator of this.separators) {
      const nextPieces = [];
      for (const piece of pieces) {
        if (piece.length > this.chunkSize) {
          const splits = separator ? piece.split(separator) : piece.split('');
          let current = '';

          for (const item of splits) {
            const candidate = current ? current + separator + item : item;
            if (candidate.length <= this.chunkSize) {
              current = candidate;
            } else {
              if (current.trim()) nextPieces.push(current.trim());
              current = item;
            }
          }
          if (current.trim()) nextPieces.push(current.trim());
        } else {
          nextPieces.push(piece);
        }
      }
      pieces = nextPieces;
    }

    // Apply chunk overlap and assign chunk IDs & indexes
    const chunks = [];
    for (let i = 0; i < pieces.length; i++) {
      let content = pieces[i];

      // Prepend overlap from previous chunk if configured
      if (this.chunkOverlap > 0 && i > 0) {
        const prev = pieces[i - 1];
        const overlapSlice = prev.slice(-this.chunkOverlap);
        content = overlapSlice + ' ' + content;
      }

      chunks.push({
        chunkId: `chunk_${i}_${Date.now()}`,
        chunkIndex: i,
        content: content.trim(),
        charCount: content.length,
        metadata: {
          ...baseMetadata,
          chunkIndex: i,
          totalChunks: pieces.length,
          chunkSize: this.chunkSize,
          chunkOverlap: this.chunkOverlap
        }
      });
    }

    return chunks;
  }
}
