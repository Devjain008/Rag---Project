import crypto from 'crypto';

export class RecursiveCharacterTextSplitter {
  constructor({
    chunkSize = 500,
    chunkOverlap = 50,
    separators = ['\n\n', '\n', '. ', ' ', '']
  } = {}) {
    if (chunkSize < 50 || chunkSize > 8000) {
      throw new Error('chunkSize must be between 50 and 8000');
    }
    if (chunkOverlap < 0 || chunkOverlap >= chunkSize) {
      throw new Error('chunkOverlap must be >= 0 and less than chunkSize');
    }
    this.chunkSize = chunkSize;
    this.chunkOverlap = chunkOverlap;
    this.separators = separators;
  }

  _splitSingleText(text) {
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
              if (item.length > this.chunkSize && separator === '') {
                nextPieces.push(item);
                current = '';
              } else {
                current = item;
              }
            }
          }
          if (current.trim()) nextPieces.push(current.trim());
        } else {
          nextPieces.push(piece);
        }
      }
      pieces = nextPieces;
    }

    return pieces.filter(Boolean);
  }

  splitText(text, baseMetadata = {}) {
    const pieces = this._splitSingleText(text);
    const chunks = [];
    for (let i = 0; i < pieces.length; i++) {
      let content = pieces[i];
      if (this.chunkOverlap > 0 && i > 0) {
        const prev = pieces[i - 1];
        const overlapSlice = prev.slice(-this.chunkOverlap);
        content = overlapSlice + ' ' + content;
      }

      chunks.push({
        chunkId: `chk_${crypto.randomUUID().slice(0, 12)}`,
        chunkIndex: i,
        page: baseMetadata.page || 1,
        content: content.trim(),
        charCount: content.trim().length,
        metadata: {
          ...baseMetadata,
          page: baseMetadata.page || 1,
          chunkIndex: i,
          totalChunks: pieces.length,
          chunkSize: this.chunkSize,
          chunkOverlap: this.chunkOverlap
        }
      });
    }
    return chunks;
  }

  /**
   * Split an array of { pageNumber, text } preserving exact page metadata per chunk.
   */
  splitPages(pages, baseMetadata = {}) {
    if (!Array.isArray(pages) || pages.length === 0) return [];
    const allChunks = [];
    let globalIndex = 0;

    for (const pageObj of pages) {
      const pageNum = pageObj.pageNumber || 1;
      const pieces = this._splitSingleText(pageObj.text);

      for (let i = 0; i < pieces.length; i++) {
        let content = pieces[i];
        if (this.chunkOverlap > 0 && i > 0) {
          const prev = pieces[i - 1];
          content = prev.slice(-this.chunkOverlap) + ' ' + content;
        }
        const trimmed = content.trim();
        allChunks.push({
          chunkId: `chk_${crypto.randomUUID().slice(0, 12)}`,
          chunkIndex: globalIndex++,
          page: pageNum,
          content: trimmed,
          charCount: trimmed.length,
          metadata: {
            ...baseMetadata,
            page: pageNum,
            chunkIndex: globalIndex - 1,
            chunkSize: this.chunkSize,
            chunkOverlap: this.chunkOverlap
          }
        });
      }
    }

    for (const chunk of allChunks) {
      chunk.metadata.totalChunks = allChunks.length;
    }
    return allChunks;
  }
}
