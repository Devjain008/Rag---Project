import pdfParse from 'pdf-parse';

export class PDFLoader {
  /**
   * Load and parse a PDF buffer into page-level structured text and metadata.
   * Uses pdf-parse pagerender hook to preserve exact page boundaries.
   */
  static async load(buffer, metadata = {}) {
    if (!buffer || !Buffer.isBuffer(buffer) || buffer.length === 0) {
      throw new Error('PDFLoader received an empty or invalid buffer');
    }

    const pages = [];

    const options = {
      pagerender: async (pageData) => {
        const textContent = await pageData.getTextContent({
          normalizeWhitespace: false,
          disableCombineTextItems: false
        });
        let lastY = null;
        let text = '';
        for (const item of textContent.items) {
          if (lastY === item.transform[5] || lastY === null) {
            text += item.str;
          } else {
            text += '\n' + item.str;
          }
          lastY = item.transform[5];
        }
        const cleaned = text.trim();
        pages.push({
          pageNumber: pages.length + 1,
          text: cleaned
        });
        return cleaned;
      }
    };

    try {
      const data = await pdfParse(new Uint8Array(buffer), options);
      const nonEmptyPages = pages.filter(p => p.text && p.text.length > 0);
      const fullText = nonEmptyPages.map(p => p.text).join('\n\n') || (data.text || '').trim();

      return {
        text: fullText,
        pages: nonEmptyPages.length > 0 ? nonEmptyPages : [{ pageNumber: 1, text: fullText }],
        numPages: data.numpages || Math.max(1, pages.length),
        metadata: {
          ...metadata,
          sourceType: 'pdf',
          numPages: data.numpages || Math.max(1, pages.length),
          info: data.info || {}
        }
      };
    } catch (error) {
      throw new Error(`PDFLoader failed to parse document: ${error.message}`);
    }
  }
}
