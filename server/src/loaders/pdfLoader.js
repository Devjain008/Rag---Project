/**
 * ============================================================================
 * RAG Document Loader: PDF Loader
 * ============================================================================
 * Concepts:
 * - Document Loading in LangChain: Converts raw unstructured binary into structured
 *   Document objects containing text page content and metadata (page numbers, filename).
 * ============================================================================
 */
import pdfParse from 'pdf-parse';

export class PDFLoader {
  /**
   * Load and parse a PDF buffer into structured document text and page metadata
   * @param {Buffer} buffer - Raw PDF buffer
   * @param {Object} metadata - Initial metadata (e.g. filename, size)
   * @returns {Promise<{ text: string, numPages: number, metadata: Object }>}
   */
  static async load(buffer, metadata = {}) {
    try {
      const data = await pdfParse(buffer);
      return {
        text: data.text || '',
        numPages: data.numpages || 1,
        metadata: {
          ...metadata,
          sourceType: 'pdf',
          numPages: data.numpages || 1,
          info: data.info || {}
        }
      };
    } catch (error) {
      throw new Error(`PDFLoader failed to parse document: ${error.message}`);
    }
  }
}
