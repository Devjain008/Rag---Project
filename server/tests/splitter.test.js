import { describe, it, expect } from 'vitest';
import { RecursiveCharacterTextSplitter } from '../src/splitters/recursiveTextSplitter.js';

describe('RecursiveCharacterTextSplitter', () => {
  it('splits text into chunks respecting chunkSize and overlap', () => {
    const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 100, chunkOverlap: 20 });
    const text =
      'Paragraph one has enough words to fill a small chunk easily.\n\n' +
      'Paragraph two also has plenty of words so that the splitter must separate them cleanly.';
    const chunks = splitter.splitText(text, { filename: 'test.txt' });

    expect(chunks.length).toBeGreaterThanOrEqual(2);
    expect(chunks[0].chunkIndex).toBe(0);
    expect(chunks[1].chunkIndex).toBe(1);
    expect(chunks[0].chunkId).not.toBe(chunks[1].chunkId);
    expect(chunks[1].content.length).toBeGreaterThan(0);
  });

  it('preserves page metadata when splitting pages', () => {
    const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 200, chunkOverlap: 20 });
    const chunks = splitter.splitPages(
      [
        { pageNumber: 1, text: 'Page one content.' },
        { pageNumber: 2, text: 'Page two content.' }
      ],
      { filename: 'doc.pdf' }
    );

    expect(chunks).toHaveLength(2);
    expect(chunks[0].page).toBe(1);
    expect(chunks[1].page).toBe(2);
  });

  it('throws on invalid chunkOverlap >= chunkSize', () => {
    expect(() => new RecursiveCharacterTextSplitter({ chunkSize: 100, chunkOverlap: 100 })).toThrow();
  });
});
