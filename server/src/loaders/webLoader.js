/**
 * ============================================================================
 * RAG Document Loader: Web Loader
 * ============================================================================
 * Concepts:
 * - Web Scraping & Cleaning: Fetches remote HTML, strips navigational noise,
 *   scripts, footers, and styles, extracting the core article/body text.
 * ============================================================================
 */
import axios from 'axios';
import * as cheerio from 'cheerio';

export class WebLoader {
  /**
   * Scrape and sanitize text content from a web URL
   * @param {string} url - Target web address
   * @returns {Promise<{ title: string, text: string, url: string, metadata: Object }>}
   */
  static async load(url) {
    try {
      const response = await axios.get(url, {
        headers: {
          'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        },
        timeout: 15000
      });

      const $ = cheerio.load(response.data);

      // Strip non-content elements
      $('script, style, nav, footer, header, noscript, svg, iframe, aside').remove();

      const title = $('title').text().trim() || url;
      let bodyText = $('main, article, .content, #content, .post-content').text();
      if (!bodyText || !bodyText.trim()) {
        bodyText = $('body').text();
      }

      // Normalize whitespace and blank lines
      const cleanText = bodyText
        .split('\n')
        .map(line => line.trim())
        .filter(line => line.length > 0)
        .join('\n');

      return {
        title,
        text: cleanText,
        url,
        metadata: {
          sourceType: 'web',
          sourceUrl: url,
          title,
          crawledAt: new Date().toISOString()
        }
      };
    } catch (error) {
      throw new Error(`WebLoader failed to fetch URL (${url}): ${error.message}`);
    }
  }
}
