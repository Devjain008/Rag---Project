import axios from 'axios';
import * as cheerio from 'cheerio';

export class WebLoader {
  static validateUrl(rawUrl) {
    let parsed;
    try {
      parsed = new URL(rawUrl);
    } catch {
      throw new Error('Invalid URL format');
    }
    if (!['http:', 'https:'].includes(parsed.protocol)) {
      throw new Error('Only http:// and https:// URLs are supported');
    }
    const host = parsed.hostname.toLowerCase();
    if (host === '169.254.169.254' || host === 'metadata.google.internal') {
      throw new Error('Blocked metadata host');
    }
    return parsed.toString();
  }

  static async load(rawUrl) {
    const url = this.validateUrl(rawUrl);
    try {
      const response = await axios.get(url, {
        headers: {
          'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        },
        timeout: 15000,
        maxContentLength: 5 * 1024 * 1024
      });

      const $ = cheerio.load(response.data);
      $('script, style, nav, footer, header, noscript, svg, iframe, aside').remove();

      const title = $('title').text().trim() || url;
      let bodyText = $('main, article, .content, #content, .post-content').text();
      if (!bodyText || !bodyText.trim()) {
        bodyText = $('body').text();
      }

      const cleanText = bodyText
        .split('\n')
        .map(line => line.trim())
        .filter(line => line.length > 0)
        .join('\n');

      if (!cleanText) {
        throw new Error('No readable text content found at URL');
      }

      return {
        title,
        text: cleanText,
        pages: [{ pageNumber: 1, text: cleanText }],
        numPages: 1,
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
