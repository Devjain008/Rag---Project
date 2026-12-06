import axios from 'axios';
import * as cheerio from 'cheerio';
import dns from 'dns';
import net from 'net';

const MAX_REDIRECTS = 3;
const MAX_BYTES = 5 * 1024 * 1024;

export function isBlockedIp(ip) {
  if (!ip) return true;
  const clean = ip.replace(/^\[|\]$/g, '').split('%')[0].toLowerCase();

  // IPv4-mapped IPv6 (e.g. ::ffff:127.0.0.1)
  if (clean.startsWith('::ffff:')) {
    return isBlockedIp(clean.slice(7));
  }

  if (net.isIPv4(clean)) {
    const parts = clean.split('.').map(Number);
    const [a, b] = parts;
    if (a === 0) return true; // 0.0.0.0/8
    if (a === 10) return true; // 10.0.0.0/8
    if (a === 127) return true; // 127.0.0.0/8 loopback
    if (a === 169 && b === 254) return true; // 169.254.0.0/16 link-local / metadata
    if (a === 172 && b >= 16 && b <= 31) return true; // 172.16.0.0/12
    if (a === 192 && b === 168) return true; // 192.168.0.0/16
    if (a === 100 && b >= 64 && b <= 127) return true; // CGNAT
    return false;
  }

  if (net.isIPv6(clean)) {
    if (clean === '::' || clean === '::1') return true; // unspecified / loopback
    if (clean.startsWith('fe80:') || clean.startsWith('fe9') || clean.startsWith('fea') || clean.startsWith('feb')) return true; // link-local fe80::/10
    if (clean.startsWith('fc') || clean.startsWith('fd')) return true; // unique local fc00::/7
    return false;
  }

  return true;
}

export class WebLoader {
  static async validateUrlAndDns(rawUrl, dnsLookup = dns.promises.lookup) {
    let parsed;
    try {
      parsed = new URL(rawUrl);
    } catch {
      const err = new Error('Invalid URL format');
      err.statusCode = 400;
      throw err;
    }

    if (!['http:', 'https:'].includes(parsed.protocol)) {
      const err = new Error('Only http:// and https:// URLs are supported');
      err.statusCode = 400;
      throw err;
    }

    const host = parsed.hostname.replace(/^\[|\]$/g, '').toLowerCase();
    if (host === 'localhost' || host.endsWith('.local') || host === 'metadata.google.internal') {
      const err = new Error('Blocked internal or localhost URL');
      err.statusCode = 403;
      err.code = 'SSRF_BLOCKED';
      throw err;
    }

    if (net.isIP(host)) {
      if (isBlockedIp(host)) {
        const err = new Error('Blocked private, loopback, or metadata IP address');
        err.statusCode = 403;
        err.code = 'SSRF_BLOCKED';
        throw err;
      }
      return parsed.toString();
    }

    let records;
    try {
      records = await dnsLookup(host, { all: true });
    } catch {
      const err = new Error(`DNS resolution failed for host: ${host}`);
      err.statusCode = 400;
      throw err;
    }

    if (!records || records.length === 0) {
      const err = new Error(`No DNS records found for host: ${host}`);
      err.statusCode = 400;
      throw err;
    }

    for (const rec of records) {
      if (isBlockedIp(rec.address)) {
        const err = new Error(`Blocked resolved private/loopback IP (${rec.address})`);
        err.statusCode = 403;
        err.code = 'SSRF_BLOCKED';
        throw err;
      }
    }

    return parsed.toString();
  }

  static async load(rawUrl, { dnsLookup = dns.promises.lookup, httpClient = axios } = {}) {
    let currentUrl = await this.validateUrlAndDns(rawUrl, dnsLookup);

    for (let hop = 0; hop <= MAX_REDIRECTS; hop++) {
      const response = await httpClient.get(currentUrl, {
        headers: {
          'User-Agent': 'DocAsk-RAG/1.0'
        },
        timeout: 15000,
        maxRedirects: 0,
        maxContentLength: MAX_BYTES,
        maxBodyLength: MAX_BYTES,
        validateStatus: s => s >= 200 && s < 400
      });

      if (response.status >= 300 && response.status < 400) {
        const location = response.headers?.location;
        if (!location) {
          throw new Error('Redirect response missing Location header');
        }
        const nextUrl = new URL(location, currentUrl).toString();
        currentUrl = await this.validateUrlAndDns(nextUrl, dnsLookup);
        continue;
      }

      const contentType = (response.headers?.['content-type'] || '').toLowerCase();
      if (!contentType.includes('text/html') && !contentType.includes('text/plain')) {
        const err = new Error(`Unsupported remote Content-Type "${contentType}". Allowed: text/html, text/plain`);
        err.statusCode = 415;
        throw err;
      }

      const rawData = typeof response.data === 'string' ? response.data : String(response.data || '');
      let title = currentUrl;
      let cleanText = '';

      if (contentType.includes('text/plain')) {
        cleanText = rawData.trim();
      } else {
        const $ = cheerio.load(rawData);
        $('script, style, nav, footer, header, noscript, svg, iframe, aside').remove();
        title = $('title').text().trim() || currentUrl;
        let bodyText = $('main, article, .content, #content, .post-content').text();
        if (!bodyText || !bodyText.trim()) bodyText = $('body').text();
        cleanText = bodyText
          .split('\n')
          .map(line => line.trim())
          .filter(Boolean)
          .join('\n');
      }

      if (!cleanText) {
        throw new Error('No readable text content found at URL');
      }

      return {
        title,
        text: cleanText,
        pages: [{ pageNumber: 1, text: cleanText }],
        numPages: 1,
        url: currentUrl,
        metadata: {
          sourceType: 'url',
          sourceUrl: currentUrl,
          title,
          crawledAt: new Date().toISOString()
        }
      };
    }

    throw new Error('Too many redirects');
  }
}
