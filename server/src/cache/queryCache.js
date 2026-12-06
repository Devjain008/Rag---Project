export class LRUCache {
  constructor(maxSize = 500) {
    this.maxSize = maxSize;
    this.map = new Map();
  }

  get(key) {
    if (!this.map.has(key)) return undefined;
    const val = this.map.get(key);
    this.map.delete(key);
    this.map.set(key, val);
    return val;
  }

  set(key, val) {
    if (this.map.has(key)) {
      this.map.delete(key);
    } else if (this.map.size >= this.maxSize) {
      const oldestKey = this.map.keys().next().value;
      this.map.delete(oldestKey);
    }
    this.map.set(key, val);
  }

  clear() {
    this.map.clear();
  }

  get size() {
    return this.map.size;
  }
}

export function normalizeQueryText(q) {
  return (q || '').trim().toLowerCase().replace(/\s+/g, ' ');
}

export const embeddingCache = new LRUCache(500);
