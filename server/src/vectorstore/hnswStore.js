import { cosineSimilarity } from './vectorStore.js';

/**
 * Pure-JS Hierarchical Navigable Small World (HNSW) Approximate Nearest Neighbor Store.
 * Implements VectorStoreInterface: add(chunks), search(vec, k, filter), delete(docId).
 */
export class HNSWStore {
  constructor({ M = 16, efConstruction = 64, efSearch = 40 } = {}) {
    this.M = M;
    this.maxM0 = M * 2;
    this.efConstruction = efConstruction;
    this.efSearch = efSearch;
    this.mL = 1 / Math.log(M);

    this.nodes = new Map(); // id -> { chunk, level, neighbors: Map<level, Set<id>> }
    this.entryPoint = null;
    this.maxLevel = -1;
  }

  get size() {
    return this.nodes.size;
  }

  clear() {
    this.nodes.clear();
    this.entryPoint = null;
    this.maxLevel = -1;
  }

  _randomLevel() {
    const r = Math.max(1e-9, Math.random());
    return Math.floor(-Math.log(r) * this.mL);
  }

  _dist(vecA, vecB) {
    return 1 - cosineSimilarity(vecA, vecB);
  }

  _matchesFilter(chunk, filter = {}) {
    if (!filter) return true;
    if (filter.ownerId && chunk.ownerId && chunk.ownerId !== filter.ownerId) {
      return false;
    }
    if (Array.isArray(filter.documentIds) && filter.documentIds.length > 0) {
      if (!filter.documentIds.includes(chunk.documentId)) return false;
    }
    const page = Number(chunk.page || chunk.metadata?.page || 1);
    if (filter.pageMin != null && page < Number(filter.pageMin)) return false;
    if (filter.pageMax != null && page > Number(filter.pageMax)) return false;
    if (Array.isArray(filter.fileTypes) && filter.fileTypes.length > 0) {
      const ft = (chunk.type || chunk.metadata?.docType || chunk.metadata?.sourceType || 'text').toLowerCase();
      if (!filter.fileTypes.includes(ft)) return false;
    }
    return true;
  }

  _searchLayer(queryVec, entryId, ef, level) {
    const visited = new Set([entryId]);
    const entryNode = this.nodes.get(entryId);
    if (!entryNode) return [];

    const entryDist = this._dist(queryVec, entryNode.chunk.embedding);
    const candidates = [{ id: entryId, dist: entryDist }];
    const results = [{ id: entryId, dist: entryDist }];

    while (candidates.length > 0) {
      candidates.sort((a, b) => a.dist - b.dist);
      const curr = candidates.shift();
      results.sort((a, b) => a.dist - b.dist);
      const worstDist = results[results.length - 1].dist;

      if (curr.dist > worstDist && results.length >= ef) break;

      const node = this.nodes.get(curr.id);
      const neighbors = node?.neighbors.get(level);
      if (!neighbors) continue;

      for (const nId of neighbors) {
        if (visited.has(nId)) continue;
        visited.add(nId);
        const nNode = this.nodes.get(nId);
        if (!nNode) continue;
        const d = this._dist(queryVec, nNode.chunk.embedding);
        if (results.length < ef || d < results[results.length - 1].dist) {
          candidates.push({ id: nId, dist: d });
          results.push({ id: nId, dist: d });
          if (results.length > ef) {
            results.sort((a, b) => a.dist - b.dist);
            results.pop();
          }
        }
      }
    }

    results.sort((a, b) => a.dist - b.dist);
    return results;
  }

  add(chunks = []) {
    for (const chunk of chunks) {
      const emb = chunk?.embedding;
      if (!chunk?.chunkId || (!Array.isArray(emb) && !ArrayBuffer.isView(emb))) continue;
      const level = this._randomLevel();
      const node = {
        chunk,
        level,
        neighbors: new Map()
      };
      for (let l = 0; l <= level; l++) node.neighbors.set(l, new Set());
      this.nodes.set(chunk.chunkId, node);

      if (!this.entryPoint) {
        this.entryPoint = chunk.chunkId;
        this.maxLevel = level;
        continue;
      }

      let currId = this.entryPoint;
      for (let l = this.maxLevel; l > level; l--) {
        const res = this._searchLayer(chunk.embedding, currId, 1, l);
        if (res.length > 0) currId = res[0].id;
      }

      for (let l = Math.min(level, this.maxLevel); l >= 0; l--) {
        const res = this._searchLayer(chunk.embedding, currId, this.efConstruction, l);
        const maxConn = l === 0 ? this.maxM0 : this.M;
        const selected = res.slice(0, maxConn);

        for (const item of selected) {
          if (item.id === chunk.chunkId) continue;
          node.neighbors.get(l).add(item.id);
          const peer = this.nodes.get(item.id);
          if (peer && peer.neighbors.has(l)) {
            peer.neighbors.get(l).add(chunk.chunkId);
            if (peer.neighbors.get(l).size > maxConn) {
              // Prune farthest neighbor
              const peerVec = peer.chunk.embedding;
              const sortedPeers = Array.from(peer.neighbors.get(l))
                .map(id => ({ id, dist: this._dist(peerVec, this.nodes.get(id)?.chunk.embedding || peerVec) }))
                .sort((a, b) => a.dist - b.dist)
                .slice(0, maxConn);
              peer.neighbors.set(l, new Set(sortedPeers.map(p => p.id)));
            }
          }
        }
        if (res.length > 0) currId = res[0].id;
      }

      if (level > this.maxLevel) {
        this.maxLevel = level;
        this.entryPoint = chunk.chunkId;
      }
    }
  }

  search(queryVec, k = 5, filter = null) {
    if (!this.entryPoint || this.nodes.size === 0 || !queryVec) return [];

    let currId = this.entryPoint;
    for (let l = this.maxLevel; l > 0; l--) {
      const res = this._searchLayer(queryVec, currId, 1, l);
      if (res.length > 0) currId = res[0].id;
    }

    const ef = Math.max(this.efSearch, k * 4);
    const candidates = this._searchLayer(queryVec, currId, ef, 0);

    const out = [];
    for (const c of candidates) {
      const node = this.nodes.get(c.id);
      if (!node || !this._matchesFilter(node.chunk, filter)) continue;
      out.push({
        ...node.chunk,
        similarity: Number(Math.max(0, 1 - c.dist).toFixed(4))
      });
      if (out.length >= k) break;
    }
    return out;
  }

  delete(docId) {
    let removed = 0;
    const toDelete = [];
    for (const [id, node] of this.nodes.entries()) {
      if (node.chunk.documentId === docId) toDelete.push(id);
    }
    for (const id of toDelete) {
      const node = this.nodes.get(id);
      if (node) {
        for (const [l, nbrs] of node.neighbors.entries()) {
          for (const nId of nbrs) {
            this.nodes.get(nId)?.neighbors.get(l)?.delete(id);
          }
        }
      }
      this.nodes.delete(id);
      removed++;
    }
    if (this.entryPoint && !this.nodes.has(this.entryPoint)) {
      const first = this.nodes.keys().next();
      this.entryPoint = first.done ? null : first.value;
      this.maxLevel = this.entryPoint ? this.nodes.get(this.entryPoint).level : -1;
    }
    return removed;
  }
}

/**
 * Documented Qdrant Vector Store Adapter Stub.
 * Swap InMemoryVectorStore for QdrantVectorStore by implementing the 3 methods below
 * against @qdrant/js-client-rest (client.upsert / client.search / client.delete).
 */
export class QdrantAdapterStub {
  constructor({ url = 'http://localhost:6333', collection = 'rag_chunks' } = {}) {
    this.url = url;
    this.collection = collection;
  }
  async add(_chunks) {
    throw new Error(`QdrantAdapterStub: configure QDRANT_URL (${this.url}) and install @qdrant/js-client-rest.`);
  }
  async search(_vec, _k, _filter) {
    throw new Error(`QdrantAdapterStub: configure QDRANT_URL (${this.url}) and install @qdrant/js-client-rest.`);
  }
  async delete(_docId) {
    throw new Error(`QdrantAdapterStub: configure QDRANT_URL (${this.url}) and install @qdrant/js-client-rest.`);
  }
}
