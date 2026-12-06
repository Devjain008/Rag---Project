# Future Work: Approximate Nearest Neighbor (HNSW / Qdrant)

This directory archives the prototype pure-JS `HNSWStore`, `QdrantAdapterStub`, and `runBenchmarks.js` removed during scope reduction.

## Why It Was Removed From the Core App
- Our current corpus fits comfortably in memory with exact cosine similarity (`~1-5 ms` p95 for `<10k` chunks).
- On isotropic 768-D vectors with low `M=6` / `efSearch=24`, the pure-JS HNSW prototype achieved only `4%-48%` recall@10 in benchmarks (`benchmarks.json`).
- Keeping a single exact `MemoryVectorStore` + MongoDB `Chunk` collection makes the system far simpler to explain and debug.

## How to Add It Back for >50k Chunks
1. For production scale (`>50k` chunks), use **MongoDB Atlas Vector Search** (`$vectorSearch` stage on the `chunks` collection), **Qdrant** (via `QdrantAdapterStub`), or native `hnswlib-node`.
2. Restore `HNSWStore` behind `VectorStoreInterface` with tuned `M >= 16`, `efConstruction >= 100`, `efSearch >= 64` and run `runBenchmarks.js` to verify `>95%` recall@10 before enabling in production.
