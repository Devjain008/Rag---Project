export function computeHitAtK(retrieved, expectedFile, expectedPage, k) {
  const top = retrieved.slice(0, k);
  return top.some(c => c.file === expectedFile && Number(c.page) === Number(expectedPage)) ? 1 : 0;
}

export function computeReciprocalRank(retrieved, expectedFile, expectedPage) {
  const idx = retrieved.findIndex(
    c => c.file === expectedFile && Number(c.page) === Number(expectedPage)
  );
  return idx >= 0 ? 1 / (idx + 1) : 0;
}

/**
 * Page-level nDCG@k: deduplicates retrieved chunks by (file, page) so multiple
 * chunks from the same page do not inflate DCG above IDCG (1.0).
 */
export function computeNDCGAtK(retrieved, expectedFile, expectedPage, k = 5) {
  const top = retrieved.slice(0, k);
  const seenPages = new Set();
  let dcg = 0;

  for (let i = 0; i < top.length; i++) {
    const key = `${top[i].file}::${top[i].page}`;
    if (seenPages.has(key)) continue;
    seenPages.add(key);

    const rel = top[i].file === expectedFile && Number(top[i].page) === Number(expectedPage) ? 1 : 0;
    if (rel > 0) {
      dcg += rel / Math.log2(i + 2);
    }
  }

  return Number(Math.min(1, dcg).toFixed(4));
}

export function computePercentile(values, p) {
  if (!values || values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.ceil((p / 100) * sorted.length) - 1;
  return Number(sorted[Math.max(0, Math.min(sorted.length - 1, idx))].toFixed(2));
}
