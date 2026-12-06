function matchesExpectedPage(chunk, expectedFile, expectedPage) {
  if (chunk.file !== expectedFile) return false;
  if (Array.isArray(expectedPage)) {
    return expectedPage.map(Number).includes(Number(chunk.page));
  }
  return Number(chunk.page) === Number(expectedPage);
}

export function computeHitAtK(retrieved, expectedFile, expectedPage, k) {
  const top = retrieved.slice(0, k);
  return top.some(c => matchesExpectedPage(c, expectedFile, expectedPage)) ? 1 : 0;
}

export function computeReciprocalRank(retrieved, expectedFile, expectedPage) {
  const idx = retrieved.findIndex(c => matchesExpectedPage(c, expectedFile, expectedPage));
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

    const rel = matchesExpectedPage(top[i], expectedFile, expectedPage) ? 1 : 0;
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

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function computeBootstrapCI(values, iterations = 1000, confidence = 0.95, seed = 42) {
  if (!values || values.length === 0) {
    return { mean: 0, lower: 0, upper: 0 };
  }
  const n = values.length;
  const mean = values.reduce((s, v) => s + v, 0) / n;
  const rng = mulberry32(seed);
  const samples = new Array(iterations);

  for (let i = 0; i < iterations; i++) {
    let sum = 0;
    for (let j = 0; j < n; j++) {
      sum += values[Math.floor(rng() * n)];
    }
    samples[i] = sum / n;
  }

  samples.sort((a, b) => a - b);
  const alpha = (1 - confidence) / 2;
  const lowerIdx = Math.max(0, Math.floor(alpha * iterations));
  const upperIdx = Math.min(iterations - 1, Math.ceil((1 - alpha) * iterations) - 1);

  return {
    mean: Number(mean.toFixed(4)),
    lower: Number(samples[lowerIdx].toFixed(4)),
    upper: Number(samples[upperIdx].toFixed(4))
  };
}

export function intervalsOverlap(ciA, ciB) {
  if (!ciA || !ciB) return true;
  return !(ciA.upper < ciB.lower || ciB.upper < ciA.lower);
}
