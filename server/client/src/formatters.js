export function fmtPct(val) {
  if (val == null || Number.isNaN(Number(val))) return null;
  return `${(Number(val) * 100).toFixed(1)}%`;
}

export function fmtMrr(val) {
  if (val == null || Number.isNaN(Number(val))) return null;
  return Number(val).toFixed(3);
}

export function fmtMs(val) {
  if (val == null || Number.isNaN(Number(val))) return null;
  const n = Number(val);
  return Number.isInteger(n) ? `${n} ms` : `${n.toFixed(2)} ms`;
}
