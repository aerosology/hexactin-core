/** Values, the largest first, and vectors of a symmetric matrix, turned until it is diagonal (Jacobi). `vectors[i]` belongs to `values[i]`. */
export function eigen(matrix: readonly (readonly number[])[]): { readonly values: number[]; readonly vectors: number[][] } {
  const n = matrix.length;
  const a = matrix.map((row) => Float64Array.from(row));
  const v = a.map((_, i) => Float64Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  const at = (m: Float64Array[], i: number, j: number) => m[i]?.[j] ?? 0;
  const put = (m: Float64Array[], i: number, j: number, x: number) => {
    const row = m[i];
    if (row) row[j] = x;
  };
  const size = Math.sqrt(a.reduce((sum, row) => sum + row.reduce((s, x) => s + x * x, 0), 0));
  for (let sweep = 0; sweep < 50; sweep++) {
    let rest = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) rest += at(a, p, q) ** 2;
    if (Math.sqrt(rest) <= 1e-15 * size) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const off = at(a, p, q);
        if (off === 0) continue;
        const half = (at(a, q, q) - at(a, p, p)) / (2 * off);
        const tan = (half < 0 ? -1 : 1) / (Math.abs(half) + Math.sqrt(1 + half * half));
        const cos = 1 / Math.sqrt(1 + tan * tan);
        const sin = tan * cos;
        for (let k = 0; k < n; k++) {
          const [x, y] = [at(a, k, p), at(a, k, q)];
          put(a, k, p, cos * x - sin * y);
          put(a, k, q, sin * x + cos * y);
        }
        for (let k = 0; k < n; k++) {
          const [x, y] = [at(a, p, k), at(a, q, k)];
          put(a, p, k, cos * x - sin * y);
          put(a, q, k, sin * x + cos * y);
          const [s, t] = [at(v, p, k), at(v, q, k)];
          put(v, p, k, cos * s - sin * t);
          put(v, q, k, sin * s + cos * t);
        }
      }
    }
  }
  const order = [...a.keys()].sort((i, j) => at(a, j, j) - at(a, i, i));
  return { values: order.map((i) => at(a, i, i)), vectors: order.map((i) => [...(v[i] ?? [])]) };
}
