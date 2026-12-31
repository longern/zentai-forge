// Measure each side in its own material axes. Before closure each
// cut edge is free. After closure, adjacent panels can transmit a moment.
export function hinges(
  p: Float64Array,
  paper: Uint16Array,
  t: Uint16Array,
  diagonal: Float64Array,
  D: number,
) {
  const n = diagonal.length
  const rows = Array.from({ length: n }, () => new Map<number, number>())
  const edges = new Map<number, number>()
  function frame(u: number, v: number, z: number) {
    const a = 2 * paper[u],
      b = 2 * paper[v],
      c = 2 * paper[z]
    const x = p[b] - p[a],
      y = p[b + 1] - p[a + 1],
      dx = p[c] - p[a],
      dy = p[c + 1] - p[a + 1]
    const length = Math.hypot(x, y)
    return [(x * dx + y * dy) / (length * length), Math.abs(x * dy - y * dx) / length, length]
  }
  for (let f = 0; f < paper.length; f += 3) {
    for (let k = 0; k < 3; k++) {
      const z = f + ((k + 2) % 3),
        u = f + k,
        v = f + ((k + 1) % 3)
      const a = t[u],
        b = t[v]
      const q = edges.get(b * n + a)
      if (q === undefined) {
        edges.set(a * n + b, z)
        continue
      }
      edges.delete(b * n + a)
      const g = q - (q % 3)
      const [r, h, x] = frame(u, v, z),
        [s, l, y] = frame(g + ((q + 2) % 3), g + ((q + 1) % 3), q)
      // In each triangle the slope from a point on the shared edge
      // toward the opposite vertex is affine. The slopes cancel on a
      // flat sheet. The energy is kappa/2 times their squared sum.
      // Scale by mean edge length over centroid separation. All lengths
      // are in mm and the assumed rigidity D is in µN m.
      const w = [(r - 1) / h + (s - 1) / l, -r / h - s / l, 1 / h, 1 / l],
        ids = [a, b, t[z], t[q]]
      const kappa = (1.5 * D * (x + y)) / (h + l)
      for (let i = 0; i < 4; i++) {
        const m = ids[i]
        diagonal[m] += kappa * w[i] * w[i]
        const row = rows[m]
        for (let j = 0; j < 4; j++) {
          if (i === j) continue
          const e = ids[j]
          row.set(e, (row.get(e) ?? 0) - kappa * w[i] * w[j])
        }
      }
    }
  }
  return rows
}
