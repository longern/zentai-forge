import type { Block } from './template.ts'

// Equalising feed can move one side of a narrow slot all the way across
// the other without flipping a triangle. Retain each close point on its
// own side of the original closest feature, in material coordinates.
export function rimSpacing(b: Block, original: Float64Array, proposed = original) {
  const owner = new Uint8Array(b.paperNodes)
  b.triangles.forEach((v, j) => {
    owner[v] = b.panel[Math.floor(j / 3)]
  })
  const points = new Set<number>()
  const edges: { a: number; c: number; lo: number; hi: number }[] = []
  for (const { points: q } of b.seams) {
    for (const k of q) points.add(k)
    for (let j = 2; j < q.length; j++) {
      const a = q[j - 2],
        c = q[j]
      edges.push({
        a,
        c,
        lo: Math.min(original[2 * a], original[2 * c]),
        hi: Math.max(original[2 * a], original[2 * c]),
      })
    }
  }
  edges.sort((a, c) => a.lo - c.lo)
  // In a large size the two edges of a dart may approach each other by
  // several centimetres. Include the relative motion in the broad phase.
  // Using the relative displacement cancels translations of an entire panel.
  const motion = new Float64Array(original.length)
  let radius = 0
  for (const i of points) {
    const u = (motion[2 * i] = proposed[2 * i] - original[2 * i])
    const v = (motion[2 * i + 1] = proposed[2 * i + 1] - original[2 * i + 1])
    radius = Math.max(radius, Math.hypot(u, v))
  }
  const reach = 7 + 2 * radius
  const rows: number[] = []
  for (const i of points) {
    for (const { a, c, lo, hi } of edges) {
      const x = original[2 * i],
        y = original[2 * i + 1]
      if (lo > x + reach) break
      if (hi < x - reach || i === a || i === c || owner[i] !== owner[a]) continue
      if (
        Math.min(original[2 * a + 1], original[2 * c + 1]) > y + reach ||
        Math.max(original[2 * a + 1], original[2 * c + 1]) < y - reach
      )
        continue
      const dx = original[2 * c] - original[2 * a],
        dy = original[2 * c + 1] - original[2 * a + 1]
      const u = x - original[2 * a],
        v = y - original[2 * a + 1]
      const t = Math.max(0, Math.min(1, (u * dx + v * dy) / (dx * dx + dy * dy)))
      const h = u - t * dx,
        k = v - t * dy,
        len = Math.hypot(h, k)
      if (len > 7) {
        const approach = (j: number) =>
          ((motion[2 * j] - motion[2 * i]) * h + (motion[2 * j + 1] - motion[2 * i + 1]) * k) / len
        if (len > 7 + Math.max(approach(a), approach(c))) continue
      }
      if (!(len > 1e-6)) throw Error('母版缝线相交')
      rows.push(2 * i, 2 * a, 2 * c, h / len, k / len, Math.min(1.5, len * 0.7))
    }
  }
  return function repel(p: Float64Array, rhs: Float64Array) {
    for (let j = 0; j < rows.length; j += 6) {
      const i = rows[j],
        a = rows[j + 1],
        c = rows[j + 2]
      const x = rows[j + 3],
        y = rows[j + 4],
        gap = rows[j + 5]
      // Recompute the current point of closest approach. A witness
      // fixed at the initial edge parameter misses sliding contacts.
      const u = p[i] - p[a],
        v = p[i + 1] - p[a + 1],
        dx = p[c] - p[a],
        dy = p[c + 1] - p[a + 1]
      const t = Math.max(0, Math.min(1, (u * dx + v * dy) / (dx * dx + dy * dy)))
      const d = x * (u - dx * t) + y * (v - dy * t)
      if (d >= gap) continue
      const k = 0.26 * (gap - d)
      rhs[i] += k * x
      rhs[i + 1] += k * y
      rhs[a] -= k * x * (1 - t)
      rhs[a + 1] -= k * y * (1 - t)
      rhs[c] -= k * x * t
      rhs[c + 1] -= k * y * t
    }
  }
}
