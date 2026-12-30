import type { XY } from './allowance.ts'

export function nearestEdge([x, y]: number[], path: XY[]) {
  let last = path.at(-1)!,
    best = Infinity,
    bx = 0,
    by = 0
  for (let j = 0; j < path.length; j++) {
    const q = path[j],
      u = x - last[0],
      v = y - last[1],
      dx = q[0] - last[0],
      dy = q[1] - last[1]
    const t = Math.max(0, Math.min(1, (dx * u + dy * v) / (dx * dx + dy * dy)))
    const a = u - dx * t,
      b = v - dy * t
    const d = a * a + b * b
    if (d < best) {
      best = d
      bx = x - a
      by = y - b
    }
    last = q
  }
  return { at: [bx, by] as XY, distance: Math.sqrt(best) }
}
