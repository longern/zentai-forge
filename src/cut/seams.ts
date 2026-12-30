import { nextCorner, uncovered, type Anchor, type Cut } from './mapping.ts'
import type { MeshData } from '../engine/mesh.ts'

// Both sides of a run must be continuous on paper AND on the body.
// The shared mesh does not say which real sewing operation, if any, it represents.
export type BoundaryRun = {
  a: number
  b: number
  edges: number[]
  closed: boolean
  lengthA: number
  lengthB: number
}
export function boundaryRuns(cut: Pick<Cut, 'piece' | 'uv' | 'body' | 'width' | 'height'>) {
  const { piece, uv, body, width, height } = cut
  const pending = new Map<number, number>()
  const start = new Map<string, number>()
  const reverse = new Map<number, number>()
  const panel = (i: number) => piece[Math.floor(i / 3)]
  const address = (i: number) => [panel(i), uv[i * 2], uv[i * 2 + 1]].join(',')
  const key = (i: number, j: number) => body[i] + '/' + address(i) + '/' + address(j)
  const same = (i: number, j: number) => uv[2 * i] === uv[2 * j] && uv[2 * i + 1] === uv[2 * j + 1]
  function register(i: number, j: number) {
    reverse.set(i, j)
    // At a dart tip a path would double back onto its own twin.
    if (panel(i) === panel(j) && same(i, nextCorner(j))) return
    const k = key(i, nextCorner(j))
    start.set(k, start.has(k) ? -1 : i)
  }
  for (let i = 0; i < body.length; i++) {
    const a = body[i],
      b = body[nextCorner(i)]
    const j = pending.get(b * 65536 + a)
    if (j === undefined) {
      pending.set(a * 65536 + b, i)
      continue
    }
    pending.delete(b * 65536 + a)
    if (panel(i) === uncovered || panel(j) === uncovered) continue
    if (panel(i) === panel(j) && same(i, nextCorner(j)) && same(nextCorner(i), j)) continue
    register(i, j)
    register(j, i)
  }
  const after = (i: number) => start.get(key(nextCorner(i), reverse.get(i)!)) ?? -1
  const size = (i: number) => {
    const j = nextCorner(i)
    return Math.hypot((uv[2 * i] - uv[2 * j]) * width, (uv[2 * i + 1] - uv[2 * j + 1]) * height)
  }
  const used = new Set<number>()
  const runs: BoundaryRun[] = []
  function trace(first: number) {
    if (used.has(first)) return
    const edges: number[] = []
    let i = first,
      lengthA = 0,
      lengthB = 0
    while (i >= 0 && !used.has(i)) {
      const j = reverse.get(i)!
      used.add(i)
      used.add(j)
      edges.push(i, j)
      lengthA += size(i)
      lengthB += size(j)
      i = after(i)
    }
    runs.push({
      a: panel(first),
      b: panel(edges[1]),
      edges,
      // The body can close where one side of the paper has an open slit.
      closed: body[first] === body[nextCorner(edges[edges.length - 2])],
      lengthA,
      lengthB,
    })
  }
  // Visit open ends before rings. Give the same panel priority on each step.
  for (const [i, j] of reverse) if (panel(i) <= panel(j) && after(j) < 0) trace(i)
  for (const [i, j] of reverse) if (panel(i) <= panel(j)) trace(i)
  return runs.sort((a, b) => a.a - b.a || a.b - b.b || b.lengthA - a.lengthA)
}
export function bodyPath(mesh: MeshData, run: BoundaryRun) {
  const { positions: p, index } = mesh
  const distance = (i: number, j: number) => {
    const a = 3 * index[i],
      b = 3 * index[j]
    return 100 * Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2])
  }
  const arc = [0]
  for (let i = 0; i < run.edges.length; i += 2) {
    const v = run.edges[i]
    arc.push(arc[arc.length - 1] + distance(v, nextCorner(v)))
  }
  const end = nextCorner(run.edges[run.edges.length - 2])
  const chordCm = distance(run.edges[0], end)
  return { arc, pathCm: arc[arc.length - 1], chordCm }
}
export function along(
  run: BoundaryRun,
  path: ReturnType<typeof bodyPath>,
  fraction: number,
): Anchor {
  const at = path.pathCm * Math.max(0, Math.min(1, fraction))
  const i = Math.max(0, path.arc.findIndex((s) => s >= at) - 1)
  const edge = run.edges[2 * i]
  const t = (at - path.arc[i]) / (path.arc[i + 1] - path.arc[i] || 1)
  const point: Anchor = { face: Math.floor(edge / 3), bary: [0, 0, 0] }
  point.bary[edge % 3] = 1 - t
  point.bary[nextCorner(edge) % 3] = t
  return point
}
