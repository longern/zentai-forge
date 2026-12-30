import type { MeshData, V3 } from '../engine/mesh.ts'

// The ordered, welded face corners are the common address space. A cut can
// separate any two adjacent faces even if the GLB shares their UV vertices.
export type Anchor = { face: number; bary: V3 }
export type Landmark = Anchor & { id: string; label: string }
export type Panel = {
  traces?: import('./traces.ts').Traces
  id: string
  title: string
  at: [number, number]
  outline: string
  detail?: string
  clue?: string
  candidate?: string
}
export type Cut = {
  name: string
  width: number
  height: number
  panels: Panel[]
  points: Landmark[]
  body: Uint16Array
  uv: Float32Array
  piece: Uint16Array
  pairs: Uint32Array
}

export const uncovered = 0xffff
export const nextCorner = (i: number) => (i % 3 === 2 ? i - 2 : i + 1)

// Each half-edge starts at the indicated corner. Internal UV splits, e.g.
// on the back of a leg, are not necessarily garment seams.
export function panelEdges(body: Uint16Array, piece: Uint16Array) {
  const pending = new Map<number, number>()
  const edges: number[] = []
  for (let i = 0; i < body.length; i++) {
    const a = body[i],
      b = body[nextCorner(i)]
    const key = b * 65536 + a
    const other = pending.get(key)
    if (other === undefined) pending.set(a * 65536 + b, i)
    else {
      pending.delete(key)
      const l = piece[Math.floor(i / 3)],
        r = piece[Math.floor(other / 3)]
      if (l !== r && l !== uncovered && r !== uncovered) edges.push(other, i)
    }
  }
  if (pending.size) throw Error('人体网格存在未配对的边')
  return Uint32Array.from(edges)
}

export function edgePoint(corner: number): Anchor {
  const bary: V3 = [0, 0, 0]
  bary[corner % 3] = bary[nextCorner(corner) % 3] = 0.5
  return { face: Math.floor(corner / 3), bary }
}

export function onBody(mesh: MeshData, { face, bary }: Anchor, normal = false): V3 {
  const values = normal ? mesh.normals : mesh.positions
  const xyz: V3 = [0, 0, 0]
  for (let j = 0; j < 3; j++) {
    const k = mesh.index[face * 3 + j] * 3
    for (let d = 0; d < 3; d++) xyz[d] += bary[j] * values[k + d] * (normal ? 1 : 100)
  }
  return xyz
}

function flat(cut: Cut, { face, bary }: Anchor) {
  let x = 0,
    y = 0
  for (let j = 0; j < 3; j++) {
    x += cut.uv[face * 6 + 2 * j] * bary[j]
    y += cut.uv[face * 6 + 2 * j + 1] * bary[j]
  }
  return { face, panel: cut.piece[face], x: x * cut.width, y: y * cut.height }
}

// Match on topology, not distance. At a vertex more than two panels or UV
// charts can meet. Keep the picked side first even when the positions coincide.
export function onSheet(cut: Cut, point: Anchor) {
  const hits = cut.piece[point.face] === uncovered ? [] : [flat(cut, point)]
  const ids = new Map<number, number>()
  for (let j = 0; j < 3; j++)
    if (point.bary[j] > 0) ids.set(cut.body[point.face * 3 + j], point.bary[j])
  if (ids.size === 3) return hits
  for (let face = 0; face < cut.piece.length; face++) {
    if (face === point.face || cut.piece[face] === uncovered) continue
    const i = face * 3
    const a = ids.get(cut.body[i]),
      b = ids.get(cut.body[i + 1]),
      c = ids.get(cut.body[i + 2])
    if (Number(!!a) + Number(!!b) + Number(!!c) !== ids.size) continue
    const hit = flat(cut, { face, bary: [a ?? 0, b ?? 0, c ?? 0] })
    if (!hits.some((h) => h.panel === hit.panel && Math.hypot(h.x - hit.x, h.y - hit.y) < 1e-6))
      hits.push(hit)
  }
  return hits
}

// Return every covering triangle, including ties along edges and folds.
// No nearest-point fallback across the blank space between charts.
export function fromSheet(cut: Cut, x: number, y: number, panel?: number) {
  const hits: Anchor[] = []
  const { uv, piece } = cut
  for (let face = 0; face < piece.length; face++) {
    if (piece[face] === uncovered || (panel !== undefined && piece[face] !== panel)) continue
    const i = face * 6,
      ax = uv[i],
      ay = uv[i + 1],
      bx = uv[i + 2] - ax,
      by = uv[i + 3] - ay,
      cx = uv[i + 4] - ax,
      cy = uv[i + 5] - ay
    const det = bx * cy - by * cx,
      dx = x / cut.width - ax,
      dy = y / cut.height - ay
    const b = (dx * cy - dy * cx) / det,
      c = (dy * bx - dx * by) / det,
      a = 1 - b - c
    if (Math.min(a, b, c) >= -1e-9) {
      const w = [a, b, c].map((v) => (v < 1e-9 ? 0 : v))
      const sum = w[0] + w[1] + w[2]
      hits.push({ face, bary: w.map((v) => v / sum) as V3 })
    }
  }
  return hits
}

export function panelCenter(cut: Cut, panel: number): Anchor {
  const [x, y] = cut.panels[panel].at
  const exact = fromSheet(cut, x, y, panel)[0]
  if (exact) return exact
  // A label need not lie on printable triangles. Use a triangle centre for
  // keyboard navigation only, never for an explicit click in a blank area.
  const bary: V3 = [1 / 3, 1 / 3, 1 / 3]
  let best = Infinity,
    target = 0
  for (let face = 0; face < cut.piece.length; face++)
    if (cut.piece[face] === panel) {
      const p = flat(cut, { face, bary }),
        d = Math.hypot(p.x - x, p.y - y)
      if (d < best) {
        best = d
        target = face
      }
    }
  return { face: target, bary }
}

// In the correspondence view, show all half-edges joining the panels
// touched by the point. The 3D renderer needs only one side of each pair.
export function sharedEdges(cut: Cut, hits: ReturnType<typeof onSheet>) {
  const panels = new Set(hits.map((h) => h.panel))
  if (panels.size < 2) return
  const edges: number[] = []
  for (let i = 0; i < cut.pairs.length; i += 2) {
    const a = cut.pairs[i],
      b = cut.pairs[i + 1]
    if (panels.has(cut.piece[Math.floor(a / 3)]) && panels.has(cut.piece[Math.floor(b / 3)]))
      edges.push(a, b)
  }
  return edges.length ? edges : undefined
}
