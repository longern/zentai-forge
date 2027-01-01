import type { InkMesh } from '../print/plan.ts'
import type { MeshData } from './mesh.ts'

// Imported tools may subdivide just one side of a template edge. GPU
// rasterization uses fixed-point subpixels, so even exact collinearity
// before rasterization is insufficient. Use the union of both sets of
// breakpoints to triangulate the same surface, preserving each side's
// linear colour and material. No faces outside the source are constructed.
type Paint = Pick<InkMesh, 'vertices' | 'groups' | 'panels'>
type Segment = { corner: number; start: number; end: number }
const next = (i: number) => (i % 3 === 2 ? i - 2 : i + 1)
const eps = 0.0003
export function conformSubdivision(
  mesh: Pick<MeshData, 'uv' | 'index' | 'weld'>,
  paint: Paint,
  parents: Uint32Array,
  local: Float32Array,
) {
  const { panels } = paint
  let vertices = paint.vertices
  const ids = new Map<string, number>()
  const uvId = Uint32Array.from(mesh.weld, (_, i) => {
    const key = mesh.uv[i * 2] + ',' + mesh.uv[i * 2 + 1]
    if (!ids.has(key)) ids.set(key, ids.size)
    return ids.get(key)!
  })
  const paths = new Map<number, Segment[]>()
  const coord = (i: number, k: number) =>
    k === 0 ? 1 - local[2 * i] - local[2 * i + 1] : local[2 * i + k - 1]
  for (let f = 0; f < parents.length; f++) {
    const offset = parents[f] * 3
    for (let i = 3 * f; i < 3 * f + 3; i++) {
      for (let k = 0; k < 3; k++) {
        if (Math.abs(coord(i, k)) > eps || Math.abs(coord(next(i), k)) > eps) continue
        const j = (k + 1) % 3,
          l = (k + 2) % 3
        const a = uvId[mesh.index[offset + j]],
          b = uvId[mesh.index[offset + l]]
        const key = Math.min(a, b) * ids.size + Math.max(a, b)
        const start = coord(i, a < b ? l : j),
          end = coord(next(i), a < b ? l : j)
        if (!paths.has(key)) paths.set(key, [])
        paths.get(key)!.push({ corner: i, start, end })
        break
      }
    }
  }
  const splits = new Map<number, number[][]>()
  const equivalent = new Map<string, number>()
  for (const edges of paths.values()) {
    if (edges.length <= 2) continue
    const knots = edges
      .flatMap((e) => [
        { i: e.corner, t: e.start },
        { i: next(e.corner), t: e.end },
      ])
      .sort((a, b) => a.t - b.t)
    // Opposite sides of a folded slit can have identical template UVs
    // but different 3D lengths. Match their rounded edge parameters only
    // on the display copy. Never weld material coordinates or colours.
    let anchor = knots[0]
    for (const knot of knots) {
      if (knot.t - anchor.t > eps) anchor = knot
      else {
        const i = knot.i * 6,
          j = anchor.i * 6
        if (vertices[i] !== vertices[j] || vertices[i + 1] !== vertices[j + 1])
          equivalent.set(vertices[i] + ',' + vertices[i + 1], j)
      }
    }
    for (const { corner: i, start, end } of edges) {
      const lo = Math.min(start, end),
        hi = Math.max(start, end)
      let prev = lo
      const points: number[][] = []
      for (const { i: ref, t } of knots) {
        if (t <= prev + eps || t >= hi - eps) continue
        // Two sides of a slit may have distinct 3D lengths but the same exact UV knot.
        const same = (j: number) =>
          vertices[6 * ref] === vertices[6 * j] && vertices[6 * ref + 1] === vertices[6 * j + 1]
        if (
          same(i) ||
          same(next(i)) ||
          points.some((p) => p[0] === vertices[6 * ref] && p[1] === vertices[6 * ref + 1])
        )
          continue
        prev = t
        const u = (t - start) / (end - start)
        const point = [vertices[6 * ref], vertices[6 * ref + 1]]
        for (let k = 2; k < 6; k++)
          point.push((1 - u) * vertices[i * 6 + k] + u * vertices[next(i) * 6 + k])
        points.push(point)
      }
      if (points.length) splits.set(i, start < end ? points : points.reverse())
    }
  }
  if (equivalent.size) {
    vertices = paint.vertices.slice()
    for (let i = 0; i < vertices.length; i += 6) {
      const j = equivalent.get(vertices[i] + ',' + vertices[i + 1])
      if (j === undefined) continue
      vertices[i] = paint.vertices[j]
      vertices[i + 1] = paint.vertices[j + 1]
    }
    for (const set of splits.values())
      for (const p of set) {
        const j = equivalent.get(p[0] + ',' + p[1])
        if (j === undefined) continue
        p[0] = paint.vertices[j]
        p[1] = paint.vertices[j + 1]
      }
  }
  if (!splits.size) return { ...paint, vertices }
  // Fan only the affected triangles from their own barycentre, so this
  // also works when two or three of a triangle's edges were subdivided.
  const affected = new Set<number>()
  let count = panels.length
  for (const [i, points] of splits) {
    count += points.length
    affected.add(Math.floor(i / 3))
  }
  count += 2 * affected.size
  const out = new Float32Array(count * 18),
    owners = new Uint8Array(count)
  let n = 0
  const groups = paint.groups.map((group) => {
    const start = n * 3
    for (let i = group.start; i < group.start + group.count; i += 3) {
      if (!affected.has(i / 3)) {
        owners[n] = panels[i / 3]
        out.set(vertices.subarray(6 * i, 6 * i + 18), 18 * n++)
        continue
      }
      const edge: number[][] = []
      const centre = Array(6).fill(0)
      for (let j = i; j < i + 3; j++) {
        const a = Array.from(vertices.subarray(6 * j, 6 * j + 6))
        edge.push(a, ...(splits.get(j) ?? []))
        for (let k = 0; k < 6; k++) centre[k] += a[k] / 3
      }
      for (let j = 0; j < edge.length; j++) {
        owners[n] = panels[i / 3]
        out.set(centre, 18 * n)
        out.set(edge[j], 18 * n + 6)
        out.set(edge[(j + 1) % edge.length], 18 * n + 12)
        n++
      }
    }
    return { ...group, start, count: n * 3 - start }
  })
  return { vertices: out, panels: owners, groups }
}
