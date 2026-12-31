import { Vector3 } from 'three'
import type { MeshData } from '../../engine/mesh.ts'
import type { SurfaceBinding } from '../../engine/surface.ts'

// A site belongs to the original design triangle even when the colour edge
// was introduced by a finer mesh. All coordinates and weights are in mm.
export type MarkSite = { face: number; bary: number[]; point: Vector3; weight: number }
export type Mark = {
  normal: Vector3
  sites: MarkSite[]
  /** Pairs of endpoint indices for the original straight colour edges. */
  edges: [number, number][]
  length: number
  curved: boolean
}
const next = (i: number) => (i % 3 === 2 ? i - 2 : i + 1)

// Only a closed, unbranched, opaque colour boundary supplies a measurable
// outline. A hole, texture seam, gradient, or missing neighbour does not.
// Keep the fit bounded for dense assets. Skipping this optional constraint
// leaves the continuous material registration and all colours untouched.
export function closedMarks(
  mesh: Pick<MeshData, 'positions' | 'index' | 'weld'>,
  art: SurfaceBinding,
) {
  const { vertices: v, local, parentOf } = art
  const count = v.length / 6
  if (count > 1_500_000) return []
  const face = (i: number) => parentOf?.[Math.floor(i / 3)] ?? Math.floor(i / 3)
  const coord = (i: number, d: number) =>
    local
      ? d === 0
        ? 1 - local[2 * i] - local[2 * i + 1]
        : local[2 * i + d - 1]
      : Number(i % 3 === d)
  const at = (i: number) => mesh.weld[mesh.index[i]]
  const vertexKeys = new Map<string, number>()
  // Identify corners by their mesh addresses, never by proximity in space.
  // Points on either side of an original UV cut share a topological address.
  function vertex(i: number) {
    const f = face(i),
      off = 3 * f
    if (!local) return at(off + (i % 3))
    const eps = 0.0003
    for (let j = 0; j < 3; j++) if (coord(i, j) >= 1 - eps) return at(off + j)
    let key = ''
    for (let j = 0; j < 3; j++) {
      if (Math.abs(coord(i, j)) > eps) continue
      const l = (j + 1) % 3,
        r = (j + 2) % 3,
        a = at(off + l),
        b = at(off + r)
      key =
        'e' +
        Math.min(a, b) +
        '/' +
        Math.max(a, b) +
        '/' +
        Math.round(coord(i, a < b ? r : l) * 4096)
      break
    }
    if (!key)
      key = 'f' + f + '/' + Math.round(coord(i, 1) * 4096) + '/' + Math.round(coord(i, 2) * 4096)
    let ix = vertexKeys.get(key)
    if (ix === undefined) vertexKeys.set(key, (ix = 65536 + vertexKeys.size))
    return ix
  }
  const id = Uint32Array.from({ length: count }, (_, i) => vertex(i))
  const stride = 65536 + count
  const opposite = new Map<number, number>()
  const sides = new Map<number, number>(),
    links = new Map<number, number[]>()
  const add = (a: number, i: number) => {
    const row = links.get(a)
    if (row) row.push(i)
    else links.set(a, [i])
  }
  for (let i = 0; i < count; i++) {
    const j = next(i),
      a = id[i],
      b = id[j]
    if (a === b) continue
    const old = sides.get(b * stride + a)
    if (old === undefined) {
      sides.set(a * stride + b, i)
      continue
    }
    sides.delete(b * stride + a)
    const last = next(old)
    if (Math.min(v[6 * i + 5], v[6 * j + 5], v[6 * old + 5], v[6 * last + 5]) < 0.99) continue
    let diff = 0
    for (let k = 2; k <= 4; k++)
      diff = Math.max(
        diff,
        Math.abs(v[6 * i + k] + v[6 * j + k] - v[6 * old + k] - v[6 * last + k]) * 0.5,
      )
    if (diff < 0.15) continue
    opposite.set(i, old)
    add(a, i)
    add(b, i)
    if (links.size > 12000) return []
  }
  const marks: Mark[] = []
  let sitesCount = 0
  for (const start of links.keys()) {
    const queue = [start],
      lines = new Set<number>()
    let closed = true
    while (queue.length) {
      const key = queue.pop()!
      const row = links.get(key)
      if (!row) continue
      links.delete(key)
      if (row.length !== 2) closed = false
      for (const i of row) {
        lines.add(i)
        queue.push(id[i], id[next(i)])
      }
    }
    if (!closed || lines.size < 3) continue
    const sites: MarkSite[] = [],
      edges: [number, number][] = [],
      normal = new Vector3()
    let length = 0
    for (const i of lines) {
      const f = face(i),
        j = next(i)
      const tri = [0, 1, 2].map((d) =>
        new Vector3().fromArray(mesh.positions, mesh.index[3 * f + d] * 3).multiplyScalar(1000),
      )
      const point = (k: number) =>
        new Vector3()
          .addScaledVector(tri[0], coord(k, 0))
          .addScaledVector(tri[1], coord(k, 1))
          .addScaledVector(tri[2], coord(k, 2))
      const a = point(i),
        b = point(j),
        len = a.distanceTo(b)
      length += len
      // The two incident faces have equal say, regardless of the order
      // of colour groups. Do not bias the frame towards a UV seam.
      const adjacent = face(opposite.get(i)!)
      for (const side of [f, adjacent]) {
        const [a, b, c] = [0, 1, 2].map((k) =>
          new Vector3().fromArray(mesh.positions, mesh.index[3 * side + k] * 3),
        )
        normal.addScaledVector(b.sub(a).cross(c.sub(a)).normalize(), len * 0.5)
      }
      // Symmetric arc-length quadrature. Include corners and enough samples
      // to capture a colour break lying entirely inside a coarse body face.
      const n = Math.max(2, Math.ceil(len / 2))
      if (length > 320) break
      edges.push([sites.length, sites.length + n])
      for (let k = 0; k <= n; k++) {
        const u = k / n
        sites.push({
          face: f,
          bary: [0, 1, 2].map((d) => (1 - u) * coord(i, d) + u * coord(j, d)),
          point: a.clone().lerp(b, u),
          weight: (len / n) * (k === 0 || k === n ? 0.5 : 1),
        })
      }
    }
    // A band wrapping right around a limb has no single presentation plane.
    if (length > 320 || length < 3) continue
    const curved = normal.length() < 0.45 * length
    sitesCount += sites.length
    if (sitesCount > 12000) return []
    marks.push({ normal: normal.normalize(), sites, edges, length, curved })
  }
  return marks
}
