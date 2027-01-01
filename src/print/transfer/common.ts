// Overlay two closed triangulations on the same auxiliary unit sphere.
// Clip convex regions in BOTH barycentric domains. Their oriented fans
// form one mesh with two coordinate sets, including across panel cuts.
// The sphere is never used to look up a colour.
import type { Indices } from '../../simulation/sewn/surface.ts'
import { correct, type Junctions } from './junctions.ts'

// Only the transfer coordinates are subdivided. Each child triangle has
// one original parent and three exact dyadic addresses in its simplex.
type Triangulation = { nodes: Float64Array; index: Indices }
export type Detail = {
  chart: Triangulation
  parent: Uint32Array
  corners: Uint8Array
}
export type Chart = Triangulation & { detail?: Detail; junctions?: Junctions }
const simplex = [
  [0, 0],
  [1, 0],
  [0, 1],
  [0.5, 0],
  [0.5, 0.5],
  [0, 0.5],
] as const
export type Visit = (body: number, cloth: number, polygon: Float64Array, count: number) => void

// Signed volume relative to a directed great-circle edge. The difference
// form retains precision even on the smallest patches at the extremities.
export function side(v: Float64Array, a: number, b: number, p: Float64Array, i: number) {
  const u = v[b] - v[a],
    w = v[b + 1] - v[a + 1],
    h = v[b + 2] - v[a + 2]
  const x = p[i] - v[a],
    y = p[i + 1] - v[a + 1],
    z = p[i + 2] - v[a + 2]
  return v[a] * (w * z - h * y) + v[a + 1] * (h * x - u * z) + v[a + 2] * (u * y - w * x)
}

export function auditSphere({ nodes: s, index: t }: Chart) {
  if (t.length !== 2 * s.length - 12 || t.length < 12) throw Error('转印模板顶点数量不符')
  for (let j = 0; j < s.length; j += 3) {
    const length = s[j] ** 2 + s[j + 1] ** 2 + s[j + 2] ** 2
    if (!(Math.abs(length - 1) < 1e-10)) throw Error('转印坐标损坏')
  }
  const dot = (a: number, b: number) => s[a] * s[b] + s[a + 1] * s[b + 1] + s[a + 2] * s[b + 2]
  let total = 0
  for (let j = 0; j < t.length; j += 3) {
    const a = t[j] * 3,
      b = t[j + 1] * 3,
      c = t[j + 2] * 3
    const d = side(s, a, b, s, c)
    const h = 1 + dot(a, b) + dot(b, c) + dot(c, a)
    if (!(d > 0 && h > 0)) throw Error('图案对应面翻转，已停止转印')
    total += 2 * Math.atan2(d, h)
  }
  // A continuous, consistently oriented covering of degree one has
  // neither holes nor double coverage. The input shells are closed.
  if (Math.abs(total - 4 * Math.PI) > 1e-8) throw Error('图案未能与整件衣服一一对应')
}

type Branch = {
  bounds: Float64Array
  start: number
  end: number
  left?: Branch
  right?: Branch
}
function bounds({ nodes: v, index: t }: Chart) {
  const box = new Float64Array(t.length * 2)
  for (let f = 0; f < t.length; f += 3) {
    const a = t[f] * 3,
      b = t[f + 1] * 3,
      c = t[f + 2] * 3
    const x = v[a] + v[b] + v[c],
      y = v[a + 1] + v[b + 1] + v[c + 1],
      z = v[a + 2] + v[b + 2] + v[c + 2]
    const d = Math.sqrt(x * x + y * y + z * z)
    const dot = (i: number) => (x * v[i] + y * v[i + 1] + z * v[i + 2]) / d
    // Every convex combination has length >= this dot product. The pad
    // encloses the entire curved triangle, not just the three corners.
    const pad = 1 - Math.min(dot(a), dot(b), dot(c)) + 1e-13
    for (let j = 0; j < 3; j++) {
      box[2 * f + j] = Math.min(v[a + j], v[b + j], v[c + j]) - pad
      box[2 * f + 3 + j] = Math.max(v[a + j], v[b + j], v[c + j]) + pad
    }
  }
  return box
}
function hierarchy(box: Float64Array) {
  const order = Uint32Array.from({ length: box.length / 6 }, (_, i) => i)
  function build(start: number, end: number): Branch {
    const b = new Float64Array([Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity])
    for (let i = start; i < end; i++) {
      const o = order[i] * 6
      for (let d = 0; d < 3; d++) {
        b[d] = Math.min(b[d], box[o + d])
        b[3 + d] = Math.max(b[3 + d], box[o + 3 + d])
      }
    }
    const node: Branch = { start, end, bounds: b }
    if (end - start > 8) {
      let axis = 0
      for (let i = 1; i < 3; i++) if (b[3 + i] - b[i] > b[3 + axis] - b[axis]) axis = i
      const center = (i: number) => box[6 * i + axis] + box[6 * i + 3 + axis]
      order.subarray(start, end).sort((i, j) => center(i) - center(j))
      const mid = (start + end) >> 1
      node.left = build(start, mid)
      node.right = build(mid, end)
    }
    return node
  }
  return { order, root: build(0, order.length) }
}

// Use exactly opposite signs for the two incident half-edges, even
// on a nearly collinear triple where roundoff could change ownership.
function halfEdge(x: Float64Array, i: number, j: number, y: Float64Array, v: number) {
  const det = i < j ? side(x, i, j, y, v) : -side(x, j, i, y, v)
  // Normalising an exact midpoint rounds its direction to unit length.
  // Classify only roundoff-sized signed distances as on-edge. The
  // determinant is a distance times the edge length on the sphere.
  if (Math.abs(det) > 32 * Number.EPSILON) return det
  const edge = Math.abs(x[i] - x[j]) + Math.abs(x[i + 1] - x[j + 1]) + Math.abs(x[i + 2] - x[j + 2])
  return Math.abs(det) <= 8 * Number.EPSILON * edge ? 0 : det
}
const next = [1, 2, 0]
const overlaps = (p: Float64Array, i: number, q: Float64Array, j: number) =>
  p[i] <= q[j + 3] &&
  p[i + 3] >= q[j] &&
  p[i + 1] <= q[j + 4] &&
  p[i + 4] >= q[j + 1] &&
  p[i + 2] <= q[j + 5] &&
  p[i + 5] >= q[j + 2]

// At most six corners. Store (x1,x2,y1,y2) with x0 and y0 implicit.
// Ray barycentrics align the two meshes, then BOTH maps are affine on
// the very same fan. No UV-nearest, resampling or projection on return.
export function intersectCharts(
  body: Chart,
  cloth: Chart,
  visit: Visit,
): { faces: number; regions: number; residual: number } {
  if (!body.detail && !cloth.detail) return overlay(body, cloth, visit, cloth.junctions)
  const design = lift(body, 0),
    fabric = lift(cloth, 2)
  const stats = overlay(
    body.detail?.chart ?? body,
    cloth.detail?.chart ?? cloth,
    (i, j, p, n) => {
      const f = design ? design.restore(i, p, n) : i
      const g = fabric ? fabric.restore(j, p, n) : j
      visit(f, g, p, n)
    },
    cloth.junctions,
  )
  // Check total coverage in the unsplit coordinates as well as on the
  // leaves. The paper, the source and both checks use the same polygon.
  for (const layer of [design, fabric])
    if (layer)
      for (const area of layer.areas) stats.residual = Math.max(stats.residual, Math.abs(area - 1))
  if (!(stats.residual < 1e-9)) throw Error('转印面细分后覆盖不完整。')
  return stats
}

function lift(base: Chart, offset: number) {
  if (!base.detail) return
  const { parent, corners } = base.detail
  const areas = new Float64Array(base.index.length / 3)
  function restore(face: number, p: Float64Array, n: number) {
    const a = corners[3 * face],
      b = corners[3 * face + 1],
      c = corners[3 * face + 2]
    if (a !== 0 || b !== 1 || c !== 2) {
      const [ax, ay] = simplex[a],
        [bx, by] = simplex[b],
        [cx, cy] = simplex[c]
      for (let j = offset; j < n * 4; j += 4) {
        const y = p[j],
          z = p[j + 1],
          x = 1 - y - z
        p[j] = ax * x + bx * y + cx * z
        p[j + 1] = ay * x + by * y + cy * z
      }
    }
    const f = parent[face]
    for (let k = 2; k < n; k++) {
      const q = 4 * k + offset
      areas[f] +=
        (p[q - 4] - p[offset]) * (p[q + 1] - p[offset + 1]) -
        (p[q] - p[offset]) * (p[q - 3] - p[offset + 1])
    }
    return f
  }
  return { areas, restore }
}
// Corner identity survives sorting. 0..2 is an original body vertex,
// 3..5 a cloth vertex, and 6 + 3i + j their intersecting local edges.
// Fixed vertices on a shared edge or vertex also carry bit 16.
export function overlay(
  body: Triangulation,
  cloth: Triangulation,
  visit: (f: number, g: number, p: Float64Array, n: number, roles: Uint8Array) => void,
  fitted?: Junctions,
) {
  const adjustment = fitted && correct(fitted, body, cloth)
  const codes = new Uint8Array(6),
    roles = new Uint8Array(6)
  auditSphere(body)
  auditSphere(cloth)
  const { nodes: u, index: t } = body,
    { nodes: z, index: h } = cloth
  const a = bounds(body),
    b = bounds(cloth)
  const { order, root } = hierarchy(b)
  const x = new Float64Array(9),
    y = new Float64Array(9)
  const corners = new Float64Array(24),
    sorted = new Float64Array(24),
    angles = new Float64Array(6)
  const areaA = new Float64Array(t.length / 3),
    areaB = new Float64Array(h.length / 3)
  let faces = 0,
    regions = 0
  const fail = () => {
    throw Error('转印网格未能连续覆盖两侧，请重新检查纸样。')
  }
  function clip(f: number, g: number) {
    const ia = 3 * f,
      ib = 3 * g
    // x[i,j] = signed area of the triangle replacing corner j of
    // the cloth triangle by body corner i. y is the reverse table.
    for (let j = 0; j < 3; j++) {
      const p = 3 * h[ib + next[j]],
        q = 3 * h[ib + next[next[j]]]
      const r = 3 * t[ia + next[j]],
        s = 3 * t[ia + next[next[j]]]
      for (let i = 0; i < 3; i++) {
        x[3 * i + j] = halfEdge(z, p, q, u, 3 * t[ia + i])
        y[3 * i + j] = halfEdge(u, r, s, z, 3 * h[ib + i])
      }
      // A shared edge or an isolated point has zero area.
      if (Math.max(x[j], x[j + 3], x[j + 6]) <= 0 || Math.max(y[j], y[j + 3], y[j + 6]) <= 0) return
    }
    let n = 0
    for (let i = 0; i < 3; i++) {
      const j = 3 * i
      for (let k = 0; k < 2; k++) {
        const w = k ? y : x
        if (w[j] < 0 || w[j + 1] < 0 || w[j + 2] < 0) continue
        // A shared vertex appears in both directed containment tests.
        // Emit it once, from the body, even when indices are permuted.
        if (k && Number(w[j] === 0) + Number(w[j + 1] === 0) + Number(w[j + 2] === 0) >= 2) continue
        const d = w[j] + w[j + 1] + w[j + 2]
        const pos = 4 * n + (k ? 2 : 0),
          other = 4 * n + (k ? 0 : 2)
        const shared = w[j] === 0 || w[j + 1] === 0 || w[j + 2] === 0
        codes[n] = 3 * k + i + (shared ? 16 : 0)
        corners[pos] = Number(i === 1)
        corners[pos + 1] = Number(i === 2)
        corners[other] = w[j + 1] / d
        corners[other + 1] = w[j + 2] / d
        n++
      }
    }
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++) {
        const m = next[i],
          l = next[j]
        const p = x[3 * i + next[l]],
          q = x[3 * m + next[l]]
        if (p * q >= 0) continue
        const r = y[3 * j + next[m]],
          s = y[3 * l + next[m]]
        if (r * s >= 0) continue
        // Intersections lie on original edges. Both neighbours use the
        // same unsigned determinants, so edge positions agree exactly.
        const ca = Math.abs(p) + Math.abs(q),
          cb = Math.abs(r) + Math.abs(s)
        codes[n] = 6 + i * 3 + j
        const o = n++ * 4
        corners[o] = (i === 1 ? Math.abs(q) : m === 1 ? Math.abs(p) : 0) / ca
        corners[o + 1] = (i === 2 ? Math.abs(q) : m === 2 ? Math.abs(p) : 0) / ca
        corners[o + 2] = (j === 1 ? Math.abs(s) : l === 1 ? Math.abs(r) : 0) / cb
        corners[o + 3] = (j === 2 ? Math.abs(s) : l === 2 ? Math.abs(r) : 0) / cb
      }
    if (!n) return
    if (n < 3 || n > 6) fail()
    let cx = 0,
      cy = 0
    for (let i = 0; i < n; i++) {
      cx += corners[4 * i]
      cy += corners[4 * i + 1]
    }
    for (let i = 0; i < n; i++) {
      const alpha = Math.atan2(corners[4 * i + 1] - cy / n, corners[4 * i] - cx / n)
      let j = i
      while (j && alpha < angles[j - 1]) {
        angles[j] = angles[j - 1]
        roles[j] = roles[j - 1]
        for (let k = 0; k < 4; k++) sorted[4 * j + k] = sorted[4 * (j - 1) + k]
        j--
      }
      angles[j] = alpha
      roles[j] = codes[i]
      for (let k = 0; k < 4; k++) sorted[4 * j + k] = corners[4 * i + k]
    }
    // Apply the shared shifts only after choosing the original fan.
    // The coverage and orientation tests below see the final coordinates.
    adjustment?.move(f, g, sorted, n, roles)
    for (let j = 8; j < 4 * n; j += 4) {
      for (let d = 0; d <= 2; d += 2) {
        const p = j - 4 + d,
          q = j + d
        const area =
          (sorted[p] - sorted[d]) * (sorted[q + 1] - sorted[d + 1]) -
          (sorted[q] - sorted[d]) * (sorted[p + 1] - sorted[d + 1])
        if (!(area > 0)) fail()
        if (d) areaB[g] += area
        else areaA[f] += area
      }
    }
    visit(f, g, sorted, n, roles)
    faces += n - 2
    regions++
  }
  function walk(f: number, node: Branch) {
    if (!overlaps(a, 6 * f, node.bounds, 0)) return
    if (node.left && node.right) {
      walk(f, node.left)
      walk(f, node.right)
      return
    }
    for (let k = node.start; k < node.end; k++) {
      const g = order[k]
      if (overlaps(a, 6 * f, b, 6 * g)) clip(f, g)
    }
  }
  for (let i = 0; i < areaA.length; i++) walk(i, root)
  adjustment?.finish()
  let residual = 0
  for (const parts of [areaA, areaB])
    for (const v of parts) residual = Math.max(residual, Math.abs(1 - v))
  if (!(residual < 1e-9)) fail()
  return { faces, regions, residual }
}
