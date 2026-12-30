import type { MeshData } from '../engine/mesh.ts'
import regions from '../engine/regions.json' with { type: 'json' }
import { width, height } from '../engine/atlas.ts'

// Chart labels from tools/unwrap.py. Multiple parameterization charts may
// belong to one continuous paper panel, e.g. front and rear of a leg.
const groups = ['', 'M', 'E', 'M', 'M', 'M', 'M', 'B', 'D', 'A', 'A', 'A', 'C', 'E', 'D']
const panel = (key: number) =>
  groups[Math.abs(key)] === 'M' ? 'M' : groups[Math.abs(key)] + (key < 0 ? '-L' : '-R')
export const parts = [
  '头面',
  '颈部',
  '胸背',
  '腰腹',
  '臀裆',
  '上臂',
  '前臂',
  '腕部',
  '手与指',
  '大腿',
  '膝部',
  '小腿',
  '踝部',
  '足部',
]
export type Cut = 'panels' | 'uniform' | 'zoned'
// Trial design coefficients in the same order as parts. Dimensionless,
// relative to the nominal linear reduction, not physiological targets.
export const factors = [0.4, 0.35, 1, 0.95, 0.9, 0.9, 0.7, 0.5, 0.23, 1, 0.9, 0.85, 0.6, 0.52]
export const settings = {
  reduction: 8,
  stiffness: 250,
  maxStretch: 50,
  pressureLimit: 1.5,
  gapLimit: 3,
}
export type Conditions = typeof settings
export type Join = { left: string; right: string; a: number; b: number; edges: number; links: number[] }
export type Pattern = {
  mesh: MeshData
  body: Float32Array
  normals: Float32Array
  triangles: Uint32Array
  zones: Uint8Array
  island: Uint8Array
  pieces: { name: string; area: number; pixels: number }[]
  area: Float64Array
  total: number
  nominal: number
  joins: Join[]
  boundaries: Uint32Array
  stitchLength: Float64Array
  shortEdgePx: Float64Array
  internalCuts: number
  rawRatio: Float32Array
  distortion: Float32Array
  // Canonical local rest basis inverse and area before shrinking.
  metric: Float32Array
}
function charts(index: Uint16Array, count: number) {
  const parent = Uint32Array.from({ length: count }, (_, i) => i)
  function root(i: number): number {
    while (i !== parent[i]) {
      parent[i] = parent[parent[i]]
      i = parent[i]
    }
    return i
  }
  for (let i = 0; i < index.length; i += 3) {
    const a = root(index[i])
    parent[root(index[i + 1])] = a
    parent[root(index[i + 2])] = a
  }
  // The template generator writes charts in increasing signed key order.
  const seen = new Map<number, number>()
  const result = Int8Array.from(parent, (_, i) => {
    const c = root(i)
    if (!seen.has(c)) seen.set(c, seen.size < 13 ? seen.size - 14 : seen.size - 12)
    return seen.get(c)!
  })
  if (seen.size !== 27) throw Error('印花模板的分区已变化，请更新缝边映射。')
  return result
}
// Stable panel assignment must survive primitive reordering and subdivision.
export function facePanels(mesh: MeshData) {
  const names = Object.keys(regions)
  const keys = charts(mesh.index, mesh.weld.length)
  return Uint8Array.from({ length: mesh.index.length / 3 }, (_, i) => {
    const id = names.indexOf(panel(keys[mesh.index[3 * i]]))
    if (id < 0) throw Error('未知裁片')
    return id + 1
  })
}
function zone(chart: number, x: number, y: number, mesh: MeshData) {
  const k = Math.abs(chart),
    h = mesh.guides.height[1][1],
    leg = mesh.guides.inseam[1][1]
  const v = (y - leg) / (h - leg)
  if (k === 4 || k === 13) return v > 0.75 ? 0 : 1
  if (k === 7) return 13
  if (k === 8 || k === 14 || k === 11 || k === 12) return 8
  if (k === 9 || k === 10) {
    const [a, b] = mesh.guides.arm
    const dx = b[0] - a[0],
      dy = b[1] - a[1]
    const t = ((Math.abs(x) - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy)
    return t < 0.53 ? 5 : t < 0.91 ? 6 : 7
  }
  if (k === 5 || k === 6) {
    const t = y / leg
    return t < 0.105 ? 13 : t < 0.207 ? 12 : t < 0.53 ? 11 : t < 0.68 ? 10 : t < 0.96 ? 9 : 4
  }
  return v > 0.42 ? 2 : v > 0.23 ? 3 : 4
}
// Compute maximum principal extension needed to transfer a flat triangle
// onto a body triangle, independent of rotation and pixel resolution.
export function principalRatio(g11: number, g12: number, g22: number) {
  return Math.sqrt(Math.max(0, 0.5 * (g11 + g22 + Math.hypot(g11 - g22, 2 * g12))))
}
export function pattern(mesh: MeshData): Pattern {
  const { positions, normals, uv, index, weld } = mesh
  const n = 1 + weld.reduce((a, b) => Math.max(a, b), 0)
  const body = new Float32Array(n * 3),
    directions = new Float32Array(n * 3)
  const keys = charts(index, weld.length)
  for (let i = 0; i < weld.length; i++)
    for (let d = 0; d < 3; d++) {
      body[3 * weld[i] + d] = positions[3 * i + d]
      directions[3 * weld[i] + d] = normals[3 * i + d]
    }
  const triangles = Uint32Array.from(index, (j) => weld[j])
  const count = index.length / 3,
    area = new Float64Array(count),
    island = new Uint8Array(count),
    zones = new Uint8Array(count)
  const rawRatio = new Float32Array(count),
    distortion = new Float32Array(count),
    metric = new Float32Array(4 * count)
  const pieces = [...new Set(Array.from(keys, panel))]
    .sort()
    .map((name) => ({ name, area: 0, pixels: 0 }))
  const ids = new Map(pieces.map((p, i) => [p.name, i]))
  let total = 0,
    pixels = 0
  for (let f = 0; f < count; f++) {
    const i = 3 * f,
      a = index[i] * 3,
      b = index[i + 1] * 3,
      c = index[i + 2] * 3
    const key = keys[index[i]]
    zones[f] = zone(
      key,
      (100 * (positions[a] + positions[b] + positions[c])) / 3,
      (100 * (positions[a + 1] + positions[b + 1] + positions[c + 1])) / 3,
      mesh,
    )
    const p = pieces[(island[f] = ids.get(panel(key))!)]
    const bx = positions[b] - positions[a],
      by = positions[b + 1] - positions[a + 1],
      bz = positions[b + 2] - positions[a + 2]
    const cx = positions[c] - positions[a],
      cy = positions[c + 1] - positions[a + 1],
      cz = positions[c + 2] - positions[a + 2]
    const len = Math.hypot(bx, by, bz)
    const span = (bx * cx + by * cy + bz * cz) / len
    const altitude = Math.hypot(by * cz - bz * cy, bz * cx - bx * cz, bx * cy - by * cx) / len
    const u = 2 * index[i],
      v = 2 * index[i + 1],
      w = 2 * index[i + 2]
    const s = (uv[v] - uv[u]) * width,
      t = (uv[v + 1] - uv[u + 1]) * height
    const j = (uv[w] - uv[u]) * width,
      k = (uv[w + 1] - uv[u + 1]) * height
    const det = s * k - t * j
    if (!(len > 0 && altitude > 0 && Math.abs(det) > 1e-10)) throw Error('退化三角形，无法拟合。')
    area[f] = len * altitude * 0.5
    metric.set([1 / len, -span / (len * altitude), 1 / altitude, area[f]], 4 * f)
    p.area += area[f]
    total += area[f]
    p.pixels += Math.abs(det) / 2
    pixels += Math.abs(det) / 2
    const x = (len * k - span * t) / det,
      y = (-altitude * t) / det,
      z = (span * s - len * j) / det,
      q = (altitude * s) / det
    rawRatio[f] = principalRatio(x * x + y * y, x * z + y * q, z * z + q * q)
    // Condition number is independent of the chosen paper scale and
    // identical in either direction. σ₁/σ₂ = σ₁² / |det(J)|.
    distortion[f] = (rawRatio[f] ** 2 * Math.abs(det)) / (len * altitude)
  }
  const nominal = Math.sqrt(total / pixels)
  for (let f = 0; f < count; f++) rawRatio[f] /= nominal
  const pending = new Map<number, number>(),
    joins = new Map<string, Join>(),
    boundaries: number[] = []
  const stitchLength: number[] = [],
    shortEdgePx: number[] = []
  const sameUV = (s: number, t: number) =>
    uv[index[s] * 2] === uv[index[t] * 2] && uv[index[s] * 2 + 1] === uv[index[t] * 2 + 1]
  let internalCuts = 0
  const next = (i: number) => (i % 3 === 2 ? i - 2 : i + 1)
  const px = (i: number) => {
    const a = 2 * index[i],
      b = 2 * index[next(i)]
    return Math.hypot((uv[a] - uv[b]) * width, (uv[a + 1] - uv[b + 1]) * height)
  }
  // Match the oriented half-edges on common anatomical landmarks, not
  // arbitrary nearest points in the image. Internal UV cuts are not seams.
  for (let i = 0; i < index.length; i++) {
    const a = triangles[i],
      b = triangles[next(i)]
    const id = Math.min(a, b) * n + Math.max(a, b)
    const prev = pending.get(id)
    if (prev === undefined) {
      pending.set(id, i)
      continue
    }
    if (triangles[prev] !== b || triangles[next(prev)] !== a) throw Error('缝边方向不一致。')
    pending.delete(id)
    if (index[prev] === index[next(i)] && index[next(prev)] === index[i]) continue
    const p = island[Math.floor(i / 3)],
      q = island[Math.floor(prev / 3)]
    if (p === q) {
      if (!sameUV(prev, next(i)) || !sameUV(next(prev), i)) internalCuts++
      continue
    }
    const left = pieces[Math.min(p, q)].name,
      right = pieces[Math.max(p, q)].name
    const key = left + '/' + right
    const pair = joins.get(key) ?? { left, right, a: 0, b: 0, edges: 0, links: [] as number[] }
    const leftPx = px(p < q ? i : prev),
      rightPx = px(p < q ? prev : i)
    pair.a += leftPx
    pair.b += rightPx
    pair.edges++
    pair.links.push(stitchLength.length)
    stitchLength.push(
      Math.hypot(
        body[3 * a] - body[3 * b],
        body[3 * a + 1] - body[3 * b + 1],
        body[3 * a + 2] - body[3 * b + 2],
      ),
    )
    shortEdgePx.push(Math.min(leftPx, rightPx))
    joins.set(key, pair)
    boundaries.push(a, b)
  }
  if (pending.size) throw Error('存在没有配对的缝边。')
  return {
    mesh,
    body,
    normals: directions,
    triangles,
    zones,
    island,
    pieces,
    area,
    total,
    nominal,
    joins: [...joins.values()],
    boundaries: new Uint32Array(boundaries),
    stitchLength: new Float64Array(stitchLength),
    shortEdgePx: new Float64Array(shortEdgePx),
    internalCuts,
    rawRatio,
    distortion,
    metric,
  }
}
// Transition between neighboring reduction zones over several mesh edges.
function zoneFactors(p: Pattern) {
  let values = Float64Array.from(p.zones, (z) => factors[z])
  const sum = new Float64Array(p.body.length / 3),
    weight = new Float64Array(sum.length)
  for (let i = 0; i < p.triangles.length; i++) weight[p.triangles[i]] += p.area[Math.floor(i / 3)]
  for (let pass = 0; pass < 6; pass++) {
    sum.fill(0)
    for (let i = 0; i < p.triangles.length; i++) {
      const f = Math.floor(i / 3)
      sum[p.triangles[i]] += p.area[f] * values[f]
    }
    values = values.map((_, f) => {
      let total = 0
      for (let j = 3 * f; j < 3 * f + 3; j++) {
        const v = p.triangles[j]
        total += sum[v] / weight[v]
      }
      return total / 3
    })
  }
  return values
}
export function fitMetric(p: Pattern, reduction: number, cut: Cut) {
  const base = 1 - reduction / 100
  const scales = p.pieces.map((t) =>
    cut === 'uniform' ? base : base * p.nominal * Math.sqrt(t.pixels / t.area),
  )
  const zoneWeights = cut === 'zoned' ? zoneFactors(p) : null
  const adjustedArea = p.pieces.map(() => 0)
  const metric = p.metric.slice()
  for (let f = 0; f < p.area.length; f++) {
    const s = zoneWeights ? 1 - reduction * 0.01 * zoneWeights[f] : scales[p.island[f]]
    adjustedArea[p.island[f]] += p.area[f] * s * s
    metric[4 * f] /= s
    metric[4 * f + 1] /= s
    metric[4 * f + 2] /= s
    metric[4 * f + 3] *= s * s
  }
  return { metric, scales: adjustedArea.map((area, i) => Math.sqrt(area / p.pieces[i].area)) }
}
