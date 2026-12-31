import { width } from '../engine/atlas.ts'
import { nextCorner } from '../cut/mapping.ts'
import { principalRatio, parts, type Pattern } from './pattern.ts'
import { grade, type Grade } from './grade.ts'
import { packLinks, relaxCloth } from './stitchGPU.ts'

// Uniaxial secants (N/m), Polymers 18(22), table 3b. The course
// direction is the paper x axis, regardless of the panel's orientation.
export const fabrics = { CL02: [395, 290], CL03: [271, 184] } as const
export type Fabric = keyof typeof fabrics

// A physical degree of freedom for every distinct (body, paper) point.
// Preserve both lips of same-panel cuts and coincident finger slits.
export function assembleCloth(p: Pattern, g: Grade, fabric: Fabric) {
  const { index, uv, weld, positions, normals } = p.mesh
  const slots = new Map<string, number>()
  const ids = Uint32Array.from(weld, (w, i) => {
    const key = w + ',' + uv[i * 2] + ',' + uv[i * 2 + 1]
    if (!slots.has(key)) slots.set(key, slots.size)
    return slots.get(key)!
  })
  const n = slots.size
  const triangles = Uint32Array.from(index, (j) => ids[j])
  const cells = new Float32Array(p.area.length * 8),
    ci = new Uint32Array(cells.buffer)
  const nodes = new Float32Array(n * 12),
    ni = new Uint32Array(nodes.buffer)
  const start = new Float32Array(n * 4),
    diagonal = new Float64Array(n)
  const incident = Array.from({ length: n }, () => [] as number[])
  const pairs = Array.from({ length: n }, () => new Map<number, number>())
  const [kx, ky] = fabrics[fabric]
  ids.forEach((id, i) => {
    for (let j = 0; j < 3; j++) {
      nodes[12 * id + j] = positions[3 * i + j] * 1000
      nodes[12 * id + 4 + j] = normals[3 * i + j]
      start[4 * id + j] = nodes[12 * id + j] + normals[3 * i + j]
    }
  })
  for (let f = 0; f < p.area.length; f++) {
    const i = f * 3,
      a = index[i] * 2,
      b = index[i + 1] * 2,
      c = index[i + 2] * 2,
      q = g.flat
    const x = q[b] - q[a],
      y = q[b + 1] - q[a + 1],
      u = q[c] - q[a],
      v = q[c + 1] - q[a + 1]
    const det = x * v - y * u,
      area = -det / 2
    if (!(area > 0)) throw Error('纸样存在翻面')
    const gx = [(y - v) / det, v / det, -y / det],
      gy = [(u - x) / det, -u / det, x / det]
    cells.set([area, gx[1], gy[1], gx[2], gy[2]], 8 * f + 3)
    for (let k = 0; k < 3; k++) {
      const id = triangles[i + k]
      ci[8 * f + k] = id
      incident[id].push(i + k)
      diagonal[id] += area * (kx * gx[k] ** 2 + ky * gy[k] ** 2)
    }
  }
  // Distribute spring stiffness over the tributary length of each seam.
  // This keeps a highly subdivided fingertip from becoming artificially rigid.
  const springs: { a: number; b: number; mm: number; run: number }[] = []
  g.runs.forEach(({ edges }, run) => {
    for (let i = 0; i < edges.length; i += 2) {
      const x = edges[i],
        y = edges[i + 1]
      const len = (a: number) => {
        const k = index[a] * 2,
          j = index[nextCorner(a)] * 2
        return Math.hypot(g.flat[k] - g.flat[j], g.flat[k + 1] - g.flat[j + 1])
      }
      const mm = (len(x) + len(y)) / 4
      for (const [l, r] of [
        [x, nextCorner(y)],
        [nextCorner(x), y],
      ]) {
        const a = triangles[l],
          b = triangles[r]
        if (a === b) continue
        if (p.triangles[l] !== p.triangles[r]) throw Error('缝边端点不匹配')
        springs.push({ a, b, mm, run })
        const k = mm * 180
        pairs[a].set(b, (pairs[a].get(b) ?? 0) + k)
        pairs[b].set(a, (pairs[b].get(a) ?? 0) + k)
      }
    }
  })
  const links: number[] = []
  for (let i = 0; i < n; i++) {
    ni[12 * i + 8] = links.length
    links.push(...incident[i])
    ni[12 * i + 9] = links.length
    for (const [b, k] of pairs[i]) {
      links.push(b, k)
      diagonal[i] += k
    }
    ni[12 * i + 10] = links.length
    nodes[12 * i + 3] = 0.26 / (diagonal[i] + 1)
    if (!pairs[i].size) continue
    // Draw each loose edge in toward its own panel before sewing.
    const d = [0, 0, 0]
    for (const corner of incident[i]) {
      for (const j of [nextCorner(corner), nextCorner(nextCorner(corner))]) {
        for (let k = 0; k < 3; k++) d[k] += nodes[12 * triangles[j] + k] - nodes[12 * i + k]
      }
    }
    const proj = d.reduce((s, v, k) => s + v * nodes[12 * i + 4 + k], 0)
    for (let k = 0; k < 3; k++) d[k] -= proj * nodes[12 * i + 4 + k]
    const scale = 2.5 / Math.max(1e-6, Math.hypot(...d))
    for (let k = 0; k < 3; k++) start[4 * i + k] += scale * d[k]
  }
  return {
    cells,
    nodes,
    triangles,
    links: packLinks(ni, links),
    springs,
    start,
    kx,
    ky,
  }
}
export type Cloth = ReturnType<typeof assembleCloth>

function percentile(values: number[], weights: number[], q = 0.95) {
  const ids = values.map((_, i) => i).sort((a, b) => values[a] - values[b])
  let total = weights.reduce((a, b) => a + b, 0) * q
  for (const i of ids) if ((total -= weights[i]) <= 0) return values[i]
  return values[ids[ids.length - 1]]
}

export function inspectCloth(
  p: Pattern,
  g: Grade,
  cloth: Cloth,
  points: Float32Array,
  prev: Float32Array,
) {
  if (
    !prev.every(Number.isFinite) ||
    !points.every(Number.isFinite) ||
    !points.some((v) => v !== 0)
  )
    throw Error('试缝求解发散')
  const { cells, triangles, nodes, springs, start } = cloth
  const strain = new Float32Array(p.area.length)
  const areas: number[] = [],
    extension: number[] = [],
    inverted: number[] = []
  const regions = parts.map((name) => ({ name, mm2: 0, over: 0, reversed: 0 }))
  for (let f = 0; f < p.area.length; f++) {
    const a = triangles[f * 3],
      b = triangles[f * 3 + 1],
      c = triangles[f * 3 + 2]
    const i = 8 * f
    const u: number[] = [],
      v: number[] = []
    for (let d = 0; d < 3; d++) {
      const x = points[4 * b + d] - points[4 * a + d],
        y = points[4 * c + d] - points[4 * a + d]
      u.push(x * cells[i + 4] + y * cells[i + 6])
      v.push(x * cells[i + 5] + y * cells[i + 7])
    }
    const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    const max = Math.max(0, principalRatio(dot(u, u), dot(u, v), dot(v, v)) - 1)
    const normal = [0, 1, 2].map(
      (k) => nodes[12 * a + 4 + k] + nodes[12 * b + 4 + k] + nodes[12 * c + 4 + k],
    )
    const cross = [0, 1, 2].map(
      (k) => u[(k + 1) % 3] * v[(k + 2) % 3] - u[(k + 2) % 3] * v[(k + 1) % 3],
    )
    const reversed = dot(cross, normal) >= 0
    const area = cells[i + 3],
      r = regions[p.zones[f]]
    r.mm2 += area
    if (max > 0.5) r.over += area
    if (reversed) {
      r.reversed += area
      inverted.push(f)
    }
    strain[f] = max
    extension.push(max)
    areas.push(area)
  }
  const movement: number[] = []
  for (let i = 0; i < points.length; i += 4)
    movement.push(
      Math.hypot(points[i] - prev[i], points[i + 1] - prev[i + 1], points[i + 2] - prev[i + 2]),
    )
  const seams = g.seams.map((s) => ({ ...s, maxGap: 0 }))
  const gap = (q: Float32Array, a: number, b: number) =>
    Math.hypot(q[a * 4] - q[b * 4], q[a * 4 + 1] - q[b * 4 + 1], q[a * 4 + 2] - q[b * 4 + 2])
  const weights = springs.map((s) => s.mm)
  const gaps = springs.map(({ a, b, run }) => {
    const value = gap(points, a, b)
    seams[run].maxGap = Math.max(seams[run].maxGap, value)
    return value
  })
  const sum = (k: 'over' | 'mm2' | 'reversed') => regions.reduce((s, r) => s + r[k], 0)
  const limitCount = points.reduce((n, v, i) => n + Number(i % 4 === 3 && v >= 15), 0)
  const report = {
    fabricNPerM: [cloth.kx, cloth.ky],
    boundary: g.boundary,
    mmPerPixel: g.mmPerPixel,
    incrementReduction: g.reduction,
    nodes: points.length / 4,
    faces: strain.length,
    rings: g.rings,
    seams,
    limitCount,
    gapBefore95: percentile(
      springs.map(({ a, b }) => gap(start, a, b)),
      weights,
    ),
    gap95: percentile(gaps, weights),
    gapMax: Math.max(...gaps),
    movement99: percentile(
      movement,
      movement.map(() => 1),
      0.99,
    ),
    strain95: percentile(extension, areas),
    over50: sum('over') / sum('mm2'),
    reversed: sum('reversed') / sum('mm2'),
    reversedCount: inverted.length,
    regions: regions.map((r) => ({
      name: r.name,
      mm2: r.mm2,
      over50: r.over / r.mm2,
      reversed: r.reversed / r.mm2,
    })),
  }
  // Numerical screens, not thresholds for human comfort or fabric safety.
  const failures: string[] = []
  if (report.gapMax > 3) failures.push('局部缝隙超过 3 mm')
  if (report.over50 > 0) failures.push('主伸长超出试验范围')
  if (report.reversedCount) failures.push('局部方向反转')
  if (report.movement99 > 0.1) failures.push('末段位移尚未稳定')
  if (limitCount) failures.push('达到接触近似的位移上限')
  if (seams.some((s) => s.chord > 1.5 * Math.min(s.left, s.right))) failures.push('端点直距不可达')
  return { report: { ...report, failures }, strain, triangles, points }
}

export const trialSteps = 2048

export async function trial(
  p: Pattern,
  fabric: Fabric,
  progress: (steps: number) => void,
  signal: AbortSignal,
  steps = trialSteps,
  sheetWidthCm = 150,
) {
  const g = grade(p, (10 * sheetWidthCm) / width, 8, 'trace')
  const cloth = assembleCloth(p, g, fabric)
  const { points, prev } = await relaxCloth(cloth, steps, progress, signal)
  const result = inspectCloth(p, g, cloth, points, prev)
  return { ...result, grade: g, report: { ...result.report, steps, fabric } }
}
export type Trial = Awaited<ReturnType<typeof trial>>
