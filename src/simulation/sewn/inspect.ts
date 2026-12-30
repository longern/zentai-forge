import { screens } from './criteria.ts'
import { Vector3 } from 'three'
import { principalRatio } from '../pattern.ts'
import type { Block } from './template.ts'
import type { Fit } from './fit.ts'
import type { Phase } from './relax.ts'
import { basis, metric, numbers } from './metric.ts'
import { length } from './assemble.ts'

export function quantile(x: ArrayLike<number>, q: number, weight?: ArrayLike<number>) {
  const order = Array.from({ length: x.length }, (_, i) => i).sort((i, j) => x[i] - x[j])
  if (!weight) return x[order[Math.max(0, Math.ceil(q * order.length) - 1)]]
  let remaining = q * order.reduce((s, i) => s + weight[i], 0)
  for (const i of order) if ((remaining -= weight[i]) <= 0) return x[i]
  return x[order[order.length - 1]]
}

export function strain(paper: Float64Array, b: Block, phase: Phase) {
  const { indices: t, points } = phase.surface
  const r = basis(paper, b.triangles),
    m = metric(r, t, points)
  const extension = numbers(b.faces),
    areas = numbers(b.faces)
  const byPanel = b.panels.map((name) => ({ name, area: 0, over: 0, peak: 0 }))
  let peak = 0,
    total = 0,
    over = 0,
    overCount = 0,
    slack = 0
  for (let i = 0; i < b.faces; i++) {
    const j = 3 * i,
      a = (areas[i] = r[5 * i + 4])
    const ratio = principalRatio(m[j], m[j + 1], m[j + 2])
    if (!Number.isFinite(ratio)) throw Error('试缝结果无效')
    const e = (extension[i] = Math.max(0, ratio - 1))
    const panel = byPanel[b.panel[i]]
    panel.area += a
    total += a
    panel.peak = Math.max(panel.peak, e)
    peak = Math.max(peak, e)
    if (e > screens.extensionMax) {
      over += a
      overCount++
      panel.over += a
    }
    if (ratio < 0.99) slack += a
  }
  return {
    extension,
    areas,
    stats: {
      peak,
      p95: quantile(extension, 0.95, areas),
      over50: over / total,
      overCount,
      slack: slack / total,
      area: total,
    },
    byPanel: byPanel.map(({ name, area, peak, over }) => ({
      name,
      area,
      peak,
      over50: over / area,
    })),
  }
}

export function seams(b: Block, fit: Fit, open: Phase, closed: Phase) {
  const { paper } = fit
  const dist = (p: Vector3[], i: number, j: number) => p[i].distanceTo(p[j])
  const parts = new Uint8Array(b.paperNodes)
  b.triangles.forEach((x, i) => {
    parts[x] = b.panel[Math.floor(i / 3)]
  })
  const stations = open.stitches
  const weight = stations.map((x) => x.mm)
  const gaps = stations.map((s) => dist(open.surface.points, s.a, s.b))
  const initial = stations.map((s) => dist(open.initial, s.a, s.b))
  const z = closed.surface.points
  const runs = b.seams.map(({ key, points: q }, id) => {
    let left = 0,
      right = 0,
      sewn = 0,
      maxFeed = 0,
      gapMax = 0,
      peak = 0
    for (let j = 2; j < q.length; j += 2) {
      const a = length(paper, q[j - 2], q[j]),
        c = length(paper, q[j - 1], q[j + 1])
      const d = dist(z, b.weld[q[j - 2]], b.weld[q[j]])
      left += a
      right += c
      sewn += d
      maxFeed = Math.max(maxFeed, Math.max(a, c) / Math.min(a, c) - 1)
      peak = Math.max(peak, d / Math.min(a, c) - 1)
    }
    stations.forEach((s, i) => {
      if (s.run === id) gapMax = Math.max(gapMax, gaps[i])
    })
    return {
      key,
      a: b.panels[parts[q[0]]],
      b: b.panels[parts[q[1]]],
      intervals: q.length / 2 - 1,
      left,
      right,
      sewn,
      maxFeed,
      gapMax,
      peak,
      mismatch: Math.max(left, right) / Math.min(left, right) - 1,
      chord: dist(z, b.weld[q[0]], b.weld[q[q.length - 2]]),
    }
  })
  return {
    runs,
    gapBefore95: quantile(initial, 0.95, weight),
    gap95: quantile(gaps, 0.95, weight),
    gapMax: Math.max(...gaps),
    maxFeed: Math.max(...runs.map((r) => r.maxFeed)),
  }
}

// A simple polygon for each paper panel is required even when the Jacobian
// of every triangle is positive. Also count inter-panel crossings separately.
export function inspectRims(b: Block, p: Float64Array) {
  const parts = new Uint8Array(b.paperNodes)
  b.triangles.forEach((x, i) => {
    parts[x] = b.panel[Math.floor(i / 3)]
  })
  const edges: { a: number; b: number; x: number; end: number; y: number; top: number }[] = []
  for (const { points: q } of b.seams)
    for (let i = 2; i < q.length; i++) {
      const a = q[i - 2],
        d = q[i]
      edges.push({
        a,
        b: d,
        x: Math.min(p[a * 2], p[d * 2]),
        end: Math.max(p[a * 2], p[d * 2]),
        y: Math.min(p[a * 2 + 1], p[d * 2 + 1]),
        top: Math.max(p[a * 2 + 1], p[d * 2 + 1]),
      })
    }
  edges.sort((a, b) => a.x - b.x)
  function side(a: number, c: number, d: number) {
    return (
      (p[2 * c] - p[2 * a]) * (p[2 * d + 1] - p[2 * a + 1]) -
      (p[2 * c + 1] - p[2 * a + 1]) * (p[2 * d] - p[2 * a])
    )
  }
  let self = 0,
    between = 0
  for (let j = 0; j < edges.length; j++) {
    const u = edges[j]
    for (let i = j + 1; i < edges.length && edges[i].x <= u.end; i++) {
      const v = edges[i]
      if (u.y > v.top || u.top < v.y || u.a === v.a || u.b === v.a || u.a === v.b || u.b === v.b)
        continue
      if (
        side(u.a, u.b, v.a) * side(u.a, u.b, v.b) <= 0 &&
        side(v.a, v.b, u.a) * side(v.a, v.b, u.b) <= 0
      ) {
        if (parts[u.a] === parts[v.a]) self++
        else between++
      }
    }
  }
  // Two disjoint boundaries can still have overlapping interiors: a small
  // piece may have moved completely inside a larger piece during grading.
  if (!self && !between) {
    const rims = b.panels.map((_, i) => edges.filter((e) => parts[e.a] === i))
    for (const ring of rims) {
      const v = ring[0].a,
        y = p[2 * v + 1],
        x = p[2 * v]
      for (const other of rims) {
        if (ring === other) continue
        let inside = false
        for (const { a, b: d } of other) {
          const y0 = p[2 * a + 1],
            y1 = p[2 * d + 1]
          if (y0 > y === y1 > y) continue
          if (x < p[2 * a] + ((p[2 * d] - p[2 * a]) * (y - y0)) / (y1 - y0)) inside = !inside
        }
        if (inside) between++
      }
    }
  }
  return { self, between }
}

export function displacement(b: Block, { paper, raw }: Fit) {
  const seen = new Set<number>()
  for (const s of b.seams) for (const i of s.points) seen.add(i)
  const shift = [...seen].map((i) =>
    Math.hypot(paper[2 * i] - raw[2 * i], paper[2 * i + 1] - raw[2 * i + 1]),
  )
  return { median: quantile(shift, 0.5), p95: quantile(shift, 0.95), max: Math.max(...shift) }
}

export function inspectPhase(b: Block, fit: Fit, phase: Phase, closed: boolean) {
  const { surface, audit, prev } = phase
  const material = strain(fit.paper, b, phase)
  const motion = surface.points.map((v, i) => v.distanceTo(prev[i]))
  const travel = surface.points.map((v, i) =>
    v.distanceTo(fit.reference.points[closed ? i : b.weld[i]]),
  )
  let referenceFlips = 0
  const sum = new Vector3(),
    n = new Vector3()
  surface.faces.forEach((t, i) => {
    sum.set(0, 0, 0)
    for (let k = 0; k < 3; k++) sum.add(fit.normals[b.sewn[3 * i + k]])
    if (t.getNormal(n).dot(sum) <= 0) referenceFlips++
  })
  const stats = {
    ...material.stats,
    planeError: planeError(phase),
    steps: phase.steps,
    secondaryAreaChecks: phase.secondaryAreaChecks,
    nodes: surface.points.length,
    movement99: quantile(motion, 0.99),
    movementMax: Math.max(...motion),
    travelMax: Math.max(...travel),
    self: phase.self,
    body: audit.collisions.length,
    referenceFlips,
    centreFlips: audit.centreFlips,
    nodeFlips: audit.nodeFlips,
    reversed: audit.inverted,
    contacts: phase.contacts.reduce((sum, row) => sum + row.length, 0),
    beforeSelfContact: phase.preContactCrossings,
  }
  return { ...material, stats }
}

// Audit the actual uploaded f32 constraints, in displacement coordinates.
// There is no tolerance in the integrator that suppresses failed planes.
function planeError({ stepper: { nodes, support }, surface }: Phase) {
  const extras = support!
  const id = new Uint32Array(nodes.buffer)
  let error = 0
  const d = new Vector3(),
    normal = new Vector3()
  surface.points.forEach((x, i) => {
    const k = 12 * i
    d.copy(x).sub(normal.fromArray(nodes, k))
    error = Math.max(error, -d.dot(normal.fromArray(nodes, k + 4)))
    const end = k + 12 < id.length ? id[k + 23] * 4 : extras.length
    for (let j = id[k + 11] * 4; j < end; j += 4)
      error = Math.max(error, extras[j + 3] - d.dot(normal.fromArray(extras, j)))
  })
  return error
}

export type StageMetrics = ReturnType<typeof inspectPhase>['stats']

export function stageFailures(r: StageMetrics) {
  const failures: string[] = []
  if (!Object.values(r).every(Number.isFinite)) failures.push('数值无效')
  if (r.movement99 > screens.movement99Mm) failures.push('末段位移 P99 超过 0.1 mm')
  else if (r.movementMax > screens.movementMaxMm) failures.push('末段有节点位移超过 0.1 mm')
  if (r.planeError > screens.planeErrorMm) failures.push('接触约束残差超过 0.001 mm')
  if (r.travelMax >= screens.travelMaxMm) failures.push('位移超出局部接触适用范围')
  if (r.overCount > 0 || r.peak > screens.extensionMax) failures.push('主伸长超过 50%')
  if (r.referenceFlips || r.reversed || r.centreFlips || r.nodeFlips) failures.push('局部翻面')
  if (r.self) failures.push('裁片相交')
  if (r.body) failures.push('穿过人体')
  return failures
}
