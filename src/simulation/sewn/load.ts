import { Vector3 } from 'three'
import type { Fit } from './fit.ts'
import type { Phase } from './relax.ts'
import type { Block } from './template.ts'
import { quantile } from './inspect.ts'
import { numbers } from './metric.ts'
import { parts, type Pattern } from '../pattern.ts'

// Assess whether the peak sits on a single small element. Restrict
// neighbours by edge-path distance so an adjacent finger on the other
// side of an air gap does not contribute. This does not change the peak.
function peakPatch(surface: Phase['surface'], load: number[], area: Float64Array, ids: number[]) {
  const peak = load.indexOf(Math.max(...load))
  const { indices, points } = surface
  const adj = points.map(() => [] as number[])
  indices.forEach((v, i) => adj[v].push(indices[i % 3 === 2 ? i - 2 : i + 1]))
  const dist = points.map(() => Infinity),
    pending = new Set<number>([peak])
  dist[peak] = 0
  while (pending.size) {
    let i = -1
    for (const j of pending) if (i < 0 || dist[j] < dist[i]) i = j
    pending.delete(i)
    for (const j of adj[i]) {
      const d = dist[i] + points[i].distanceTo(points[j])
      if (d > 10 || d >= dist[j]) continue
      dist[j] = d
      pending.add(j)
    }
  }
  const patches = [5, 10].map((radius) => {
    let size = 0,
      force = 0,
      nodes = 0
    dist.forEach((d, i) => {
      if (d <= radius) {
        size += area[i]
        force += load[i] * area[i]
        nodes++
      }
    })
    return { radiusMm: radius, areaMm2: size, meanKPa: force / size, nodes }
  })
  return {
    node: peak,
    zone: parts[ids[peak]],
    areaMm2: area[peak],
    positionMm: points[peak].toArray(),
    patches,
  }
}

// Tensile membrane force at a welded vertex in mN, divided by its
// deformed tributary area in mm². Report a normal load proxy, not skin
// pressure. Exclude the numerical backing, fold barrier and compression.
export function normalLoad(b: Block, fit: Fit, closed: Phase, p: Pattern) {
  const { surface, stepper } = closed
  const { cells, kx, ky } = stepper
  const n = b.sewnNodes,
    force = Array.from({ length: n }, () => new Vector3()),
    area = numbers(n)
  const u = new Vector3(),
    v = new Vector3(),
    du = new Vector3(),
    dv = new Vector3()
  const pos = new Vector3(),
    neg = new Vector3(),
    right = new Vector3(),
    up = new Vector3()
  const fibre = (a: Vector3, k: number) => k * Math.max(0, 1 - 1 / Math.max(a.length(), 1e-6))
  const bias = 0.08 * Math.min(kx, ky)
  surface.faces.forEach((t, f) => {
    const j = f * 8,
      A = cells[j + 3]
    du.subVectors(t.b, t.a)
    dv.subVectors(t.c, t.a)
    u.copy(du)
      .multiplyScalar(cells[j + 4])
      .addScaledVector(dv, cells[j + 6])
    v.copy(du)
      .multiplyScalar(cells[j + 5])
      .addScaledVector(dv, cells[j + 7])
    pos.addVectors(u, v).multiplyScalar(Math.SQRT1_2)
    neg.subVectors(u, v).multiplyScalar(Math.SQRT1_2)
    pos.multiplyScalar(Math.SQRT1_2 * fibre(pos, bias))
    neg.multiplyScalar(Math.SQRT1_2 * fibre(neg, bias))
    const shear = ((25 * ky) / 290) * u.dot(v)
    right
      .copy(u)
      .multiplyScalar(fibre(u, kx))
      .add(pos)
      .add(neg)
      .addScaledVector(v, shear)
      .multiplyScalar(A)
    up.copy(v)
      .multiplyScalar(fibre(v, ky))
      .add(pos)
      .sub(neg)
      .addScaledVector(u, shear)
      .multiplyScalar(A)
    const share = t.getArea() / 3
    const a = b.sewn[3 * f]
    area[a] += share
    for (let k = 1; k < 3; k++) {
      const i = b.sewn[3 * f + k]
      area[i] += share
      const x = cells[j + 2 + 2 * k],
        y = cells[j + 3 + 2 * k]
      force[i].addScaledVector(right, x).addScaledVector(up, y)
      force[a].addScaledVector(right, -x).addScaledVector(up, -y)
    }
  })
  const pressure = force.map((g, i) => Math.max(0, g.dot(fit.normals[i])) / area[i])
  const ids = surface.points.map((v) => p.zones[fit.body.nearest(v).face])
  function summary(group: number[]) {
    const weights = group.map((i) => area[i]),
      q = group.map((i) => pressure[i])
    let total = 0,
      high = 0,
      low = 0
    for (const i of group) {
      total += area[i]
      if (pressure[i] > 1.5) high += area[i]
      if (pressure[i] < 0.02) low += area[i]
    }
    return {
      p95: quantile(q, 0.95, weights),
      peak: Math.max(...q),
      above1_5: high / total,
      below0_02: low / total,
    }
  }
  const zones = parts
    .map((name, k) => {
      const group = ids.flatMap((id, i) => (id === k ? [i] : []))
      return group.length ? { name, ...summary(group) } : null
    })
    .filter((v) => v !== null)
  if (!pressure.every(Number.isFinite)) throw Error('法向载荷计算失败')
  const hotspot = peakPatch(surface, pressure, area, ids)
  return {
    pressure: Float32Array.from(pressure),
    summary: { ...summary(pressure.map((_, i) => i)), zones, hotspot },
  }
}

export function coverage(fit: Fit, closed: Phase) {
  const { surface } = closed
  const gnm = fit.body
  const clothWinding = surface.winding(gnm.points[0])
  const bodyWinding = gnm.winding(surface.points[0])
  const enclosed =
    !closed.audit.collisions.length &&
    !closed.self &&
    Math.abs(1 - clothWinding) < 1e-4 &&
    Math.abs(bodyWinding) < 1e-4
  const weights = numbers(gnm.points.length)
  for (let j = 0; j < gnm.faces.length; j++) {
    const share = gnm.faces[j].getArea() / 3
    for (let k = 0; k < 3; k++) weights[gnm.indices[3 * j + k]] += share
  }
  const d = gnm.points.map((v) => surface.nearest(v).distance)
  const sum = weights.reduce((s, v) => s + v, 0)
  return {
    enclosed,
    clothWinding,
    bodyWinding,
    samples: d.length,
    p95: quantile(d, 0.95, weights),
    near3: weights.reduce((s, v, i) => s + (d[i] <= 3 ? v : 0), 0) / sum,
    max: Math.max(...d),
  }
}
