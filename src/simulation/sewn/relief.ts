// Shape derivatives for the inverse design step only. The forward solver
// does not see these objectives and never clamps a measured stretch.
import { length } from './assemble.ts'
import { screens } from './criteria.ts'
import { numbers, reliefMm, type PointList } from './metric.ts'
import type { Block } from './template.ts'

// Half the squared excess of the largest singular value of a settled face,
// scaled into the same units as the squared displacement objective. F maps
// material x and y to two consecutive 3D vectors.
export function stretchLoss(F: Float64Array, influenceMm: number) {
  let xx = 0,
    xy = 0,
    yy = 0
  for (let j = 0; j < 3; j++) {
    xx += F[j] * F[j]
    xy += F[j] * F[j + 3]
    yy += F[j + 3] * F[j + 3]
  }
  const gap = Math.hypot(xx - yy, 2 * xy)
  const norm = Math.sqrt(0.5 * (xx + yy + gap))
  const excess = norm - (1 + screens.planningMax)
  if (excess <= 0) return
  const weight = influenceMm * influenceMm * excess
  const derivative = numbers(6)
  if (gap <= 1e-12 * (xx + yy)) {
    // At a repeated singular value use the symmetric subgradient.
    for (let j = 0; j < 6; j++) derivative[j] = (0.5 * weight * F[j]) / norm
  } else {
    const angle = 0.5 * Math.atan2(2 * xy, xx - yy)
    const u = Math.cos(angle),
      v = Math.sin(angle)
    for (let j = 0; j < 3; j++) {
      const d = (weight * (u * F[j] + v * F[j + 3])) / norm
      derivative[j] = u * d
      derivative[j + 3] = v * d
    }
  }
  return { value: 0.5 * excess * weight, derivative }
}

// Integrate positive relaxed-length deficits independently on each lip.
// A tapered displacement in the edge direction spreads the change into
// neighbouring cloth. Only visit triangles reachable on the *same* panel,
// even if other pieces are packed inside the search radius.
type Material = Pick<Block, 'triangles' | 'paperNodes' | 'weld' | 'seams'>
const charts = new WeakMap<Material, Set<number>[]>()

function adjacency(b: Material) {
  const cached = charts.get(b)
  if (cached) return cached
  const graph = Array.from({ length: b.paperNodes }, () => new Set<number>())
  for (let i = 0; i < b.triangles.length; i += 3)
    for (let j = 0; j < 3; j++) {
      const a = b.triangles[i + j],
        c = b.triangles[i + ((j + 1) % 3)]
      graph[a].add(c)
      graph[c].add(a)
    }
  charts.set(b, graph)
  return graph
}

export function seamRecovery(
  b: Material,
  p: Float64Array,
  settled: PointList,
  radius = 2 * reliefMm,
  reference: PointList = settled,
) {
  const data = numbers(p.length)
  let graph: Set<number>[] | undefined
  const stamp = new Uint32Array(b.paperNodes)
  const queue = new Uint32Array(b.paperNodes)
  let id = 0
  for (const { points } of b.seams)
    for (let j = 2; j < points.length; j++) {
      const a = points[j - 2],
        c = points[j],
        L = length(p, a, c)
      const worn = settled[b.weld[a]].distanceTo(settled[b.weld[c]])
      const deficit = worn / (1 + screens.planningMax) - L
      if (deficit <= 0) continue
      // Spread the missing length towards the feeding side. A seam
      // that slid along its own tangent needs an asymmetric correction.
      // Reversing the traversal reverses both the drift and the tangent.
      const start = settled[b.weld[a]],
        finish = settled[b.weld[c]]
      const drift =
        start
          .clone()
          .sub(reference[b.weld[a]])
          .add(finish)
          .sub(reference[b.weld[c]])
          .dot(finish.clone().sub(start)) /
        (2 * worn)
      const offset = 0.85 * Math.tanh(drift / 5)
      graph ??= adjacency(b)
      const u = (p[2 * c] - p[2 * a]) / L,
        v = (p[2 * c + 1] - p[2 * a + 1]) / L
      const cx = (p[2 * c] + p[2 * a]) / 2,
        cy = (p[2 * c + 1] + p[2 * a + 1]) / 2
      queue[0] = a
      queue[1] = c
      stamp[a] = stamp[c] = ++id
      for (let k = 0, end = 2; k < end; k++) {
        const i = queue[k],
          x = p[2 * i] - cx,
          y = p[2 * i + 1] - cy
        const d2 = (x * x + y * y) / (radius * radius)
        if (d2 > 16) continue
        const delta = deficit * ((x * u + y * v) / radius - offset) * Math.exp(-0.5 * d2)
        data[2 * i] += u * delta
        data[2 * i + 1] += v * delta
        for (const n of graph[i])
          if (stamp[n] !== id) {
            queue[end++] = n
            stamp[n] = id
          }
      }
    }
  return data
}
