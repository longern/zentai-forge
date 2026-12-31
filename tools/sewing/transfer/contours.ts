// This offline check uses the piecewise affine overlay actually sent to
// print. It measures complete colour edges, including newly inserted
// crossings, independently of the spherical fit and its soft extents.
import assert from 'node:assert/strict'
import { Vector3 } from 'three'
import { intersectCharts, type Chart } from '../../../src/print/transfer/common.ts'
import type { Mark } from '../../../src/print/transfer/marks.ts'

type Segment = { a: Vector3; b: Vector3 }
type Interval = Segment & { lo: number; hi: number }
type Edge = { u: number[]; v: number[]; cuts: Interval[] }
const axes = Array.from({ length: 321 }, (_, i) => {
  const z = 1 - (2 * i) / 320,
    r = Math.sqrt(1 - z * z),
    a = i * Math.PI * (Math.sqrt(5) - 1)
  return new Vector3(Math.cos(a) * r, Math.sin(a) * r, z)
})
function outline(segments: Segment[]) {
  let length = 0
  const center = new Vector3()
  for (const { a, b } of segments) {
    const step = a.distanceTo(b)
    center.addScaledVector(a, step * 0.5).addScaledVector(b, step * 0.5)
    length += step
  }
  assert.ok(length > 0 && Number.isFinite(length))
  center.divideScalar(length)
  const width = axes.map((axis) => {
    let min = Infinity,
      max = -Infinity
    for (const { a, b } of segments) {
      const x = a.dot(axis),
        y = b.dot(axis)
      min = Math.min(min, x, y)
      max = Math.max(max, x, y)
    }
    return max - min
  })
  return { length, center, width }
}

// The colour edge may coincide with a split edge. Retain each interval
// only once. A hole or a change of address between runs is an error.
function unite(cuts: Interval[]) {
  const path: Segment[] = []
  let end = 0
  for (const { lo, hi, a, b } of cuts.sort((a, b) => a.lo - b.lo || b.hi - a.hi)) {
    if (hi <= end) continue
    assert.ok(lo <= end + 1e-8, 'Gap in a transferred colour edge')
    const from = lo >= end ? a : a.clone().lerp(b, (end - lo) / (hi - lo))
    if (path.length) assert.ok(from.distanceTo(path.at(-1)!.b) < 1e-5, 'Jump within a colour edge')
    path.push({ a: from, b })
    end = hi
  }
  assert.ok(end > 1 - 1e-8, 'Missing end of a colour edge')
  return path
}

// A point on x + y = 1 is stored as two independently rounded float32
// values. Intersect its address with the parent simplex before computing
// the span of a short edge. Reject an actual out-of-bounds endpoint.
function endpoint(p: number[]) {
  assert.ok(p.every((s) => s >= -(2 ** -24) && s <= 1 + 2 ** -24))
  assert.ok(Math.abs(p[0] + p[1] + p[2] - 1) < 1e-12)
  if (p.every((v) => v >= 0)) return p
  const q = p.map((v) => Math.max(0, v))
  const total = q[0] + q[1] + q[2]
  return q.map((v) => v / total)
}

export function auditMarks(marks: Mark[], body: Chart, cloth: Chart, world: Vector3[]) {
  if (!marks.length) return []
  const onFace = new Map<number, Edge[]>()
  const lines = marks.map(({ edges, sites }) =>
    edges.map(([i, j]) => {
      const a = sites[i],
        b = sites[j]
      assert.equal(a.face, b.face)
      const edge: Edge = { u: endpoint(a.bary), v: endpoint(b.bary), cuts: [] }
      const list = onFace.get(a.face)
      if (list) list.push(edge)
      else onFace.set(a.face, [edge])
      return edge
    }),
  )
  intersectCharts(body, cloth, (f, g, p, n) => {
    const list = onFace.get(f)
    if (!list) return
    const [a, b, c] = [0, 1, 2].map((i) => world[cloth.index[3 * g + i]])
    const position = (k: number) =>
      new Vector3()
        .addScaledVector(a, 1 - p[k + 2] - p[k + 3])
        .addScaledVector(b, p[k + 2])
        .addScaledVector(c, p[k + 3])
    const first = position(0)
    for (let k = 8; k < 4 * n; k += 4) {
      const ax = p[k - 4] - p[0],
        ay = p[k - 3] - p[1],
        bx = p[k] - p[0],
        by = p[k + 1] - p[1]
      const det = ax * by - ay * bx
      assert.ok(det > 0)
      function weights(v: number[]) {
        const x = v[1] - p[0],
          y = v[2] - p[1]
        const q = (x * by - y * bx) / det,
          r = (ax * y - ay * x) / det
        return [1 - q - r, q, r]
      }
      const second = position(k - 4),
        third = position(k)
      for (const edge of list) {
        const u = weights(edge.u),
          v = weights(edge.v)
        let lo = 0,
          hi = 1
        for (let i = 0; i < 3; i++) {
          const x = Math.abs(u[i]) < 1e-10 ? 0 : u[i],
            y = Math.abs(v[i]) < 1e-10 ? 0 : v[i]
          if (x < 0 && y < 0) {
            hi = -1
            break
          }
          if (x < 0) lo = Math.max(lo, x / (x - y))
          if (y < 0) hi = Math.min(hi, x / (x - y))
        }
        if (hi - lo <= 1e-12) continue
        const point = (q: number) => {
          const w = (j: number) => u[j] * (1 - q) + v[j] * q
          return new Vector3()
            .addScaledVector(first, w(0))
            .addScaledVector(second, w(1))
            .addScaledVector(third, w(2))
        }
        edge.cuts.push({ lo, hi, a: point(lo), b: point(hi) })
      }
    }
  })
  return marks.map((mark, i) => {
    const before = outline(
      mark.edges.map(([a, b]) => ({
        a: mark.sites[a].point,
        b: mark.sites[b].point,
      })),
    )
    const pieces = lines[i].flatMap((e) => unite(e.cuts))
    const after = outline(pieces)
    // For a front-facing motif distinguish lateral drift in its own
    // plane from the normal offset of the worn cloth. A wrapping stripe
    // has no single front. Do not assign a viewing direction to it.
    const d = after.center.clone().sub(before.center)
    const normal = mark.curved ? null : d.dot(mark.normal)
    const transverse = normal === null ? null : d.clone().addScaledVector(mark.normal, -normal)
    const delta = before.width.map((v, i) => Math.abs(v - after.width[i])).sort((a, b) => a - b)
    return {
      segments: pieces.length,
      sourceCenterMm: before.center.toArray(),
      wornCenterMm: after.center.toArray(),
      centerDistanceMm: d.length(),
      centerPlaneOffsetMm: transverse?.length() ?? null,
      centerNormalOffsetMm: normal,
      sourceLengthMm: before.length,
      wornLengthMm: after.length,
      axisCount: axes.length,
      absoluteWidthDifferenceMm: {
        mean: delta.reduce((sum, x) => sum + x, 0) / delta.length,
        p95: delta[Math.floor(delta.length * 0.95)],
        max: delta.at(-1),
      },
    }
  })
}
