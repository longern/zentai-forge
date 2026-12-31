import { Vector3 } from 'three'
import { principalRatio } from '../pattern.ts'
import { merge } from './assemble.ts'
import { screens } from './criteria.ts'
import { basis, metric } from './metric.ts'
import type { Plane } from './contact.ts'
import { nearestFeasible } from './projection.ts'
import { Surface } from './surface.ts'
import { sweep } from './sweep.ts'
import type { Block } from './template.ts'

// Coordinate precision matches the saved tangent frames and registration.
export function f32(v: Vector3) {
  return new Vector3(Math.fround(v.x), Math.fround(v.y), Math.fround(v.z))
}

export function minimumQuadratic(a: number, b: number, c: number) {
  // Bernstein coefficients, with the interior critical point if convex.
  const k = a - 2 * b + c
  const s = k > 0 ? Math.max(0, Math.min(1, (a - b) / k)) : 0
  return Math.min(a, c, a * (1 - s) ** 2 + 2 * b * s * (1 - s) + c * s * s)
}

// Shortest distance *on cloth*, not through folds to a nearby finger.
// Only the finite neighbourhood used in delay() needs to be expanded.
function neighbourhood(mesh: Surface, bad: Set<number>, limit: number) {
  const { indices: t, points } = mesh
  const edges = points.map(() => [] as number[])
  for (let i = 0; i < t.length; i += 3) {
    for (let j = 0; j < 3; j++) {
      const a = t[i + j],
        b = t[i + ((j + 1) % 3)]
      edges[a].push(b)
      edges[b].push(a)
    }
  }
  const d = new Float64Array(points.length).fill(limit)
  const queue: number[] = [],
    pending = new Uint8Array(d.length)
  const update = (i: number, r: number) => {
    if (!(d[i] > r)) return
    d[i] = r
    if (!pending[i]) {
      queue.push(i)
      pending[i] = 1
    }
  }
  bad.forEach((f) => {
    for (let j = 0; j < 3; j++) update(t[3 * f + j], 0)
  })
  for (let i = 0; i < queue.length; i++) {
    const a = queue[i]
    pending[a] = 0
    for (const b of edges[a]) update(b, d[a] + points[a].distanceTo(points[b]))
  }
  return d
}

function delay(z: Vector3[], end: Vector3[], distance: Float64Array, width: number) {
  return z.map((p, i) => {
    const t = Math.min(distance[i] / width, 1)
    return t === 1 ? end[i].clone() : p.clone().lerp(end[i], t * t * (3 - 2 * t))
  })
}

// A spatial blend of two locally admissible poses can stretch a small
// triangle in the transition zone. Project the *waypoint only* onto
// ||F u|| <= limit for the largest right singular direction u. The
// correction is minimal in Euclidean node distance and has zero sum.
// Revisit adjacent faces after each sweep. Neither endpoint is touched.
export function limitWaypoint(g: Float64Array, t: Uint16Array, proposal: Vector3[]) {
  const max = 1 + screens.extensionMax
  const v = new Vector3(),
    e = new Vector3()
  let mid = proposal
  for (let pass = 0; pass < 24; pass++) {
    const m = metric(g, t, mid)
    let changed = false
    for (let i = 0, k = 0; i < t.length; i += 3, k += 5) {
      if (principalRatio(m[i], m[i + 1], m[i + 2]) <= max) continue
      if (mid === proposal) mid = proposal.map((q) => q.clone())
      const theta = 0.5 * Math.atan2(2 * m[i + 1], m[i] - m[i + 2])
      const c = Math.cos(theta),
        s = Math.sin(theta)
      const b = c * g[k] + s * g[k + 1],
        d = c * g[k + 2] + s * g[k + 3],
        a = -b - d
      const x = mid[t[i]],
        y = mid[t[i + 1]],
        z = mid[t[i + 2]]
      v.subVectors(y, x).multiplyScalar(b).addScaledVector(e.subVectors(z, x), d)
      const length = v.length()
      if (length <= max) continue
      // Leave clearance to make the projection insensitive to roundoff.
      const step = (max - 0.002 - length) / (length * (a * a + b * b + d * d))
      x.addScaledVector(v, step * a)
      y.addScaledVector(v, step * b)
      z.addScaledVector(v, step * d)
      changed = true
    }
    if (!changed) break
  }
  return mid
}

type Segment = ReturnType<typeof segment>['report']
type Conflict = { i: number; j: number; self: boolean }
export type PathReport = {
  kind: 'direct' | 'staged' | 'unresolved'
  passed: boolean
  widthMm: number | null
  localShiftMm?: number
  waypointAdjustmentMm?: number
  direct: Segment
  segments: Segment[]
}
export type Closure = { report: PathReport; waypoint: Float64Array | null }

export function intervalShape(
  b: Block,
  g: Float64Array,
  ref: Vector3[],
  frame: Vector3[],
  start: Surface,
  end: Vector3[],
  opened: boolean,
  bothOpen = false,
) {
  const failed = new Set<number>()
  const { indices: t, points: x } = start,
    u = bothOpen ? b.triangles : b.sewn
  const m0 = metric(g, t, x),
    m1 = metric(g, u, end)
  const a = new Vector3(),
    h = new Vector3(),
    c = new Vector3(),
    d = new Vector3()
  const v = new Vector3(),
    n = new Vector3()
  const area = (p: Vector3, q: Vector3) => v.crossVectors(p, q).dot(n)
  const stretch = (m: Float64Array, j: number) =>
    Math.max(0, principalRatio(m[j], m[j + 1], m[j + 2]) - 1)
  const travel = (i: number) => x[i].distanceTo(ref[opened ? b.weld[i] : i])
  const delta = end.map((p, i) => p.distanceTo(ref[bothOpen ? b.weld[i] : i]))
  let minReferenceAreaRatio = Infinity,
    peak = 0,
    travelMaxMm = 0,
    invalidFaces = 0
  let openingGradient = 0
  for (let j = 0, f = 0; j < u.length; j += 3, f++) {
    // Fixed material normal used for both ends of this interval.
    const i0 = u[j],
      i1 = u[j + 1],
      i2 = u[j + 2]
    n.addVectors(frame[b.sewn[j]], frame[b.sewn[j + 1]])
      .add(frame[b.sewn[j + 2]])
      .divideScalar(3)
    a.subVectors(x[t[j + 1]], x[t[j]])
    h.subVectors(x[t[j + 2]], x[t[j]])
    c.subVectors(end[i1], end[i0])
    d.subVectors(end[i2], end[i0])
    const ratio =
      minimumQuadratic(area(a, h), 0.5 * (area(a, d) + area(c, h)), area(c, d)) / (2 * g[5 * f + 4])
    // The spectral norm of an affine deformation and distance to a fixed
    // node are convex. Their maximum on each segment is at an endpoint.
    const extension = Math.max(stretch(m0, j), stretch(m1, j))
    const distance = Math.max(
      travel(t[j]),
      travel(t[j + 1]),
      travel(t[j + 2]),
      delta[i0],
      delta[i1],
      delta[i2],
    )
    let sound = true
    if (bothOpen) {
      // The opening motion may not crush tiny faces to make room.
      // Bound the operator norm of the displacement gradient w.r.t.
      // the equilibrated, still separate lips. Each direction retains
      // at least half its length throughout this segment.
      const aa = a.lengthSq(),
        hh = h.lengthSq(),
        ah = a.dot(h)
      const p = c.sub(a),
        q = d.sub(h)
      const pp = p.lengthSq(),
        qq = q.lengthSq(),
        pq = p.dot(q)
      const det = aa * hh - ah * ah
      const tr = (pp * hh + qq * aa - 2 * pq * ah) / det
      const squared = 0.5 * (tr + Math.sqrt(Math.max(0, tr * tr - (4 * (pp * qq - pq * pq)) / det)))
      const size = Math.sqrt(Math.max(0, squared))
      openingGradient = Math.max(openingGradient, size)
      sound = size <= 0.5 && ratio >= (0.4 * area(a, h)) / (2 * g[5 * f + 4])
    }
    minReferenceAreaRatio = Math.min(minReferenceAreaRatio, ratio)
    peak = Math.max(peak, extension)
    travelMaxMm = Math.max(travelMaxMm, distance)
    if (!(
      sound &&
      ratio > 1e-9 &&
      extension <= screens.extensionMax &&
      distance < screens.travelMaxMm
    )) {
      invalidFaces++
      failed.add(f)
    }
  }
  return {
    failed,
    stats: { minReferenceAreaRatio, peak, travelMaxMm, invalidFaces },
    openingGradient,
  }
}

function segment(
  b: Block,
  g: Float64Array,
  ref: Vector3[],
  frame: Vector3[],
  body: Surface,
  start: Surface,
  end: Vector3[],
  opened: boolean,
) {
  const conflicts: Conflict[] = []
  const {
    self,
    body: contact,
    failed,
  } = sweep(start, end, body, opened ? b.weld : undefined, (i, j, self) =>
    conflicts.push({ i, j, self }),
  )
  const { failed: invalid, stats } = intervalShape(b, g, ref, frame, start, end, opened)
  invalid.forEach((f) => failed.add(f))
  const report = { self, body: contact, ...stats, passed: failed.size === 0 }
  return { report, failed, conflicts }
}

type Separator = { a: number; b: number; normal: Vector3; bound: number; fixed: boolean }

// This only proposes a waypoint. Both complete sweeps still have to pass
// the independent separation, orientation and stretch tests below.
function separate(planes: Separator[], mid: Vector3[], body: Surface) {
  const q = new Vector3()
  // Sparse, well separated contacts usually settle in one sweep.
  const simple = () => {
    let largest = 0
    for (const { a, b, normal, bound, fixed } of planes) {
      const other = fixed ? body.points[b] : mid[b]
      const deficit = bound - q.subVectors(mid[a], other).dot(normal)
      if (deficit <= 0) continue
      largest = Math.max(largest, deficit)
      mid[a].addScaledVector(normal, fixed ? deficit : deficit * 0.5)
      if (!fixed) other.addScaledVector(normal, -deficit * 0.5)
    }
    return largest
  }
  let pass = 0
  while (pass < 8 && simple() > 1e-10) pass++
  if (pass === 8) {
    // An edge can have to lie in one separator while clearing the next
    // one at a very shallow angle. Alternating those individual planes
    // converges slowly. Solve all bounds on each relative vector together.
    const groups = new Map<string, { x: Vector3; y: Vector3; fixed: boolean; bounds: Plane[] }>()
    for (const { a, b, normal, bound, fixed } of planes) {
      const flip = !fixed && b < a
      const l = flip ? b : a,
        r = flip ? a : b
      const key = (fixed ? 'b' : 's') + l + ',' + r
      let pair = groups.get(key)
      if (!pair) {
        pair = { x: mid[l], y: fixed ? body.points[r] : mid[r], fixed, bounds: [] }
        groups.set(key, pair)
      }
      pair.bounds.push({ n: flip ? normal.clone().negate() : normal, d: bound })
    }
    for (; pass < 192; pass++) {
      let largest = 0
      for (const { x, y, fixed, bounds } of groups.values()) {
        q.subVectors(x, y)
        if (bounds.every(({ n, d }) => n.dot(q) >= d - 1e-11)) continue
        const solution = nearestFeasible(q, bounds, 1e-11)
        if (!solution) return false
        const step = solution.sub(q)
        largest = Math.max(largest, step.length())
        x.addScaledVector(step, fixed ? 1 : 0.5)
        if (!fixed) y.addScaledVector(step, -0.5)
      }
      if (largest < 1e-10) break
    }
  }
  return true
}

// Keep a separating plane of the open state until the intended shared
// feature is formed. Project only proposed waypoint nodes. No changes to
// seam pairing, rest shapes or either measured equilibrium are allowed.
function projectedJoin(
  b: Block,
  open: Surface,
  seed: Vector3[],
  body: Surface,
  conflicts: Conflict[],
) {
  const mid = seed.map((p) => p.clone())
  const planes: Separator[] = []
  for (const { i, j, self } of conflicts) {
    const other = self ? open : body
    const common = new Set<number>()
    const rows: { a: number; b: number; diff: Vector3 }[] = []
    for (let h = 0; h < 3; h++)
      for (let k = 0; k < 3; k++) {
        const u = open.indices[3 * i + h],
          v = other.indices[3 * j + k]
        const a = b.weld[u],
          c = self ? b.weld[v] : v
        if (self && a === c) common.add(a)
        if (self && u === v) continue
        rows.push({ a, b: c, diff: open.points[u].clone().sub(other.points[v]) })
      }
    const n = nearestFeasible(
      new Vector3(),
      rows.map((r) => ({ n: r.diff.clone().normalize(), d: 1 })),
      1e-9,
    )
    if (!n) continue
    n.normalize()
    for (const { a, b: c, diff } of rows) {
      if (self && a === c) continue
      const bound = common.has(a) && common.has(c) ? 0 : 0.2 * n.dot(diff)
      planes.push({ a, b: c, normal: n, bound, fixed: !self })
    }
  }
  if (!separate(planes, mid, body)) return
  const shift = mid.reduce((max, p, i) => Math.max(max, p.distanceTo(seed[i])), 0)
  return shift > 1e-10 ? { mid, shift } : undefined
}

// A feasible geometric route between exported states. These segments are
// not solver iterates and do not establish physical threading or donning.
export function proveClosure(
  b: Block,
  paper: Float64Array,
  normals: Vector3[],
  placed: Vector3[],
  body: Surface,
  open: Surface,
  closed: Surface,
): Closure {
  const g = basis(paper, b.triangles),
    ref = placed.map(f32),
    frame = normals.map(f32)
  const check = (a: Surface, v: Vector3[]) => segment(b, g, ref, frame, body, a, v, a === open)
  const { report: direct, failed, conflicts } = check(open, closed.points)
  if (direct.passed)
    return {
      report: { passed: true, kind: 'direct', direct, widthMm: null, segments: [direct] },
      waypoint: null,
    }
  const via = (
    mid: Vector3[],
    widthMm: number | null,
    localShiftMm?: number,
  ): Closure | undefined => {
    const a = check(open, mid)
    if (!a.report.passed) {
      // A delay can clear some conflicts while the remaining pair
      // still needs a separating plane. Only adjust nodes incident on
      // the unresolved pairs of this particular intermediate state.
      if (
        widthMm !== null &&
        localShiftMm === undefined &&
        a.conflicts.length &&
        !a.report.invalidFaces
      ) {
        const move = projectedJoin(b, open, mid, body, a.conflicts)
        if (move) return via(move.mid, widthMm, move.shift)
      }
      return
    }
    const v = check(new Surface(mid, b.sewn), closed.points)
    if (!v.report.passed) return
    const waypoint = new Float64Array(3 * mid.length)
    mid.forEach((p, i) => p.toArray(waypoint, i * 3))
    return {
      report: {
        passed: true,
        kind: 'staged',
        direct,
        widthMm,
        localShiftMm,
        segments: [a.report, v.report],
      },
      waypoint,
    }
  }
  const projected = projectedJoin(b, open, closed.points, body, conflicts)
  if (projected) {
    const route = via(projected.mid, null, projected.shift)
    if (route) return route
  }
  const widths = [28, 60, 12, 100]
  const d = neighbourhood(closed, failed, Math.max(...widths))
  const z = merge(b, open.points)
  for (const widthMm of widths) {
    // Close the difficult lips first. Blend into the final state away
    // from the unresolved pairs, then move the connected sheet as one.
    const seed = delay(z, closed.points, d, widthMm)
    const mid = limitWaypoint(g, b.sewn, seed)
    const route = via(mid, widthMm)
    if (route) {
      if (seed !== mid)
        route.report.waypointAdjustmentMm = mid.reduce(
          (m, p, i) => Math.max(m, p.distanceTo(seed[i])),
          0,
        )
      return route
    }
  }
  return {
    report: { passed: false, kind: 'unresolved', direct, widthMm: null, segments: [] },
    waypoint: null,
  }
}
