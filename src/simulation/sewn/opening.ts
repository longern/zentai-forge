import { Vector3 } from 'three'
import { merge } from './assemble.ts'
import { basis } from './metric.ts'
import { f32, intervalShape, minimumQuadratic } from './path.ts'
import { nearestFeasible } from './projection.ts'
import { sweep } from './sweep.ts'
import type { Surface } from './surface.ts'
import type { Block } from './template.ts'

// Construct a separate kinematic witness in reverse from the equilibrated
// seam lips. The initial guess passed to the static solver is not admissible
// evidence for this step. Interior nodes stay fixed throughout this segment.
function directions(b: Block, open: Surface, frame: Vector3[]) {
  const { points: x, indices: t } = open
  const { weld: w } = b
  const h = frame.map((v) => v.clone().normalize())
  const count = new Uint16Array(b.sewnNodes)
  w.forEach((j) => count[j]++)
  // Unit inward co-normals of oriented paper edges in the current pose.
  const oriented = new Set<number>()
  const add = (i: number, j: number) => oriented.add(i * 65536 + j)
  for (let k = 0; k < t.length; k += 3) {
    add(t[k], t[k + 1])
    add(t[k + 1], t[k + 2])
    add(t[k + 2], t[k])
  }
  const fresh = x.map(() => new Vector3())
  for (const key of oriented) {
    const a = key >>> 16,
      c = key & 65535
    if (oriented.has(c * 65536 + a)) continue
    const edge = x[c].clone().sub(x[a]).normalize()
    for (const i of [a, c]) fresh[i].add(new Vector3().crossVectors(h[w[i]], edge))
  }
  const mean = merge(b, fresh),
    centre = merge(b, x)
  const size = new Float64Array(count.length)
  fresh.forEach((q, i) => {
    const j = w[i]
    if (count[j] < 2) {
      q.set(0, 0, 0)
      return
    }
    q.sub(mean[j])
    if (q.lengthSq() < 1e-10) {
      q.subVectors(x[i], centre[j])
      q.addScaledVector(h[j], -q.dot(h[j]))
    }
    size[j] = Math.max(size[j], q.length())
  })
  // The scale and lift are proposals only. Reduce locally wherever
  // extension, orientation, registration radius or collision tests fail.
  const step = fresh.map((v, i) => {
    const j = w[i]
    return size[j] > 1e-8 ? v.multiplyScalar(2.5 / size[j]).addScaledVector(h[j], 0.6) : v
  })
  return { step, count }
}

type Row = { a: number; b: number; n: Vector3; bound: number }
function separators(
  open: Surface,
  body: Surface,
  i: number,
  j: number,
  self: boolean,
  active: Uint8Array,
) {
  const other = self ? open : body
  const raw: { a: number; b: number; v: Vector3 }[] = []
  let shared = 0
  for (let p = 0; p < 3; p++)
    for (let q = 0; q < 3; q++) {
      const a = open.indices[3 * i + p],
        b = other.indices[3 * j + q]
      if (self && a === b) {
        shared++
        continue
      }
      const v = open.points[a].clone().sub(other.points[b])
      raw.push({ a: active[a] ? a : -1, b: self && active[b] ? b : -1, v })
    }
  if (shared > 1) return []
  const r = nearestFeasible(
    new Vector3(),
    raw.map(({ v }) => ({ n: v.clone().normalize(), d: 1 })),
    1e-9,
  )
  if (!r) return []
  const n = r.normalize()
  if (raw.some(({ v }) => n.dot(v) <= 1e-10 * v.length())) return []
  return raw
    .filter(({ a, b }) => a !== -1 || b !== -1)
    .map(({ a, b, v }) => ({ a, b, n, bound: -0.9 * n.dot(v) }))
}

function links(b: Block, x: Vector3[]) {
  const pairs: { a: number; b: number; dir: Vector3; gap: Vector3 }[] = []
  const edges: { a: number; b: number; c: number; d: number; left: Vector3; right: Vector3 }[] = []
  for (const { points: t } of b.seams) {
    for (let i = 0; i < t.length; i += 2) {
      const a = t[i],
        k = t[i + 1]
      const v = x[a].clone().sub(x[k])
      if (a !== k) pairs.push({ a, b: k, dir: v.clone().normalize(), gap: v })
      if (i) {
        const c = t[i - 2],
          d = t[i - 1]
        edges.push({ a: c, b: d, c: a, d: k, left: x[c].clone().sub(x[d]), right: v })
      }
    }
  }
  return { pairs, edges }
}

type Links = ReturnType<typeof links>
function gapStats({ pairs, edges }: Links, x: Vector3[], u: Vector3[]) {
  const gaps: number[] = []
  let minGainMm = Infinity,
    minDirectionalMm = Infinity
  const step = u.map((p, i) => p.clone().sub(x[i]))
  const tmp = new Vector3()
  for (const { a, b, gap, dir } of pairs) {
    const size = u[a].distanceTo(u[b])
    gaps.push(size)
    minGainMm = Math.min(minGainMm, size - gap.length())
    minDirectionalMm = Math.min(minDirectionalMm, tmp.subVectors(step[a], step[b]).dot(dir))
  }
  let reversingIntervals = 0,
    worstDot = 0
  const v = new Vector3()
  for (const { a, b, c, d, left, right } of edges) {
    tmp.subVectors(step[a], step[b])
    v.subVectors(step[c], step[d])
    const dot = minimumQuadratic(tmp.dot(left), 0.5 * (tmp.dot(right) + v.dot(left)), v.dot(right))
    if (dot < -1e-9) reversingIntervals++
    worstDot = Math.min(dot, worstDot)
  }
  gaps.sort((a, b) => a - b)
  return {
    stations: gaps.length,
    minMm: gaps[0],
    medianMm: gaps[(gaps.length - 1) >> 1],
    overOneMm: gaps.filter((s) => s > 1).length,
    maxMm: gaps.at(-1)!,
    minGainMm,
    minDirectionalMm,
    reversingIntervals,
    worstDotMm2: worstDot,
  }
}

// Repeated projections only propose a movement. Acceptance still uses
// the whole swept triangles, analytical strains and actual end positions.
function propose(d: Vector3[], rows: Row[], points: Links) {
  const dx = new Vector3(),
    dy = new Vector3(),
    q = new Vector3()
  // A gap vector may pass close to zero inside an edge even when
  // both endpoints open cleanly. Give these nearly opposed directions
  // time to converge. Always recheck the continuous minimum below.
  for (let k = 0; k < 1024; k++) {
    let worst = 0
    for (const { a, b, dir } of points.pairs) {
      const margin = dx.subVectors(d[a], d[b]).dot(dir)
      if (margin >= 0.01) continue
      const amount = (0.01 - margin) * 0.5
      d[a].addScaledVector(dir, amount)
      d[b].addScaledVector(dir, -amount)
      worst = Math.max(worst, amount)
    }
    // On a complete pair of edges, monotone closure requires
    // g(s) · d(s) >= 0 for every s. Both vectors are affine in s.
    // Add the most violated linear constraint from the quadratic
    // minimum. The small positive target is relative to the actual gap.
    for (const { a, b, c, d: k, left, right } of points.edges) {
      dx.subVectors(d[a], d[b]).addScaledVector(left, -0.001)
      dy.subVectors(d[c], d[k]).addScaledVector(right, -0.001)
      const l = dx.dot(left),
        r = dy.dot(right),
        m = 0.5 * (dx.dot(right) + dy.dot(left))
      if (m >= 0 || m >= -Math.sqrt(Math.max(0, l * r))) continue
      const den = l - 2 * m + r
      if (!(den > 0 && l > m && r > m)) continue
      const t = (l - m) / den,
        u = 1 - t
      q.lerpVectors(left, right, t)
      const s = q.lengthSq()
      if (s < 1e-20) continue
      const correction = -q.dot(dx.lerp(dy, t)) / s
      if (correction <= 0) continue
      const gain = (0.5 * correction) / ((a === b ? 0 : u * u) + (c === k ? 0 : t * t))
      if (a !== b) {
        d[a].addScaledVector(q, u * gain)
        d[b].addScaledVector(q, -u * gain)
      }
      if (c !== k) {
        d[c].addScaledVector(q, t * gain)
        d[k].addScaledVector(q, -t * gain)
      }
      worst = Math.max(worst, Math.sqrt(s) * correction)
    }
    for (const { a, b, n, bound } of rows) {
      const need = bound - (a >= 0 ? n.dot(d[a]) : 0) + (b >= 0 ? n.dot(d[b]) : 0)
      if (need <= 0) continue
      const adj = a >= 0 && b >= 0 ? 0.5 * need : need
      if (a >= 0) d[a].addScaledVector(n, adj)
      if (b >= 0) d[b].addScaledVector(n, -adj)
      worst = Math.max(worst, need)
    }
    if (worst < 1e-10) break
  }
  return d
}

export function proveOpening(
  b: Block,
  paper: Float64Array,
  normals: Vector3[],
  placed: Vector3[],
  body: Surface,
  open: Surface,
) {
  const frame = normals.map(f32),
    ref = placed.map(f32),
    g = basis(paper, b.triangles)
  const { step, count } = directions(b, open, frame)
  const active = Uint8Array.from(b.weld, (i) => Number(count[i] > 1))
  const points = links(b, open.points)
  const scale = new Float64Array(b.sewnNodes).fill(1)
  const rows: Row[] = [],
    known = new Set<string>()
  const reduce = (faces: Set<number>, factor: number) => {
    const ids = new Set<number>()
    faces.forEach((f) => {
      for (let j = 0; j < 3; j++) ids.add(b.sewn[3 * f + j])
    })
    ids.forEach((i) => {
      scale[i] *= factor
    })
  }
  const positions = () => {
    const d = step.map((v, i) => v.clone().multiplyScalar(scale[b.weld[i]]))
    propose(d, rows, points)
    return d.map((v, i) => v.add(open.points[i]))
  }
  for (let pass = 0; pass < 12; pass++) {
    let candidate = positions()
    let shape = intervalShape(b, g, ref, frame, open, candidate, true, true)
    for (let it = 0; shape.failed.size && it < 32; it++) {
      reduce(shape.failed, 0.65)
      candidate = positions()
      shape = intervalShape(b, g, ref, frame, open, candidate, true, true)
    }
    if (shape.failed.size) return null
    const n = rows.length
    const add = (a: number, c: number, self: boolean) => {
      const key = (self ? 's' : 'b') + a + ',' + c
      if (known.has(key)) return
      known.add(key)
      rows.push(...separators(open, body, a, c, self, active))
    }
    // Time reversal does not affect separation. This direction lets the
    // search reuse the BVH of the saved independent-lip equilibrium.
    const { self, body: contact, failed } = sweep(open, candidate, body, undefined, add)
    if (failed.size) {
      if (rows.length === n) reduce(failed, 0.33)
      continue
    }
    const gaps = gapStats(points, open.points, candidate)
    if (!(
      gaps.minGainMm > 0 &&
      gaps.minDirectionalMm > 0 &&
      gaps.medianMm >= 1 &&
      !gaps.reversingIntervals
    ))
      return null
    const parted = new Float64Array(3 * candidate.length)
    candidate.forEach((v, i) => v.toArray(parted, 3 * i))
    return {
      parted,
      report: {
        passed: true,
        self,
        body: contact,
        ...shape.stats,
        openingGradient: shape.openingGradient,
        gaps,
      },
    }
  }
  return null
}
