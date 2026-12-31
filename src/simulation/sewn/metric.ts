import type { Vector3 } from 'three'
import type { GradeConstraint } from './rings.ts'
import type { Block } from './template.ts'
import { checkedLayout } from './placement.ts'
import { rimSpacing } from './spacing.ts'
import { length } from './assemble.ts'

// Material length in mm for strain relief and its inverse sheet solve.
export const reliefMm = 38

export type PointList = Vector3[]
export const numbers = (n: number) => new Float64Array(n)

// Gradients in X and Y-down on the sheet. Store the last two barycentric
// derivatives. The first is minus their sum. det < 0 is the exterior side.
export function basis(p: Float64Array, t: Uint16Array) {
  const g = numbers((t.length / 3) * 5)
  for (let f = 0, k = 0; f < t.length; f += 3, k += 5) {
    const a = t[f] * 2,
      b = t[f + 1] * 2,
      c = t[f + 2] * 2
    const x = p[b] - p[a],
      y = p[b + 1] - p[a + 1],
      u = p[c] - p[a],
      v = p[c + 1] - p[a + 1]
    const det = x * v - y * u
    if (!(det < -1e-8)) throw Error('纸样存在翻面或退化三角形')
    g[k] = v / det
    g[k + 1] = -u / det
    g[k + 2] = -y / det
    g[k + 3] = x / det
    g[k + 4] = -det * 0.5
  }
  return g
}

export function metric(g: Float64Array, t: Uint16Array | Uint32Array, x: PointList) {
  const m = numbers(t.length)
  for (let i = 0, k = 0; i < t.length; i += 3, k += 5) {
    const a = x[t[i]],
      b = x[t[i + 1]],
      c = x[t[i + 2]]
    const e = b.x - a.x,
      h = b.y - a.y,
      l = b.z - a.z,
      u = c.x - a.x,
      v = c.y - a.y,
      w = c.z - a.z
    const bb = e * e + h * h + l * l,
      cc = u * u + v * v + w * w,
      bc = e * u + h * v + l * w
    const a1 = g[k],
      a2 = g[k + 1],
      c1 = g[k + 2],
      c2 = g[k + 3]
    m[i] = bb * a1 * a1 + 2 * bc * a1 * c1 + cc * c1 * c1
    m[i + 1] = bb * a1 * a2 + bc * (c1 * a2 + c2 * a1) + cc * c1 * c2
    m[i + 2] = bb * a2 * a2 + 2 * bc * a2 * c2 + cc * c2 * c2
  }
  return m
}

// Linearized, positive-degree material Laplacian. Repeated solves adjust
// only static 2-D cut coordinates. All membrane integration runs on WebGPU.
export function sheetSystem(
  block: Block,
  p: Float64Array,
  radius: number,
  feed: number,
  rings: GradeConstraint[] = [],
) {
  const { triangles: t, seams } = block
  const n = p.length,
    g = basis(p, t)
  const diag = numbers(n),
    mass = numbers(n),
    edges: number[] = []
  function edge(a: number, b: number, w: number) {
    edges.push(a, b, w)
    diag[a] += w
    diag[a + 1] += w
    diag[b] += w
    diag[b + 1] += w
  }
  for (let i = 0, k = 0; i < t.length; i += 3, k += 5) {
    const a = t[i] * 2,
      b = t[i + 1] * 2,
      c = t[i + 2] * 2
    const j = g[k],
      l = g[k + 1],
      r = g[k + 2],
      z = g[k + 3],
      A = g[k + 4]
    const h = A * (j * r + l * z)
    edge(b, c, -h)
    edge(a, b, A * (j * j + l * l) + h)
    edge(a, c, A * (r * r + z * z) + h)
    for (const v of [a, b, c]) mass[v] += A / (radius * radius * 3)
  }
  for (let i = 0; i < n; i += 2) {
    mass[i + 1] = mass[i]
    diag[i] += mass[i]
    diag[i + 1] = diag[i]
  }
  const targets: number[] = []
  if (feed)
    for (const { points: q } of seams)
      for (let k = 2; k < q.length; k += 2) {
        const a = q[k - 2] * 2,
          b = q[k] * 2,
          c = q[k - 1] * 2,
          d = q[k + 1] * 2
        const u = length(p, q[k - 2], q[k]),
          v = length(p, q[k - 1], q[k + 1])
        const x = (p[b] - p[a]) / u,
          y = (p[b + 1] - p[a + 1]) / u,
          r = (p[d] - p[c]) / v,
          s = (p[d + 1] - p[c + 1]) / v
        targets.push(a, b, c, d, x, y, r, s)
        for (const i of [a, b]) {
          diag[i] += feed * x * x
          diag[i + 1] += feed * y * y
        }
        for (const i of [c, d]) {
          diag[i] += feed * r * r
          diag[i + 1] += feed * s * s
        }
      }
  const A = Float64Array.from(edges),
    R = Float64Array.from(targets)
  const sectionWeight = 22
  const sectionRows = rings.map(({ shape, base, target }) => {
    const ids: number[] = []
    shape.forEach((v, i) => {
      if (Math.abs(v) > 1e-9) {
        ids.push(i)
        diag[i] += sectionWeight * v * v
      }
    })
    return { shape, ids, rhs: (target - base) * sectionWeight }
  })
  function multiply(x: Float64Array, out: Float64Array) {
    for (let j = 0; j < n; j++) out[j] = x[j] * mass[j]
    for (const { shape, ids } of sectionRows) {
      let result = 0
      for (const i of ids) result += shape[i] * x[i]
      for (const i of ids) out[i] += sectionWeight * result * shape[i]
    }
    for (let j = 0; j < A.length; j += 3) {
      const a = A[j],
        b = A[j + 1],
        w = A[j + 2]
      const u = (x[a] - x[b]) * w,
        v = (x[a + 1] - x[b + 1]) * w
      out[a] += u
      out[b] -= u
      out[a + 1] += v
      out[b + 1] -= v
    }
    for (let j = 0; j < R.length; j += 8) {
      const a = R[j],
        b = R[j + 1],
        c = R[j + 2],
        d = R[j + 3]
      const u = R[j + 4],
        v = R[j + 5],
        r = R[j + 6],
        s = R[j + 7]
      const val =
        feed *
        ((x[b] - x[a]) * u +
          (x[b + 1] - x[a + 1]) * v -
          (x[d] - x[c]) * r -
          (x[d + 1] - x[c + 1]) * s)
      out[b] += u * val
      out[a] -= u * val
      out[d] -= r * val
      out[c] += r * val
      out[b + 1] += v * val
      out[a + 1] -= v * val
      out[d + 1] -= s * val
      out[c + 1] += s * val
    }
  }
  function solve(rhs: Float64Array, count: number) {
    const x = numbers(n),
      d = numbers(n),
      r = rhs.slice(),
      z = numbers(n)
    let err = 0
    for (let i = 0; i < n; i++) {
      d[i] = r[i] / diag[i]
      err += d[i] * r[i]
    }
    const stop = err * 1e-13
    for (let step = 0; step < count && err > stop; step++) {
      multiply(d, z)
      let prod = 0
      for (let i = 0; i < n; i++) prod += d[i] * z[i]
      if (!(prod > 0)) throw Error('无法稳定求解纸样放码')
      const alpha = err / prod
      let next = 0
      for (let i = 0; i < n; i++) {
        x[i] += alpha * d[i]
        r[i] -= alpha * z[i]
        next += (r[i] * r[i]) / diag[i]
      }
      for (let i = 0; i < n; i++) d[i] = r[i] / diag[i] + (d[i] * next) / err
      err = next
    }
    return x
  }
  return { g, solve, sectionRows }
}

export function gradeToBody(
  b: Block,
  base: Float64Array,
  before: PointList,
  after: PointList,
  rings: GradeConstraint[],
) {
  const { g, solve, sectionRows } = sheetSystem(b, base, 280, 2, rings)
  const m = metric(g, b.sewn, before),
    q = metric(g, b.sewn, after)
  const rhs = numbers(base.length),
    t = b.triangles
  for (let i = 0, k = 0; i < t.length; i += 3, k += 5) {
    // The symmetric map H satisfying H M H = Q, for positive 2x2 metrics.
    // Regularise the least-resolved direction of a folded finger web.
    const a = m[i] + 0.002,
      c = m[i + 2] + 0.002,
      o = m[i + 1]
    const d = q[i] + 0.002,
      h = q[i + 2] + 0.002,
      e = q[i + 1]
    const det = a * c - o * o,
      r = Math.sqrt(det * (d * h - e * e))
    const w = Math.sqrt(a * d + 2 * o * e + c * h + 2 * r)
    const u = (d + (r * c) / det) / w - 1,
      v = (e - (r * o) / det) / w,
      z = (h + (r * a) / det) / w - 1
    const delta = Math.hypot(u - z, 2 * v)
    const clamp = (x: number) => Math.min(0.5, Math.max(-0.38, x))
    const l = clamp((u + z + delta) * 0.5),
      s = clamp((u + z - delta) * 0.5)
    const f = (l - s) / Math.max(1e-12, delta)
    const xx = (l + s + (u - z) * f) * 0.5,
      yy = (l + s - (u - z) * f) * 0.5,
      xy = v * f
    for (let j = 1; j < 3; j++) {
      const id = 2 * t[i + j],
        at = 2 * t[i],
        p = k + 2 * (j - 1)
      const x = g[k + 4] * (g[p] * xx + g[p + 1] * xy),
        y = g[k + 4] * (g[p] * xy + g[p + 1] * yy)
      rhs[id] += x
      rhs[at] -= x
      rhs[id + 1] += y
      rhs[at + 1] -= y
    }
  }
  for (const row of sectionRows) for (const i of row.ids) rhs[i] += row.rhs * row.shape[i]
  const change = solve(rhs, 480)
  return Float64Array.from(base, (v, i) => v + change[i])
}

// Preserve the ease of each interval when grading or revising. The same
// global tolerance can otherwise erase all the work of balancing a seam on
// the parent, especially along a curved finger or heel. This is a shaping
// objective only. The forward trial still measures each pair independently.
export function gradingEase(b: Pick<Block, 'seams'>, standard: Float64Array) {
  const limits = numbers(b.seams.reduce((n, s) => n + s.points.length / 2 - 1, 0))
  let i = 0
  for (const { points: q } of b.seams) {
    for (let j = 2; j < q.length; j += 2) {
      const x = length(standard, q[j - 2], q[j]),
        y = length(standard, q[j - 1], q[j + 1])
      // Keep a 4% working range. An intentionally longer side may retain
      // its own parent ratio, subject to the former 9.5% relief target.
      limits[i++] = Math.min(1.095, Math.max(1.04, Math.max(x, y) / Math.min(x, y)))
    }
  }
  return limits
}

function adjustFeed(b: Block, p: Float64Array, rhs: Float64Array, limits: Float64Array) {
  let pair = 0
  for (const { points: q } of b.seams)
    for (let j = 2; j < q.length; j += 2) {
      const a = q[j - 2],
        c = q[j - 1],
        d = q[j],
        e = q[j + 1]
      const x = length(p, a, d),
        y = length(p, c, e)
      const diff = Math.max(x, y) - limits[pair++] * Math.min(x, y)
      if (diff <= 0) continue
      function move(u: number, v: number, f: number) {
        for (let k = 0; k < 2; k++) {
          const i = 2 * u + k,
            z = 2 * v + k,
            dx = (p[z] - p[i]) * f
          rhs[z] += dx
          rhs[i] -= dx
        }
      }
      move(a, d, (diff * (x < y ? 0.35 : -0.22)) / x)
      move(c, e, (diff * (x < y ? -0.22 : 0.35)) / y)
    }
}

// Inverse grading only. Increase relaxed length along the principal
// direction of overstretched registered faces. The subsequent independent
// WebGPU trial uses the resulting metric without an extension limiter.
export function relieve(
  b: Block,
  base: Float64Array,
  reference: PointList,
  rings: GradeConstraint[] = [],
  iterations = 80,
  loads: { points: Vector3[]; indices: Uint16Array | Uint32Array }[] = [],
  originalPaper = base,
  updateDarts?: (p: Float64Array, rhs: Float64Array) => void,
) {
  const p = base.slice(),
    t = b.triangles
  const repel = rimSpacing(b, originalPaper, base)
  const ease = gradingEase(b, originalPaper)
  const { g: original, solve } = sheetSystem(b, p, loads.length ? reliefMm : 18, 0)
  // Project every relief step back onto the measured circumferences. The
  // inverse Laplacian spreads a correction over both sides of the section.
  const directions = rings.map((r) => {
    const d = solve(r.shape, 24)
    let denom = 0
    r.shape.forEach((u, i) => {
      if (Math.abs(u) > 1e-9) {
        denom += u * d[i]
      }
    })
    if (!(denom > 0)) throw Error('无法约束截线尺寸')
    return { r, d, denom }
  })
  const targets = loads.map((l) => {
    const strain = metric(original, l.indices, l.points)
    return Float64Array.from({ length: b.faces }, (_, f) => {
      const a = strain[3 * f],
        c = strain[3 * f + 1],
        z = strain[3 * f + 2]
      const h = Math.sqrt((a + z + Math.hypot(a - z, 2 * c)) * 0.5)
      // Larger defects relax back towards the mandrel more strongly.
      // Give them additional material on the next trial.
      return 1.41 - Math.min(0.1, 0.68 * Math.max(0, h - 1.45))
    })
  })
  const rhs = numbers(p.length)
  for (let iter = 0; iter < iterations; iter++) {
    const g = basis(p, t),
      m = metric(g, b.sewn, reference)
    const cases = loads.map((l) => metric(g, l.indices, l.points))
    rhs.fill(0)
    for (let i = 0, k = 0; i < t.length; i += 3, k += 5) {
      let excess = 0,
        angle = 0
      for (let q = -1; q < cases.length; q++) {
        const data = q < 0 ? m : cases[q]
        const a = data[i],
          z = data[i + 2],
          c = data[i + 1]
        const ratio = Math.sqrt((a + z + Math.hypot(a - z, 2 * c)) * 0.5)
        const need = ratio / (q < 0 ? 1.435 : targets[q][i / 3]) - 1
        if (need > excess) {
          excess = need
          angle = Math.atan2(2 * c, a - z) * 0.5
        }
      }
      if (!excess) continue
      const u = Math.cos(angle),
        v = Math.sin(angle)
      const w = original[k + 4] * Math.min(0.3, excess)
      for (let j = 1; j < 3; j++) {
        const ix = 2 * t[i + j],
          first = 2 * t[i],
          gg = k + 2 * (j - 1)
        const d = w * (g[gg] * u + g[gg + 1] * v)
        rhs[ix] += u * d
        rhs[ix + 1] += v * d
        rhs[first] -= u * d
        rhs[first + 1] -= v * d
      }
    }
    adjustFeed(b, p, rhs, ease)
    repel(p, rhs)
    updateDarts?.(p, rhs)
    const step = solve(rhs, 9)
    for (let i = 0; i < p.length; i++) p[i] += 0.54 * (step[i] - 0.0006 * (p[i] - base[i]))
    // The tangent is a good search direction, not a length measurement.
    // Re-integrate the polyline after every update, including changes
    // caused by projecting the other sections.
    for (const { r, d, denom } of directions) {
      const diff = r.target - r.sample(p)
      if (Math.abs(diff) < 1e-5) continue
      const factor = diff / denom
      for (let i = 0; i < p.length; i++) p[i] += factor * d[i]
    }
  }
  basis(p, t)
  // Resolve crossed panel boundaries at the source so a preflight view
  // uses exactly the layout dispatched to the subsequent physical solve.
  return checkedLayout(b, p, originalPaper).paper
}
