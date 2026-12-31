import type { V3 } from './mesh.ts'
import { clearance, openingRatio, type Opening } from './openings.ts'

// An oriented hinge stays on the same side of a narrow crease only while its
// signed opening stays positive. A change in triangle area or even in its
// normal alone is insufficient to detect two flaps passing through each other.
type Hinge = { ids: number[]; sine: number }
const dot = (a: number[], b: number[]) => a.reduce((d, x, i) => d + x * b[i], 0)
function cross(a: number[], b: number[]) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
function opening(points: V3[], ids: number[]) {
  const [a, b, c, d] = ids.map((i) => points[i])
  const diff = (p: V3) => p.map((v, i) => v - a[i])
  const u = diff(b),
    v = cross(u, diff(c)),
    w = cross(u, diff(d))
  const scale = Math.sqrt(dot(v, v) * dot(w, w))
  if (!(scale > 0)) throw Error('人体表面出现退化面，请复核量体数据')
  return { cos: dot(v, w) / scale, sin: dot(u, cross(v, w)) / (Math.sqrt(dot(u, u)) * scale) }
}

export function creases(points: V3[], faces: Uint16Array) {
  const previous = new Map<number, number>(),
    result: Hinge[] = []
  for (let i = 0; i < faces.length; i += 3) {
    for (let j = 0; j < 3; j++) {
      const a = faces[i + j],
        b = faces[i + ((j + 1) % 3)],
        c = faces[i + ((j + 2) % 3)]
      const reverse = b * 65536 + a
      const d = previous.get(reverse)
      if (d === undefined) {
        previous.set(a * 65536 + b, c)
        continue
      }
      previous.delete(reverse)
      const ids = [a, b, c, d]
      const { cos, sin } = opening(points, ids)
      if (cos > 0.5) result.push({ ids, sine: sin })
    }
  }
  return result
}

// Unwrap the near-closed side only. A hinge that has opened beyond 90°
// must not be attracted back to the acute angle of the reference mesh.
function widths(points: V3[], hinges: Hinge[]) {
  return hinges.map(({ ids, sine }) => {
    const { cos, sin } = opening(points, ids)
    return cos <= 0 ? 1 : sin * Math.sign(sine)
  })
}

function cholesky(A: number[][]) {
  const n = A.length
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      for (let k = 0; k < j; k++) A[i][j] -= A[i][k] * A[j][k]
      A[i][j] = i === j ? Math.sqrt(A[i][j]) : A[i][j] / A[j][j]
    }
  return (row: number[]) => {
    const v = row.slice()
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < i; j++) v[i] -= A[i][j] * v[j]
      v[i] /= A[i][i]
    }
    for (let i = n - 1; i >= 0; i--) {
      for (let j = i + 1; j < n; j++) v[i] -= A[j][i] * v[j]
      v[i] /= A[i][i]
    }
    return v
  }
}

export type ModalFit = {
  points: V3[]
  // Derivatives in centimetres for a unit change to the unquantized mode.
  derivatives: Float64Array[]
  tapes: (x: V3[]) => number[]
  interpolate: (p: V3[]) => void
  observed: boolean[]
  target: number[]
}

// A local quadratic program in shape coordinates. Preserve the fitted tape
// lengths and height, penalize movement over the full body and drift of
// unmeasured lengths. The update changes GNM inputs, never mesh vertices.
export function creaseStep(hinges: Hinge[], fit: ModalFit, gaps: Opening[] = []) {
  const measure = (p: V3[]) => [...widths(p, hinges), ...gaps.map((t) => clearance(t, p))]
  const targetOpening = [
    ...hinges.map((t) => 0.35 * Math.abs(t.sine)),
    ...gaps.map((t) => openingRatio.target * t.rest),
  ]
  const { points, derivatives, tapes, observed, target } = fit
  const n = derivatives.length,
    m = derivatives[0].length
  const displaced = points.map((p) => p.slice() as V3)
  const sample = (mode: Float64Array, h: number) => {
    for (let i = 0; i < m; i += 3)
      for (let j = 0; j < 3; j++) displaced[i / 3][j] = points[i / 3][j] + h * mode[i + j]
    fit.interpolate(displaced)
    return [...tapes(displaced), ...measure(displaced)]
  }
  const h = 0.001
  const columns = derivatives.map((mode) => {
    const a = sample(mode, h),
      b = sample(mode, -h)
    return a.map((x, i) => (x - b[i]) / (2 * h))
  })
  const jacobian = columns[0].map((_, i) => columns.map((c) => c[i]))
  const J = jacobian.slice(0, n),
    F = jacobian.slice(n)
  const cost = derivatives.map((a, i) =>
    derivatives.map((b, j) => {
      if (j > i) return 0
      let d = 0
      for (let k = 0; k < m; k++) d += a[k] * b[k]
      return (
        0.051 * Number(i === j) +
        (300 * d) / m +
        0.04 * J.reduce((s, row) => s + row[i] * row[j], 0)
      )
    }),
  )
  const solve = cholesky(cost)
  const unit = Array.from({ length: n }, (_, i) => Number(i === 0))
  const v = Array<number>(n).fill(0)
  const locked: { direction: number[]; denom: number }[] = []
  function project(row: number[]) {
    const p = solve(row)
    for (const { direction, denom } of locked) {
      const amount = dot(row, direction) / denom
      for (let i = 0; i < n; i++) p[i] -= amount * direction[i]
    }
    return { direction: p, denom: dot(p, row) }
  }
  const current = tapes(points)
  J.forEach((row, j) => {
    if (!observed[j] && j !== 0) return
    const constraint = j === 0 ? unit : row
    const p = project(constraint)
    if (p.denom < 1e-10) return
    const diff = (target[j] - current[j] - dot(constraint, v)) / p.denom
    for (let i = 0; i < n; i++) v[i] += diff * p.direction[i]
    locked.push(p)
  })
  const gap = measure(points)
  const directions = F.map(project)
  for (let s = 0; s < 16; s++) {
    let complete = true
    F.forEach((row, j) => {
      const need = targetOpening[j] - gap[j] - dot(row, v)
      if (need <= 1e-6) return
      const { direction, denom } = directions[j]
      if (denom <= 1e-11) return
      complete = false
      for (let i = 0; i < n; i++) v[i] += (need * direction[i]) / denom
    })
    if (complete) break
  }
  return v
}

export function narrowest(points: V3[], hinges: Hinge[]) {
  return widths(points, hinges).reduce(
    (r, x, i) => Math.min(r, x / Math.abs(hinges[i].sine)),
    Infinity,
  )
}
