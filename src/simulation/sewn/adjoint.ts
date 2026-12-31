import { Vector3 } from 'three'
import type { Block } from './template.ts'
import { fabrics, type Fabric } from '../stitch.ts'
import { length } from './assemble.ts'
import { numbers, reliefMm, sheetSystem, type PointList } from './metric.ts'
import { seamRecovery, stretchLoss } from './relief.ts'

// Paper design derivative only. The WebGPU forward solve never sees this
// tangent approximation, a desired pressure or a limit on principal stretch.
// F has two rows in the sheet's right/down coordinates, each a 3D vector.
export function tangent(F: Float64Array, n: Vector3, fabric: Fabric) {
  const [kx, ky] = fabrics[fabric]
  const P = numbers(6),
    H = numbers(36)
  const column = numbers(6)
  function rankOne(k: number) {
    for (let j = 0; j < 6; j++)
      for (let i = 0; i < 6; i++) H[6 * j + i] += k * column[j] * column[i]
  }
  function fibre(x: number, y: number, stiffness: number) {
    let d2 = 0
    for (let i = 0; i < 3; i++) {
      const d = x * F[i] + y * F[3 + i]
      d2 += d * d
      column[i] = x * d
      column[3 + i] = y * d
    }
    const L = Math.sqrt(Math.max(1e-8, d2))
    const k = (L >= 1 ? 1 : 0.035) * stiffness
    const f = k * (1 - 1 / L)
    for (let j = 0; j < 6; j++) P[j] += f * column[j]
    // Keep the tensile geometric tangent. Remove negative curvature
    // under compression so that conjugate gradients remain applicable.
    rankOne(k / (L * L * L))
    for (let i = 0; i < 3; i++) {
      const a = 7 * i,
        c = Math.max(0, f)
      H[a] += x * x * c
      H[a + 3] += x * y * c
      H[a + 18] += x * y * c
      H[a + 21] += y * y * c
    }
  }
  fibre(1, 0, kx)
  fibre(0, 1, ky)
  const r = Math.SQRT1_2
  for (const sign of [-1, 1]) fibre(r, sign * r, Math.min(kx, ky) * 0.08)
  const u = new Vector3().fromArray(F),
    v = new Vector3().fromArray(F, 3)
  const shear = (25 * ky) / 290
  v.toArray(column)
  u.toArray(column, 3)
  const stress = shear * u.dot(v)
  for (let j = 0; j < 6; j++) P[j] += stress * column[j]
  rankOne(shear)
  const normal = n.clone().normalize()
  const area = new Vector3().crossVectors(v, u).dot(normal)
  if (area < 0.28) {
    new Vector3().crossVectors(normal, v).toArray(column)
    u.cross(normal).toArray(column, 3)
    for (let j = 0; j < 6; j++) P[j] += 750 * (area - 0.28) * column[j]
    rankOne(750)
  }
  for (let j = 0; j < 6; j++) H[7 * j] += 0.025
  return { P, H }
}

const dot = (a: Float64Array, b: Float64Array) => {
  let v = 0
  for (let i = 0; i < a.length; i++) v += a[i] * b[i]
  return v
}

// Solve the transpose of the local force-equilibrium linearization.
// Storing just the two independent edge differences per face avoids a
// dense 3N by 3N system. Body contact is unilateral in the forward solve.
function sensitivity(
  b: Block,
  g: Float64Array,
  chart: Float64Array,
  strain: Float64Array,
  normals: PointList,
  shift: PointList,
  mass: Float64Array,
  rhs: Float64Array,
) {
  const t = b.sewn,
    n = mass.length
  const diag = numbers(n * 3),
    support = numbers(n * 9)
  const block = numbers(b.faces * 36)
  for (let i = 0; i < n; i++) {
    const v = shift[i],
      dir = normals[i].toArray()
    const active = v.dot(normals[i]) < 0.2 ? 60 : 0
    const scale = mass[i] * Math.max(0, 1 - 9 / Math.max(1e-5, v.length()))
    rhs[3 * i] += v.x * scale
    rhs[3 * i + 1] += v.y * scale
    rhs[3 * i + 2] += v.z * scale
    for (let j = 0; j < 3; j++)
      for (let k = 0; k < 3; k++) {
        const c = mass[i] * (active * dir[j] * dir[k] + (j === k ? 0.01 : 0))
        support[9 * i + 3 * j + k] = c
        if (j === k) diag[3 * i + j] = c
      }
  }
  for (let f = 0; f < b.faces; f++) {
    const at = f * 5,
      o = f * 36,
      w = g[at + 4]
    for (let j = 0; j < 2; j++)
      for (let k = 0; k < 2; k++) {
        const u = g[at + 2 * j],
          v = g[at + 2 * j + 1],
          h = g[at + 2 * k],
          r = g[at + 2 * k + 1]
        for (let i = 0; i < 3; i++)
          for (let z = 0; z < 3; z++) {
            const p = o + 6 * i + z
            const a =
              w *
              (u * (h * chart[p] + r * chart[p + 3]) + v * (h * chart[p + 18] + r * chart[p + 21]))
            block[p + 18 * j + 3 * k] = a
            if (i !== z) continue
            diag[3 * t[3 * f] + i] += a
            if (j === k) diag[3 * t[3 * f + 1 + j] + i] += a
          }
      }
  }
  const tmp = numbers(6)
  function multiply(q: Float64Array, out: Float64Array) {
    for (let i = 0; i < n * 3; i += 3)
      for (let j = i; j < i + 3; j++)
        out[j] =
          support[3 * j] * q[i] + support[3 * j + 1] * q[i + 1] + support[3 * j + 2] * q[i + 2]
    for (let k = 0, o = 0; k < t.length; k += 3, o += 36) {
      const a = 3 * t[k],
        d = 3 * t[k + 1],
        e = 3 * t[k + 2]
      for (let i = 0; i < 3; i++) {
        tmp[i] = q[d + i] - q[a + i]
        tmp[i + 3] = q[e + i] - q[a + i]
      }
      for (let i = 0; i < 6; i++) {
        const j = o + 6 * i
        const s =
          block[j] * tmp[0] +
          block[j + 1] * tmp[1] +
          block[j + 2] * tmp[2] +
          block[j + 3] * tmp[3] +
          block[j + 4] * tmp[4] +
          block[j + 5] * tmp[5]
        out[(i < 3 ? d : e) + (i % 3)] += s
        out[a + (i % 3)] -= s
      }
    }
  }
  const q = rhs.slice(),
    y = numbers(rhs.length),
    work = y.slice()
  let residual = 0
  for (let i = 0; i < q.length; i++) {
    q[i] /= diag[i]
    residual += q[i] * rhs[i]
  }
  const stop = residual * 1e-10
  for (let iter = 0; iter < 128 && residual > stop; iter++) {
    multiply(q, work)
    const denom = dot(q, work)
    if (!(denom > 0)) throw Error('纸样调整方向无效')
    const h = residual / denom
    let next = 0
    for (let i = 0; i < q.length; i++) {
      y[i] += h * q[i]
      rhs[i] -= h * work[i]
      next += (rhs[i] * rhs[i]) / diag[i]
    }
    for (let i = 0; i < q.length; i++) q[i] = rhs[i] / diag[i] + (next / residual) * q[i]
    residual = next
  }
  strain.fill(0)
  for (let i = 0, j = 0, k = 0; i < t.length; i += 3, j += 5, k += 6) {
    for (let h = 0; h < 3; h++) {
      const a = y[3 * t[i] + h],
        d = y[3 * t[i + 1] + h] - a,
        e = y[3 * t[i + 2] + h] - a
      strain[k + h] = g[j] * d + g[j + 2] * e
      strain[k + h + 3] = g[j + 1] * d + g[j + 3] * e
    }
  }
}

export function paperCorrection(
  b: Block,
  paper: Float64Array,
  reference: PointList,
  normals: PointList,
  settled: PointList,
  fabric: Fabric,
  iteration: number,
) {
  const { g, solve } = sheetSystem(b, paper, 64, 0)
  const t = b.sewn
  const shift = settled.map((p, i) => p.clone().sub(reference[i]))
  const mass = numbers(b.sewnNodes),
    traction = numbers(6 * b.faces),
    H = numbers(36 * b.faces)
  const F = numbers(6 * b.faces),
    G = F.slice(),
    h = numbers(6)
  const transport = numbers(paper.length)
  // Both paths matter: changing the sheet changes F directly, and also
  // changes the equilibrium. The latter contributes to the adjoint RHS.
  const gradient = numbers(3 * b.sewnNodes)
  const penalties: Array<ReturnType<typeof stretchLoss>> = []
  for (let f = 0, k = 0; f < b.faces; f++, k += 5) {
    const a = t[3 * f],
      d = t[3 * f + 1],
      e = t[3 * f + 2]
    const n = normals[a].clone().add(normals[d]).add(normals[e])
    const u = settled[d].clone().sub(settled[a])
    const v = settled[e].clone().sub(settled[a])
    const x = u
      .clone()
      .multiplyScalar(g[k])
      .addScaledVector(v, g[k + 2])
    const y = u.multiplyScalar(g[k + 1]).addScaledVector(v, g[k + 3])
    x.toArray(h)
    y.toArray(h, 3)
    F.set(h, 6 * f)
    const penalty = stretchLoss(h, reliefMm)
    penalties.push(penalty)
    if (penalty) {
      const P = penalty.derivative
      for (let j = 0; j < 2; j++) {
        const index = t[3 * f + j + 1]
        for (let q = 0; q < 3; q++) {
          const value = g[k + 4] * (P[q] * g[k + 2 * j] + P[3 + q] * g[k + 2 * j + 1])
          gradient[3 * index + q] += value
          gradient[3 * a + q] -= value
        }
      }
    }
    const mat = tangent(h, n, fabric)
    traction.set(mat.P, 6 * f)
    H.set(mat.H, 36 * f)
    // A damped pseudoinverse transports the tangential part of the
    // residual onto each material chart, without crossing the seam.
    const xx = x.lengthSq() + 0.03,
      xy = x.dot(y),
      yy = y.lengthSq() + 0.03
    for (let j = 3 * f; j < 3 * f + 3; j++) {
      const wt = g[k + 4] / 3,
        v = shift[t[j]]
      mass[t[j]] += wt
      const gain =
        (wt * Math.max(0, 1 - 5 / Math.max(v.length(), 1e-6))) / ((xx * yy - xy * xy) * 19 * 19)
      const i = 2 * b.triangles[j],
        u = x.dot(v),
        w = y.dot(v)
      transport[i] -= gain * (yy * u - xy * w)
      transport[i + 1] -= gain * (xx * w - xy * u)
    }
  }
  sensitivity(b, g, H, G, normals, shift, mass, gradient)
  const rhs = numbers(paper.length),
    stress = numbers(4)
  for (let f = 0, k = 0; f < b.faces; f++, k += 5) {
    const i = 6 * f
    const penalty = penalties[f]
    // Minus the area derivative of the direct loss. The derivative
    // through the inverse chart basis is accumulated below.
    let trace = -(penalty?.value ?? 0)
    for (let a = 0; a < 6; a++) {
      let hg = 0
      for (let c = 0; c < 6; c++) hg += H[6 * (i + a) + c] * G[i + c]
      h[a] = hg
      trace += traction[i + a] * G[i + a]
    }
    // Differentiate the face area, test-function gradients and stress
    // with respect to the relaxed 2-D chart.
    for (let a = 0; a < 2; a++)
      for (let c = 0; c < 2; c++) {
        let val = a === c ? trace : 0
        for (let j = 0; j < 3; j++) {
          const u = i + 3 * a + j,
            v = i + 3 * c + j
          val -= traction[u] * G[v] + h[3 * a + j] * F[v]
          if (penalty) val += penalty.derivative[3 * a + j] * F[v]
        }
        stress[2 * a + c] = val * g[k + 4]
      }
    for (let j = 1; j < 3; j++) {
      const a = 2 * b.triangles[3 * f],
        v = 2 * b.triangles[3 * f + j],
        z = k + 2 * (j - 1)
      for (let c = 0; c < 2; c++) {
        const val = g[z] * stress[c] + g[z + 1] * stress[c + 2]
        rhs[v + c] += val
        rhs[a + c] -= val
      }
    }
  }
  const delta = solve(rhs, 160)
  const tangentStep = sheetSystem(b, paper, 19, 0).solve(transport, 65)
  let max = 0
  for (let i = 0; i < paper.length; i += 2) max = Math.max(max, Math.hypot(delta[i], delta[i + 1]))
  const gain = 4 / ((1 + 0.45 * iteration) * Math.max(1e-6, max))
  const relief = seamRecovery(b, paper, settled, undefined, reference)
  return Float64Array.from(delta, (v, i) => v * gain + 0.31 * tangentStep[i] + 2.7 * relief[i])
}

// A shared tip is the fixed end of a same-piece return. If the return
// closes like a dart, excess opening concentrates curvature at that tip.
// A straight fold has nearly opposite tangents and needs a different model.
export function dartCorrection(
  b: Block,
  standard: Float64Array,
  paper: Float64Array,
  reference: PointList,
  settled: PointList,
) {
  const rows: { a: number; d: number; goal: number; stiffness: number }[] = []
  for (const { points: q } of b.seams)
    for (const step of [2, -2]) {
      const start = step > 0 ? 0 : q.length - 2
      if (q[start] !== q[start + 1] || q.length < 6) continue
      const v = q[start]
      const arm =
        (length(standard, v, q[start + step]) + length(standard, v, q[start + step + 1])) / 2
      if (length(standard, q[start + step], q[start + step + 1]) > 1.65 * arm) continue
      const pivot = reference[b.weld[v]]
      let travel = 0
      for (let i = 0; i < reference.length; i++)
        if (pivot.distanceToSquared(reference[i]) < 36 * 36)
          travel = Math.max(travel, reference[i].distanceTo(settled[i]))
      const gain = Math.max(0, Math.min(1, (travel - 9) / 6))
      if (!gain) continue
      let at = 0
      for (let j = start + step; j > 0 && j < q.length - 2; j += step) {
        const a = q[j],
          d = q[j + 1]
        at += 0.5 * (length(standard, q[j - step], a) + length(standard, q[j + 1 - step], d))
        if (at > 65) break
        const width = Math.min(length(standard, a, d), length(paper, a, d))
        const goal = width - Math.min(6, 0.32 * width * gain * (1 - at / 65))
        rows.push({ a: a * 2, d: d * 2, goal, stiffness: 0.12 * gain * (1 - at / 72) })
      }
    }
  return (p: Float64Array, rhs: Float64Array) => {
    for (const { a, d, goal, stiffness } of rows) {
      const x = p[a] - p[d],
        y = p[a + 1] - p[d + 1]
      const len = Math.hypot(x, y)
      if (len <= goal) continue
      const w = stiffness * (1 - goal / len)
      rhs[a] -= w * x
      rhs[d] += w * x
      rhs[a + 1] -= w * y
      rhs[d + 1] += w * y
    }
  }
}
