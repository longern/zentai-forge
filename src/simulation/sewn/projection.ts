import { Vector3 } from 'three'
import type { Plane, Contacts } from './contact.ts'
import { screens } from './criteria.ts'

// Euclidean projection on a 3D polyhedron. If a new halfspace excludes
// the current minimizer, the next optimum lies on its boundary. Restrict
// first to that plane, then a line and finally an interval. A violation of
// a parallel constraint or an empty line interval proves infeasibility.
// This CPU version checks candidate frames before WebGPU advances a node.
export function nearestFeasible(x: Vector3, planes: Plane[], eps = 1e-8) {
  const p = x.clone()
  for (let i = 0; i < planes.length; i++) {
    const a = planes[i]
    if (a.n.dot(p) >= a.d - eps) continue
    const point = x.clone().addScaledVector(a.n, (a.d - a.n.dot(x)) / a.n.lengthSq())
    p.copy(point)
    for (let j = 0; j < i; j++) {
      const b = planes[j]
      if (b.n.dot(p) >= b.d - eps) continue
      const axis = a.n.clone().cross(b.n)
      const square = axis.lengthSq()
      if (square < 1e-18) return undefined
      const line = point
        .clone()
        .addScaledVector(axis.clone().cross(a.n), (b.d - b.n.dot(point)) / square)
      let lo = -Infinity,
        hi = Infinity
      for (let k = 0; k < j; k++) {
        const c = planes[k]
        const v = axis.dot(c.n),
          deficit = c.d - line.dot(c.n)
        if (Math.abs(v) < 1e-12) {
          if (deficit > eps) return undefined
        } else if (v > 0) lo = Math.max(lo, deficit / v)
        else hi = Math.min(hi, deficit / v)
      }
      if (lo > hi + eps) return undefined
      p.copy(line).addScaledVector(axis, Math.max(lo, Math.min(hi, 0)))
    }
  }
  if (!Number.isFinite(p.lengthSq()) || planes.some(({ n, d }) => p.dot(n) < d - eps * 2))
    return undefined
  return p
}

export function withTangent(normal: Vector3, row: Plane[]) {
  return [{ n: normal, d: 0 }, ...row]
}

// A feasible point far outside the local tangent neighbourhood is not
// a usable frame for a seam. Reject such a frame before it reaches GPU.
export function localWitness(planes: Plane[]) {
  const x = nearestFeasible(new Vector3(), planes)
  return x && x.length() < screens.travelMaxMm ? x : undefined
}

export function conflicting(contacts: Contacts, normals: Vector3[], weld?: Uint16Array) {
  const bad: number[] = []
  contacts.forEach((row, i) => {
    // All offsets <= 0 certifies the initial position as a witness.
    if (!row.some((p) => p.d > 0)) return
    const planes = withTangent(normals[weld ? weld[i] : i], row)
    if (!localWitness(planes)) bad.push(i)
  })
  return bad
}
