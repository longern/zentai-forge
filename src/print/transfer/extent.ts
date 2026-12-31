import { Vector3 } from 'three'

// Each axis measures both directions. Use the same quadrature on both
// surfaces, independent of the camera, current zoom and sheet resolution.
const directions = Array.from({ length: 32 }, (_, i) => {
  const z = (i + 0.5) / 32
  const a = i * Math.PI * (Math.sqrt(5) - 1)
  const r = Math.sqrt(1 - z * z)
  return new Vector3(r * Math.cos(a), r * Math.sin(a), z)
})
const softness = 0.3 // mm

export type Sample = { point: Vector3; y: Vector3; weight: number; gradient: Vector3 }

// Approximate the two support planes of an outline with log-sum-exp.
// The arc weights are fixed in the design, so splitting a line into more
// pieces does not give it extra influence. Work relative to actual extrema
// to keep exponents finite even for designs far from the origin.
export function extentConstraint(points: Sample[], length: number, curved: boolean) {
  const pos = new Float64Array(points.length)
  const hi = pos.slice(),
    lo = pos.slice()
  function measure(axis: Vector3, source: 'point' | 'y') {
    let a = -Infinity,
      b = Infinity
    for (let i = 0; i < points.length; i++) {
      const value = points[i][source].dot(axis)
      pos[i] = value
      a = Math.max(a, value)
      b = Math.min(b, value)
    }
    let A = 0,
      B = 0
    for (let i = 0; i < points.length; i++) {
      A += hi[i] = points[i].weight * Math.exp((pos[i] - a) / softness)
      B += lo[i] = points[i].weight * Math.exp((b - pos[i]) / softness)
    }
    const upper = a + softness * Math.log(A / length)
    const lower = b - softness * Math.log(B / length)
    return { width: upper - lower, center: 0.5 * (upper + lower), A, B }
  }
  const reference = directions.map((axis) => measure(axis, 'point'))
  // A wrapping motif lacks a reliable front plane. Constrain its centre
  // more strongly so shrinking the projection cannot slide it around a limb.
  const k = (5 * length) / directions.length
  const anchor = curved ? 1.5 : 0.25
  return (shift: Vector3) => {
    let loss = 0
    for (const p of points) p.gradient.set(0, 0, 0)
    for (let j = 0; j < directions.length; j++) {
      const axis = directions[j],
        goal = reference[j]
      const { width, center, A, B } = measure(axis, 'y')
      const dw = width - goal.width,
        dc = center - goal.center - 0.5 * axis.dot(shift)
      loss += k * (dw * dw + anchor * dc * dc)
      const a = (k * (dw + 0.5 * anchor * dc)) / A,
        b = (k * (-dw + 0.5 * anchor * dc)) / B
      for (let i = 0; i < points.length; i++)
        points[i].gradient.addScaledVector(axis, a * hi[i] + b * lo[i])
    }
    // As for the other energies, the accumulated gradient differentiates
    // half of the squared error. The caller applies the overall factor.
    return loss
  }
}
