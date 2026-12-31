import { Vector3 } from 'three'

// Nominal membrane forces along the two paper axes, in N/m of relaxed
// material. Includes tension in the four fibre families and in-plane
// shear. Excludes compression, collision, backing and anti-inversion terms.
// The returned vectors are scratch values reused for the next face.
export function tensileLaw(kx: number, ky: number) {
  const pos = new Vector3(),
    neg = new Vector3(),
    right = new Vector3(),
    up = new Vector3()
  const fibre = (a: Vector3, k: number) => k * Math.max(0, 1 - 1 / Math.max(a.length(), 1e-6))
  const bias = 0.08 * Math.min(kx, ky)
  const result = { right, up }
  return (u: Vector3, v: Vector3, A = 1) => {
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
    return result
  }
}
