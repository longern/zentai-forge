import { Vector3 } from 'three'
import landmarks from '../../engine/landmarks.json' with { type: 'json' }

// Common axes for carrying a tape through either a body or a garment.
// Left and right refer to the front view of the pattern.
export type Plane = { origin: number[]; horizontal: number[]; normal: number[]; forward: number[] }
export const limbKeys = [
  'bicep',
  'elbow',
  'forearm',
  'wrist',
  'thigh',
  'midThigh',
  'knee',
  'calf',
  'ankle',
] as const
export type Band = (typeof limbKeys)[number] | 'neck'
export type Side = 'L' | 'R' | ''

export function fitPlane(loop: Vector3[]): Plane {
  // The weighted mean is the centroid of the polygonal chain. Use
  // weighted PCA, not a projection along the global height for arms.
  const m = loop.map((p, i) => p.distanceTo(loop[(i + 1) % loop.length]))
  const centre = new Vector3()
  loop.forEach((p, i) => centre.addScaledVector(p, (m[i] + m[(i + m.length - 1) % m.length]) * 0.5))
  const total = m.reduce((a, b) => a + b, 0)
  if (!(total > 0)) throw Error('缺少截线方向')
  centre.divideScalar(total)
  const a = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ]
  const v = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ]
  loop.forEach((p, k) => {
    const x = p.clone().sub(centre).toArray()
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) a[i][j] += m[k] * x[i] * x[j]
  })
  // Jacobi rotations of a real 3x3 symmetric covariance.
  for (let n = 0; n < 16; n++) {
    let peak = 0
    for (const [i, j] of [
      [0, 1],
      [0, 2],
      [1, 2],
    ]) {
      if (Math.abs(a[i][j]) < total * 1e-12) continue
      peak = Math.max(peak, Math.abs(a[i][j]))
      const angle = 0.5 * Math.atan2(2 * a[i][j], a[j][j] - a[i][i])
      const c = Math.cos(angle),
        s = Math.sin(angle)
      const turn = (x: number, y: number) => [c * x - s * y, s * x + c * y]
      for (const r of [a, v]) for (const row of r) [row[i], row[j]] = turn(row[i], row[j])
      for (const k of [0, 1, 2]) [a[i][k], a[j][k]] = turn(a[i][k], a[j][k])
    }
    if (!peak) break
  }
  const [i, j] = [0, 1, 2].sort((x, y) => a[x][x] - a[y][y])
  if (!(a[j][j] > 1 && a[j][j] > 4 * a[i][i])) throw Error('截线方向不确定')
  const normal = new Vector3(v[0][i], v[1][i], v[2][i]).normalize()
  if (normal.y < 0) normal.negate()
  const along = new Vector3().crossVectors(normal, new Vector3(0, 0, 1))
  if (along.length() < 0.01) along.crossVectors(normal, new Vector3(0, 1, 0))
  along.normalize()
  return {
    origin: centre.toArray(),
    horizontal: along.toArray(),
    normal: normal.toArray(),
    forward: new Vector3().crossVectors(along, normal).toArray(),
  }
}

export function localFrame(p: Plane) {
  const origin = new Vector3().fromArray(p.origin)
  const [x, y, z] = [p.horizontal, p.normal, p.forward].map((a) => new Vector3().fromArray(a))
  return (w: Vector3) => {
    const du = w.clone().sub(origin)
    return du.set(du.dot(x), du.dot(y), du.dot(z))
  }
}

export function* bandPlanes(body: Vector3[]) {
  const loop = (key: Band) =>
    landmarks.landmarks[key].map(([a, b, t]) => body[a].clone().lerp(body[b], t))
  yield { key: 'neck' as const, side: '' as Side, plane: fitPlane(loop('neck')) }
  for (const key of limbKeys) {
    for (const side of ['L', 'R'] as const) {
      const row = loop(key)
      const sign = Math.sign(row.reduce((s, p) => s + p.x, 0)) * (side === 'L' ? -1 : 1)
      for (const v of row) v.x *= sign
      yield { key, side, plane: fitPlane(row) }
    }
  }
}
