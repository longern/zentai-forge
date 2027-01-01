import { Vector3 } from 'three'
import type { Visit } from './common.ts'
import type { Indices } from '../../simulation/sewn/surface.ts'

type Surface = {
  index: Indices
  points: Float32Array | Float64Array
  stride: 3 | 4
  mmPerUnit: number
}

// First fundamental form of each physical triangle in its two barycentric
// coordinates. This check measures change from the designed surface to the
// worn cloth, independently of paper stretch, colour or texture layout.
function metrics({ index: t, points, stride, mmPerUnit }: Surface) {
  const a = new Vector3(),
    b = new Vector3(),
    o = new Vector3()
  const entries = new Float64Array((t.length / 3) * 4)
  for (let i = 0, j = 0; i < t.length; i += 3, j += 4) {
    o.fromArray(points, stride * t[i])
    a.fromArray(points, stride * t[i + 1])
      .sub(o)
      .multiplyScalar(mmPerUnit)
    b.fromArray(points, stride * t[i + 2])
      .sub(o)
      .multiplyScalar(mmPerUnit)
    entries[j] = a.lengthSq()
    entries[j + 1] = a.dot(b)
    entries[j + 2] = b.lengthSq()
    entries[j + 3] = a.cross(b).length()
    if (!(entries[j + 3] > 0)) throw Error('试穿表面有退化的三角面，无法核对图案变形。')
  }
  return entries
}

export function distortion(body: Surface, cloth: Surface) {
  const A = metrics(body),
    B = metrics(cloth)
  let area = 0,
    unequal = 0,
    total = 0
  const visit: Visit = (f, g, p, n) => {
    const a = f * 4,
      b = g * 4
    for (let j = 8; j < 4 * n; j += 4) {
      // J maps design barycentric displacements to cloth displacements.
      const dx = p[j - 4] - p[0],
        dy = p[j - 3] - p[1],
        ex = p[j] - p[0],
        ey = p[j + 1] - p[1]
      const u = p[j - 2] - p[2],
        v = p[j - 1] - p[3],
        r = p[j + 2] - p[2],
        s = p[j + 3] - p[3]
      const det = dx * ey - dy * ex
      const j00 = (ey * u - dy * r) / det,
        j10 = (ey * v - dy * s) / det
      const j01 = (dx * r - ex * u) / det,
        j11 = (dx * s - ex * v) / det
      // Squared principal scales are the two generalized eigenvalues of
      // (J' B J, A). Their product also follows from the two areas.
      const xx = B[b] * j00 * j00 + 2 * B[b + 1] * j00 * j10 + B[b + 2] * j10 * j10
      const yy = B[b] * j01 * j01 + 2 * B[b + 1] * j01 * j11 + B[b + 2] * j11 * j11
      const xy = B[b] * j00 * j01 + B[b + 1] * (j00 * j11 + j01 * j10) + B[b + 2] * j10 * j11
      const sum = (xx * A[a + 2] + yy * A[a] - 2 * xy * A[a + 1]) / A[a + 3] ** 2
      const product = ((u * s - v * r) * B[b + 3]) / (det * A[a + 3])
      if (!(det > 0 && product > 0 && Number.isFinite(sum + product)))
        throw Error('原设计和成衣的对应区域有翻转或缺失。')
      const weight = (A[a + 3] * det) / 2
      area += weight
      // sigma1 / sigma2 + sigma2 / sigma1 > 2.5 iff ratio > 2.
      if (sum > 2.5 * product) unequal += weight
      total += weight * Math.sqrt(Math.max(0, sum + 2 - 2 * Math.sqrt(sum + 2 * product)) * 0.5)
    }
  }
  const result = () => {
    if (!(area > 0)) throw Error('没有可核对的图案区域。')
    return {
      areaMm2: area,
      axisRatioAboveTwoAreaFraction: unequal / area,
      meanRmsScaleError: total / area,
    }
  }
  return { visit, result }
}
