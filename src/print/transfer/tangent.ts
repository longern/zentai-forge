import type { Vector3 } from 'three'
import { intersectCharts, type Chart } from './common.ts'

// On every intersecting pair of faces, compare the first derivatives
// in local metric tangent frames. No vertex pairing or artwork input.
export function couple(
  body: Chart,
  cloth: Chart,
  x: Vector3[],
  sigma: Float64Array,
  add: (ids: number[], w: number[], weight: number) => void,
) {
  const split = body.nodes.length / 3
  // Each row holds a tangent, bitangent, normal, their chart images,
  // the nonzero entries of the inverse edge matrix, double area in
  // mm², and physical area per chart area.
  const stride = 20
  function frames({ nodes, index: t }: Chart, offset: number) {
    const a = new Float64Array((t.length / 3) * stride)
    const e = x[0].clone(),
      h = x[0].clone(),
      n = x[0].clone()
    for (let i = 0, o = 0; i < t.length; i += 3, o += stride) {
      const u = t[i],
        v = t[i + 1],
        w = t[i + 2],
        p = x[offset + u]
      e.subVectors(x[offset + v], p)
      h.subVectors(x[offset + w], p)
      n.crossVectors(e, h)
      const area = n.length(),
        len = e.length()
      e.multiplyScalar(1 / len)
      n.multiplyScalar(1 / area)
      const a00 = 1 / len,
        a01 = -h.dot(e) / area,
        a11 = len / area
      h.crossVectors(n, e)
      e.toArray(a, o)
      h.toArray(a, o + 3)
      n.toArray(a, o + 6)
      for (let d = 0; d < 3; d++) {
        const s = nodes[v * 3 + d] - nodes[u * 3 + d],
          r = nodes[w * 3 + d] - nodes[u * 3 + d]
        a[o + 9 + d] = a00 * s
        a[o + 12 + d] = a01 * s + a11 * r
      }
      a[o + 15] = a00
      a[o + 16] = a01
      a[o + 17] = a11
      a[o + 18] = area
      a[o + 19] = (sigma[offset + u] + sigma[offset + v] + sigma[offset + w]) / 3
    }
    return a
  }
  const m = frames(body, 0),
    w = frames(cloth, split)
  const dot = (a: Float64Array, i: number, b: Float64Array, j: number) =>
    a[i] * b[j] + a[i + 1] * b[j + 1] + a[i + 2] * b[j + 2]
  const ids = new Array<number>(6),
    q = new Array<number>(6)
  intersectCharts(body, cloth, (f, g, p, n) => {
    const a = f * stride,
      b = g * stride
    const cos = dot(m, a + 6, w, b + 6)
    if (cos < -0.2) return
    // J = (Dbody)^+ Dcloth. Both chart derivatives are 3 x 2.
    const xx = dot(m, a + 9, m, a + 9),
      xy = dot(m, a + 9, m, a + 12),
      yy = dot(m, a + 12, m, a + 12)
    const x0 = dot(m, a + 9, w, b + 9),
      x1 = dot(m, a + 9, w, b + 12)
    const y0 = dot(m, a + 12, w, b + 9),
      y1 = dot(m, a + 12, w, b + 12)
    const d = xx * yy - xy * xy
    if (!(d > 0)) return
    const j00 = (yy * x0 - xy * y0) / d,
      j01 = (yy * x1 - xy * y1) / d,
      j10 = (xx * y0 - xy * x0) / d,
      j11 = (xx * y1 - xy * x1) / d
    const det = j00 * j11 - j01 * j10
    if (!(det > 0)) return
    let r = j00 + j11,
      s = j10 - j01
    const norm = Math.hypot(r, s)
    // Blend the polar rotation with parallel transport of the local
    // normals. Preserve most of the orientation suggested by the fit.
    const rot = 0.75
    const step = dot(w, b, m, a + 6) / (1 + cos)
    r = (rot * r) / norm + (1 - rot) * (dot(w, b, m, a) - step * dot(w, b + 6, m, a))
    s = (rot * s) / norm + (1 - rot) * (dot(w, b, m, a + 3) - step * dot(w, b + 6, m, a + 3))
    // Halfway in log scale between unit stretch and sqrt(det J).
    const scale = Math.max(0.47, Math.min(1.45, Math.sqrt(Math.sqrt(det)))) / Math.hypot(r, s)
    if (!Number.isFinite(scale)) return
    r *= scale
    s *= scale
    // The squared singular values divided by their product sum to
    // two for uniform scaling. Prioritise regions with unequal stretch.
    const grade = (j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11) / det - 2
    const focus = Math.min(3, Math.max(0, grade))
    let bodyFrac = 0,
      clothFrac = 0
    for (let j = 8; j < 4 * n; j += 4) {
      bodyFrac += (p[j - 4] - p[0]) * (p[j + 1] - p[1]) - (p[j - 3] - p[1]) * (p[j] - p[0])
      clothFrac += (p[j - 2] - p[2]) * (p[j + 3] - p[3]) - (p[j - 1] - p[3]) * (p[j + 2] - p[2])
    }
    const area = m[a + 18],
      other = w[b + 18]
    const strength =
      Math.min(80, Math.sqrt(area * other)) *
      Math.max(0.3, (2 * Math.sqrt(area * other)) / (area + other))
    const mix = Math.sqrt(bodyFrac * clothFrac)
    if (!(mix > 0)) return
    // Weight by the overlap on both surfaces. Cap large faces to keep
    // tiny slivers or a single coarse patch from dominating the solve.
    const anisotropyWeight = 1 + 1.1 * focus
    const alpha =
      0.23 * strength * mix * anisotropyWeight * Math.sqrt(m[a + 19] * w[b + 19]) * 0.5 * (1 + cos)
    for (let k = 0; k < 3; k++) {
      ids[k] = cloth.index[3 * g + k] + split
      ids[k + 3] = body.index[3 * f + k]
    }
    for (let k = 0; k < 2; k++) {
      const u = k ? -s : r,
        v = k ? r : s
      q[1] = w[b + 15 + k]
      q[2] = k ? w[b + 17] : 0
      q[0] = -q[1] - q[2]
      q[4] = -m[a + 15] * u - m[a + 16] * v
      q[5] = -m[a + 17] * v
      q[3] = -q[4] - q[5]
      add(ids, q, alpha)
    }
  })
}
