import { invalid, type Measures, type Key } from './measurements.ts'
import { gpuBlend } from './gpu.ts'
import measurements from './landmarks.json' with { type: 'json' }
export type V3 = [number, number, number]
export type MeshData = {
  positions: Float32Array
  /** Topological vertex ID shared by all duplicates at print boundaries. */
  weld: Uint16Array
  normals: Float32Array
  uv: Float32Array
  index: Uint16Array
  guides: Record<Key, V3[]>
  residual: number
  backend: string
}
const names = measurements.names as Key[]
function measure(points: V3[], height: number) {
  const guides = {} as Record<Key, V3[]>
  for (const key of names) {
    guides[key] = measurements.landmarks[key].map(
      ([a, b, t]) => points[a].map((v, k) => v + (points[b][k] - v) * t) as V3,
    )
  }
  guides.arm[1] = [0, 1, 2].map(
    (i) => guides.wrist.reduce((sum, p) => sum + p[i], 0) / guides.wrist.length,
  ) as V3
  // Height and inseam are plumb vertical measurements to the ground.
  guides.height = [
    [0, 0, 0],
    [0, height, 0],
  ]
  const fork = guides.inseam[1]
  guides.inseam[0] = [fork[0], 0, fork[2]]
  const heel = guides.foot[0]
  guides.foot[1] = [heel[0], heel[1], guides.foot[1][2]]
  const values = names.map((key) => {
    const loop = guides[key]
    if (loop.length === 2) {
      const [a, b] = loop
      if (key === 'arm') return Math.hypot(...b.map((q, i) => q - a[i]))
      const dim = key === 'foot' ? 2 : key === 'shoulder' ? 0 : 1
      return Math.abs(a[dim] - b[dim])
    }
    return loop.reduce((sum, p, i) => {
      const q = loop[(i + 1) % loop.length]
      return sum + Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2])
    }, 0)
  })
  return { values, guides }
}

export async function createTemplate(buffer: ArrayBuffer) {
  const [n, count, length] = new Uint32Array(buffer, 0, 3)
  const start = 12 + n * 12 + count * 10 + length * 2
  if (!n || count > 65535 || start + n * 6 * names.length !== buffer.byteLength)
    throw new Error('模型模板无法读取')
  const base = new Float32Array(buffer, 12, n * 3)
  const uv = new Float32Array(buffer, 12 + n * 12, count * 2)
  const ids = new Uint16Array(buffer, 12 + n * 12 + count * 8, count)
  const index = new Uint16Array(buffer, 12 + n * 12 + count * 10, length)
  const modes = new Int16Array(buffer, start)
  const faces = index.map((i) => ids[i])
  let accelerated = await gpuBlend(modes, base.length).catch(() => undefined)
  // Compatibility path for browsers without a WebGPU adapter. The baked
  // blend shapes and rounding match the compute shader, including on export.
  function blend(coefficients: Int32Array) {
    const deltas = new Int32Array(base.length)
    coefficients.forEach((weight, key) => {
      const offset = key * base.length
      for (let j = 0; j < base.length; j++) deltas[j] += modes[offset + j] * weight
    })
    return deltas
  }
  return async function makeSuit(m: Measures): Promise<MeshData> {
    const error = invalid(m)
    if (error) throw Error(error)
    const target = names.map((k) => m[k])
    const weights = target.map((v, i) => v - measurements.reference[i])
    const surface: V3[] = Array.from({ length: n }, () => [0, 0, 0])
    let guides: MeshData['guides'] | undefined,
      residual = Infinity
    // Re-measure the non-linear circumferences after fitting in the GNM
    // subspace and refine the coefficients from the new residuals.
    for (let step = 0; step < 5; step++) {
      const coeff = Int32Array.from(weights, (w) => Math.round(100 * Math.max(-60, Math.min(60, w))))
      let deltas: Int32Array
      try {
        deltas = accelerated ? await accelerated(coeff) : blend(coeff)
      } catch {
        accelerated = undefined
        deltas = blend(coeff)
      }
      let low = Infinity,
        high = -Infinity
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < 3; j++) surface[i][j] = base[i * 3 + j] + deltas[3 * i + j] / 819100
        low = Math.min(low, surface[i][1])
        high = Math.max(high, surface[i][1])
      }
      for (const p of surface) p[1] = ((p[1] - low) * m.height) / (high - low)
      const result = measure(surface, m.height)
      guides = result.guides
      const diff = target.map((v, i) => v - result.values[i])
      residual = Math.max(...diff.map(Math.abs))
      if (residual < 0.08) break
      for (let k = 1; k < weights.length; k++) weights[k] += diff[k]
    }
    if (!guides) throw Error('量体失败')
    const sums = new Float32Array(n * 3)
    for (let i = 0; i < length; i += 3) {
      const a = surface[faces[i]],
        b = surface[faces[i + 1]],
        c = surface[faces[i + 2]]
      const x = b[0] - a[0],
        y = b[1] - a[1],
        z = b[2] - a[2],
        u = c[0] - a[0],
        v = c[1] - a[1],
        w = c[2] - a[2]
      for (let j = i; j < i + 3; j++) {
        const id = 3 * faces[j]
        sums[id] += y * w - z * v
        sums[id + 1] += z * u - x * w
        sums[id + 2] += x * v - y * u
      }
    }
    const positions = new Float32Array(count * 3),
      normals = new Float32Array(count * 3)
    for (let i = 0; i < count; i++) {
      const id = ids[i],
        j = 3 * id
      const len = Math.hypot(sums[j], sums[j + 1], sums[j + 2]) || 1
      for (let c = 0; c < 3; c++) {
        positions[3 * i + c] = surface[id][c] / 100
        normals[3 * i + c] = sums[j + c] / len
      }
    }
    return {
      positions,
      normals,
      uv,
      index,
      weld: ids,
      guides,
      residual,
      backend: accelerated ? 'WebGPU' : 'CPU',
    }
  }
}
