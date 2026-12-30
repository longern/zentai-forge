import { defaults, invalid, type Inputs, type Measures, type Key } from './measurements.ts'
import { gpuBlend } from './gpu.ts'
import measurements from './landmarks.json' with { type: 'json' }
export type V3 = [number, number, number]
export type MeshData = {
  positions: Float32Array
  /** Topological vertex ID shared by all duplicates at print boundaries. */
  weld: Uint16Array
  normals: Float32Array
  uv: Float32Array
  rasterUV: Float32Array
  index: Uint16Array
  guides: Record<Key, V3[]>
  values: Measures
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
  for (const [key, section] of Object.entries(measurements.centres)) {
    const ring = guides[section as Key]
    guides[key as Key][1] = [0, 1, 2].map(
      (i) => ring.reduce((sum, p) => sum + p[i], 0) / ring.length,
    ) as V3
  }
  guides.height = [
    [0, 0, 0],
    [0, height, 0],
  ]
  // Make each dimension line plumb or level, matching the offline Jacobian.
  for (const [key, axis] of Object.entries(measurements.axes)) {
    const [a, b] = guides[key as Key]
    if (axis === 1) a[1] = 0
    for (let i = 0; i < 3; i++) if (i !== axis) a[i] = b[i]
  }
  const values = {} as Measures
  for (const key of names) {
    const loop = guides[key]
    if (loop.length === 2) {
      const [a, b] = loop
      values[key] = Math.hypot(...b.map((q, i) => q - a[i]))
      continue
    }
    values[key] = loop.reduce((sum, p, i) => {
      const q = loop[(i + 1) % loop.length]
      return sum + Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2])
    }, 0)
  }
  return { values, guides }
}

// Solve the GNM system for the measured rows and soft priors. The Gram
// submatrix is positive definite, so its Cholesky factors can be reused
// throughout the nonlinear circumference corrections.
function projection(active: number[], inputs: Inputs) {
  const L = active.map((i) => active.map((j) => measurements.gram[i][j]))
  // Soft priors on the major dimensions keep a single hand length or foot
  // width from dictating overall height or build. Only explicit observations
  // get iterative corrections. Each prior allows half a marginal deviation.
  active.forEach((i, j) => {
    if (inputs[names[i]] === undefined) L[j][j] *= 1.25
  })
  for (let i = 0; i < L.length; i++) {
    for (let j = 0; j <= i; j++) {
      for (let k = 0; k < j; k++) L[i][j] -= L[i][k] * L[j][k]
      L[i][j] = i === j ? Math.sqrt(L[i][j]) : L[i][j] / L[j][j]
    }
  }
  return (differences: number[]) => {
    const x = differences.slice()
    for (let i = 0; i < x.length; i++) {
      for (let j = 0; j < i; j++) x[i] -= L[i][j] * x[j]
      x[i] /= L[i][i]
    }
    for (let i = x.length - 1; i >= 0; i--) {
      for (let j = i + 1; j < x.length; j++) x[i] -= L[j][i] * x[j]
      x[i] /= L[i][i]
    }
    return measurements.mapping.map((row) => active.reduce((sum, idx, j) => sum + row[idx] * x[j], 0))
  }
}

export async function createTemplate(buffer: ArrayBuffer) {
  const [n, count, length] = new Uint32Array(buffer, 0, 3)
  const start = 12 + n * 12 + count * 10 + length * 2
  const end = start + n * 6 * names.length
  const rasterStart = buffer.byteLength - count * 8
  if (!n || count > 65535 || end > rasterStart || (rasterStart - end) % 12)
    throw new Error('模型模板无法读取')
  const base = new Float32Array(buffer, 12, n * 3)
  const uv = new Float32Array(buffer, 12 + n * 12, count * 2)
  const ids = new Uint16Array(buffer, 12 + n * 12 + count * 8, count)
  const index = new Uint16Array(buffer, 12 + n * 12 + count * 10, length)
  const modes = new Int16Array(buffer, start, n * 3 * names.length)
  // Each new shell point has an exact rational position on an original
  // triangle. Both sides of a seam share this address for all body sizes.
  const extra = new Uint16Array(buffer, end, (rasterStart - end) / 2)
  // The raster support extends into boundary pixels. Never use it to
  // sample the clipped file or in the exported GLB.
  const rasterUV = new Float32Array(buffer.slice(rasterStart))
  const total = n + extra.length / 6
  if (ids.some((i) => i >= total)) throw Error('模型模板的细分索引无效')
  const faces = index.map((i) => ids[i])
  let accelerated = await gpuBlend(modes, base.length).catch(() => undefined)
  // Compatibility path for browsers without a WebGPU adapter. The baked
  // blend shapes and rounding match the compute shader, including on export.
  function blend(coefficients: Int32Array) {
    const deltas = new Int32Array(base.length)
    coefficients.forEach((weight, key) => {
      if (!weight) return
      const offset = key * base.length
      for (let j = 0; j < base.length; j++) deltas[j] += modes[offset + j] * weight
    })
    return deltas
  }
  const original = Object.keys(defaults) as Key[]
  const anchors: Key[] = ['height', 'head', 'chest', 'waist', 'hip', 'shoulder']
  async function fit(m: Inputs, centre?: { weights: number[]; values: Measures }) {
    const active = names
      .map((_, i) => i)
      .filter((i) => m[names[i]] !== undefined || anchors.includes(names[i]))
    const project = centre ? projection(active, m) : undefined
    const differences = (values?: Measures) =>
      active.map((i) => {
        const k = names[i],
          target = m[k]
        return target === undefined ? 0 : target - (values ? values[k] : measurements.reference[i])
      })
    const offsets = differences(centre?.values)
    const surface: V3[] = Array.from({ length: total }, () => [0, 0, 0])
    let result: ReturnType<typeof measure> | undefined
    let residual = Infinity,
      weights: number[] = []
    // Use the v1 projection directly for complete legacy profiles.
    const iterations = centre ? 9 : 5
    for (let step = 0; step < iterations; step++) {
      weights =
        centre && project
          ? project(offsets).map((d, i) => centre.weights[i] + d)
          : names.map((_, i) => offsets[i] ?? 0)
      const height = m.height ?? measurements.reference[0] + weights[0]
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
      for (let i = 0; i < n; i++) surface[i][1] = ((surface[i][1] - low) * height) / (high - low)
      result = measure(surface, height)
      const diff = differences(result.values)
      residual = Math.max(...diff.map(Math.abs))
      if (residual < 0.08) break
      for (let k = 0; k < offsets.length; k++) offsets[k] += diff[k]
    }
    if (!result) throw Error('量体失败')
    for (let i = 0; i < extra.length; i += 6) {
      const a = surface[extra[i]],
        b = surface[extra[i + 2]],
        c = surface[extra[i + 4]]
      const x = extra[i + 1],
        y = extra[i + 3],
        z = extra[i + 5]
      for (let j = 0; j < 3; j++) surface[n + i / 6][j] = (a[j] * x + b[j] * y + c[j] * z) / (x + y + z)
    }
    const sums = new Float32Array(total * 3)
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
    const mesh: MeshData = {
      positions,
      normals,
      uv,
      index,
      weld: ids,
      rasterUV,
      ...result,
      residual,
      backend: accelerated ? 'WebGPU' : 'CPU',
    }
    return { mesh, weights, values: result.values }
  }

  const centre = await fit(defaults)
  return async function makeSuit(m: Inputs): Promise<MeshData> {
    const error = invalid(m)
    if (error) throw Error(error)
    const count = names.filter((k) => m[k] !== undefined).length
    if (!count) return centre.mesh
    const legacy = count === original.length && original.every((k) => m[k] !== undefined)
    return (await fit(m, legacy ? undefined : centre)).mesh
  }
}
