import { creases, narrowest, creaseStep } from './crease.ts'
import { openings, clearance, crowded, openingRatio, type Opening } from './openings.ts'
import { defaults, invalid, type Inputs, type Measures, type Key } from './measurements.ts'
import { gpuBlend } from './gpu.ts'
import { digest } from './digest.ts'
import measurements from './landmarks.json' with { type: 'json' }
export type V3 = [number, number, number]
export type MeshData = {
  block?: Pick<MeshData, 'positions' | 'values'>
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
  /** Only set when newer shape constraints changed this person's standard model. */
  bodyRevision?: string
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
    return measurements.mapping.map((row) =>
      active.reduce((sum, idx, j) => sum + row[idx] * x[j], 0),
    )
  }
}

export type OpeningMap = { template: string; probes: Opening[] }

// The browser normally has the reference map from the Vite build. CLI
// tools and changed templates can derive the same map from geometry.
export async function buildTemplate(buffer: ArrayBuffer, map?: OpeningMap) {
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
  let hinges: ReturnType<typeof creases> = []
  let probes: Opening[] = []
  function interpolate(points: V3[]) {
    for (let i = 0; i < extra.length; i += 6) {
      const a = points[extra[i]],
        b = points[extra[i + 2]],
        c = points[extra[i + 4]]
      const x = extra[i + 1],
        y = extra[i + 3],
        z = extra[i + 5]
      for (let j = 0; j < 3; j++)
        points[n + i / 6][j] = (a[j] * x + b[j] * y + c[j] * z) / (x + y + z)
    }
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
    let height = 0,
      lo = 0,
      hi = 0,
      stretch = 1
    const coeff = new Int32Array(names.length)
    async function forward() {
      let deltas: Int32Array
      try {
        deltas = accelerated ? await accelerated(coeff) : blend(coeff)
      } catch {
        accelerated = undefined
        deltas = blend(coeff)
      }
      lo = 0
      hi = 0
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < 3; j++) surface[i][j] = base[i * 3 + j] + deltas[3 * i + j] / 819100
        if (surface[lo][1] > surface[i][1]) lo = i
        if (surface[hi][1] < surface[i][1]) hi = i
      }
      const low = surface[lo][1],
        high = surface[hi][1]
      stretch = height / (high - low)
      for (let i = 0; i < n; i++) surface[i][1] = ((surface[i][1] - low) * height) / (high - low)
      interpolate(surface)
    }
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
      height = m.height ?? measurements.reference[0] + weights[0]
      coeff.set(weights.map((w) => Math.round(100 * Math.max(-60, Math.min(60, w)))))
      await forward()
      result = measure(surface, height)
      const diff = differences(result.values)
      residual = Math.max(...diff.map(Math.abs))
      if (residual < 0.08) break
      for (let k = 0; k < offsets.length; k++) offsets[k] += diff[k]
    }
    if (!result) throw Error('量体失败')

    // The modal derivative includes the same vertical normalization as
    // forward(). Re-evaluate it after every quantized step, including any
    // switch of the highest or lowest point. Addresses of UV splits are
    // carried through by exactly the same barycentric interpolation.
    let bodyRevision: string | undefined
    const pinched = narrowest(surface, hinges) < 0.25
    const gaps = crowded(probes, surface)
    if (pinched || gaps.length) {
      const tapes = (p: V3[]) => {
        const t = measure(p, height).values
        return names.map((k) => 10 * t[k])
      }
      const target = tapes(surface)
      const start = coeff.slice(),
        observed = names.map((k) => m[k] !== undefined)
      for (let iteration = 0; iteration < 8; iteration++) {
        const derivatives = names.map((_, k) => {
          const off = k * base.length,
            d = new Float64Array(base.length)
          const low = modes[off + 3 * lo + 1],
            span = modes[off + 3 * hi + 1] - low
          for (let j = 0; j < base.length; j += 3) {
            d[j] = modes[off + j] / 8191
            d[j + 1] =
              (stretch * (modes[off + j + 1] - low - (span * surface[j / 3][1]) / height)) / 8191
            d[j + 2] = modes[off + j + 2] / 8191
          }
          return d
        })
        const change = creaseStep(
          hinges,
          {
            points: surface,
            derivatives,
            tapes,
            observed,
            target,
            interpolate,
          },
          gaps,
        )
        // Cap each tangent step before quantization. A large linearized
        // correction through a closed hinge can overshoot the far side.
        const fraction = Math.min(1, 1.5 / Math.max(...change.map(Math.abs)))
        const next = change.map((v, i) => Math.round(v * 100 * fraction) + coeff[i])
        if (
          next.some(
            (v, i) => !Number.isFinite(v) || Math.abs(v) > 6000 || Math.abs(v - start[i]) > 450,
          )
        )
          break
        if (next.every((v, i) => v === coeff[i])) break
        coeff.set(next)
        await forward()
        result = measure(surface, height)
        residual = Math.max(...differences(result.values).map(Math.abs))
        const delta = tapes(surface).some((t, j) => observed[j] && Math.abs(t - target[j]) > 0.12)
        if (
          narrowest(surface, hinges) > 0.28 &&
          !delta &&
          gaps.every((t) => clearance(t, surface) > openingRatio.stop * t.rest)
        )
          break
      }
      if (
        narrowest(surface, hinges) < 0.2 ||
        tapes(surface).some((t, j) => observed[j] && Math.abs(t - target[j]) > 0.25)
      ) {
        if (pinched) throw Error('这些尺寸会导致人体褶皱交叠，请复核量体数据')
        // An optional clearance adjustment must not move a locked tape
        // beyond tolerance. Restore the original blend if there is no room.
        coeff.set(start)
        await forward()
        result = measure(surface, height)
        residual = Math.max(...differences(result.values).map(Math.abs))
      } else if (gaps.length && coeff.some((value, i) => value !== start[i])) {
        bodyRevision = 'openings-v1'
      }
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
      bodyRevision,
    }
    return { mesh, weights, values: result.values, surface }
  }

  const { surface, ...centre } = await fit(defaults)
  hinges = creases(surface, faces)
  const matches =
    map && (await digest(new Uint8Array(buffer)).catch(() => undefined)) === map.template
  probes = matches ? map.probes : openings(surface, faces)
  async function makeSuit(m: Inputs): Promise<MeshData> {
    const error = invalid(m)
    if (error) throw Error(error)
    const count = names.filter((k) => m[k] !== undefined).length
    if (!count) return centre.mesh
    const legacy = count === original.length && original.every((k) => m[k] !== undefined)
    const { mesh } = await fit(m, legacy ? undefined : centre)
    mesh.block = { positions: centre.mesh.positions, values: centre.mesh.values }
    return mesh
  }
  return { makeSuit, probes }
}

export async function createTemplate(buffer: ArrayBuffer, map?: OpeningMap) {
  return (await buildTemplate(buffer, map)).makeSuit
}
