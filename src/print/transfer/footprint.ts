import { wrap } from '../../engine/texture.ts'
import type { MeshData } from '../../engine/mesh.ts'
import type { SurfaceBinding } from '../../engine/surface.ts'
import type { Projection } from './project.ts'
import type { Source, Size } from '../plan.ts'

// The measured colour of a resolved pixel of a bitmap corresponds to
// an area on the original surface. Comparing it with the texel underneath a single
// continuous point counts every sharp edge as a colour substitution.
// Reconstruct its footprint on the CPU from the original mesh and the
// two barycentric coordinates. Never use the renderer’s UV attributes,
// pigment buffer, source preview or pixels from the print being checked.
const samples = [
  [3, 1],
  [7, 3],
  [1, 5],
  [5, 7],
]
const density = 4 * samples.length
const columns = 192,
  rows = 256
const bin = (s: number, size: number) => Math.min(size - 1, Math.max(0, Math.floor(s * size)))

function triangles({ model }: Pick<Projection, 'model'>) {
  const { vertices: v, groups } = model
  const cells = Array.from({ length: columns * rows }, () => [] as number[])
  // Visit the inside first. Reverse draw order breaks ties only when two
  // allowance fragments are equally distant from their source edges.
  for (let g = groups.length - 1; g >= 0; g--) {
    const { start, count } = groups[g]
    for (let i = (start + count) * 6 - 18; i >= start * 6; i -= 18) {
      const x = bin(Math.min(v[i], v[i + 6], v[i + 12]), columns)
      const y = bin(Math.min(v[i + 1], v[i + 7], v[i + 13]), rows)
      const x1 = bin(Math.max(v[i], v[i + 6], v[i + 12]), columns)
      const y1 = bin(Math.max(v[i + 1], v[i + 7], v[i + 13]), rows)
      for (let t = y; t <= y1; t++) for (let s = x; s <= x1; s++) cells[t * columns + s].push(i)
    }
  }
  return cells
}

export function footprints(
  mesh: MeshData,
  mapping: Pick<Projection, 'probes' | 'model'>,
  size: Size,
  center: Float64Array,
  cells = triangles(mapping),
) {
  const { probes, model } = mapping
  const v = model.vertices
  const { borders, parents } = model.transfer!
  const interior = parents.length - borders.length / 4
  const count = probes.length / 2
  // Cover the whole pixel, including at seam probes. Append
  // original design centres for the independent opaque-to-transparent test.
  const uv = new Float64Array(count * density * 2 + center.length)
  const parent = new Uint32Array(count * density)
  const local = new Float32Array(count * density * 2)
  uv.set(center, count * density * 2)
  for (let i = 0; i < count; i++) {
    const u = Math.floor(probes[i * 2] * size.width),
      w = Math.floor(probes[i * 2 + 1] * size.height)
    for (let k = 0; k < density; k++) {
      const [sx, sy] = samples[k % 4]
      const x = (u + ((k >> 2) & 1) * 0.5 + sx / 16) / size.width,
        y = (w + (k >> 3) * 0.5 + sy / 16) / size.height
      const faces = cells[bin(y, rows) * columns + bin(x, columns)]
      let found = false,
        best = Infinity
      for (let j = 0; j < faces.length; j++) {
        const q = faces[j],
          dx = x - v[q],
          dy = y - v[q + 1]
        const a = v[q + 6] - v[q],
          b = v[q + 7] - v[q + 1],
          c = v[q + 12] - v[q],
          d = v[q + 13] - v[q + 1]
        const det = a * d - b * c
        if (!det) continue
        const r = (dx * d - dy * c) / det,
          s = (dy * a - dx * b) / det,
          t = 1 - r - s
        if (Math.min(r, s, t) < -1e-9) continue
        const id = q / 18
        if (id >= interior) {
          const o = (id - interior) * 4
          const dx = (x - borders[o]) * size.width,
            dy = (y - borders[o + 1]) * size.height
          const u = (borders[o + 2] - borders[o]) * size.width
          const w = (borders[o + 3] - borders[o + 1]) * size.height
          const denom = u * u + w * w
          const a = denom ? Math.max(0, Math.min(1, (dx * u + dy * w) / denom)) : 0
          const distance = (dx - a * u) ** 2 + (dy - a * w) ** 2
          if (distance >= best) continue
          best = distance
        }
        const f = parents[id]
        const at = density * i + k
        parent[at] = f
        const m = (local[2 * at] = t * v[q + 2] + r * v[q + 8] + s * v[q + 14])
        const n = (local[2 * at + 1] = t * v[q + 3] + r * v[q + 9] + s * v[q + 15])
        const idx = mesh.index
        for (let h = 0; h < 2; h++) {
          uv[2 * at + h] =
            (1 - m - n) * mesh.uv[2 * idx[f * 3] + h] +
            m * mesh.uv[2 * idx[f * 3 + 1] + h] +
            n * mesh.uv[2 * idx[f * 3 + 2] + h]
        }
        found = true
        if (id < interior) break
      }
      if (!found) throw Error('印花像素超出裁片，请提高分辨率或增加缝份。')
    }
  }
  return { uv, parent, local, count }
}
type Footprint = ReturnType<typeof footprints>
const linear = Float64Array.from({ length: 256 }, (_, i) =>
  i <= 10 ? i / 255 / 12.92 : ((i / 255 + 0.055) / 1.055) ** 2.4,
)
const channel = (v: number) =>
  Math.round(
    255 * Math.min(1, Math.max(0, v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055)),
  )

export function resolvePixels(texels: Uint8Array, count: number) {
  if (texels.length < 4 * density * count) throw Error('回贴样点不足。')
  const pixels = new Uint8Array(4 * count)
  for (let j = 0; j < count; j++) {
    let alpha = 0,
      red = 0,
      green = 0,
      blue = 0
    const end = 4 * density * (j + 1)
    for (let i = end - 4 * density; i < end; i += 4) {
      const a = texels[i + 3]
      alpha += a
      red += a * texels[i]
      green += a * texels[i + 1]
      blue += a * texels[i + 2]
    }
    if (!alpha) continue
    pixels[4 * j] = Math.round(red / alpha)
    pixels[4 * j + 1] = Math.round(green / alpha)
    pixels[4 * j + 2] = Math.round(blue / alpha)
    pixels[4 * j + 3] = Math.round(alpha / density)
  }
  return { pixels, points: texels.subarray(4 * density * count) }
}

type Read = (
  source: Source,
  coords: Float64Array,
  progress: (n: number) => void,
) => Promise<Uint8Array>
export async function referencePixels(
  mesh: MeshData,
  source: Source,
  projection: Pick<Projection, 'model' | 'probes'>,
  size: Size,
  center: Float64Array,
  bary: number[][],
  read: Read,
  progress: (n: number) => void,
  binding?: SurfaceBinding,
) {
  // Bound memory independently of print size and sample density. Reuse
  // the spatial index, and check the original sub-pixel centres once.
  const cells = triangles(projection)
  const material = indexMaterials(source, mesh.index.length / 3, binding)
  const total = projection.probes.length / 2
  const pixels = new Uint8Array(4 * total)
  const points = new Uint8Array(2 * center.length)
  const chunk = 32768
  for (let i = 0; i < total; i += chunk) {
    const end = Math.min(total, i + chunk)
    const probes = projection.probes.subarray(2 * i, 2 * end)
    const footprint = footprints(
      mesh,
      { model: projection.model, probes },
      size,
      i ? new Float64Array() : center,
      cells,
    )
    const texels = await materialSamples(
      source,
      footprint,
      bary,
      read,
      (v) => progress((i + (end - i) * v) / total),
      material,
    )
    const block = resolvePixels(texels, footprint.count)
    pixels.set(block.pixels, 4 * i)
    if (!i) points.set(block.points)
    progress(end / total)
  }
  return { pixels, points }
}

// Source topology, texture ids and wrap modes are shared by every chunk.
// Keep one compact list of children per original parent. Iteration order
// matches the GLB even when two children touch a probe on a shared edge.
function indexMaterials(source: Source, faces: number, binding?: SurfaceBinding) {
  const model = source.model
  if (!model && !binding) return
  const textures = model?.textures ?? []
  const surface =
    model?.surface ??
    (binding && {
      ...binding,
      groups: [
        { start: 0, count: binding.vertices.length / 6, texture: undefined, wrap: undefined },
      ],
    })
  if (!surface) throw Error('未找到原模型的材质信息。')
  const { vertices: v, groups } = surface
  const byTexture = new Int32Array(v.length / 18).fill(-1),
    address = new Uint8Array(v.length / 18)
  for (const g of groups) {
    byTexture.fill(g.texture ?? -1, g.start / 3, (g.start + g.count) / 3)
    address.fill(g.wrap ?? 0, g.start / 3, (g.start + g.count) / 3)
  }
  let children
  if (surface.parentOf) {
    const offsets = new Uint32Array(faces + 1)
    const ids = new Uint32Array(surface.parentOf.length)
    for (const f of surface.parentOf) offsets[f + 1]++
    for (let i = 1; i < offsets.length; i++) offsets[i] += offsets[i - 1]
    const cursor = offsets.slice()
    surface.parentOf.forEach((f, i) => {
      ids[cursor[f]++] = i
    })
    children = { offsets, ids }
  }
  return { surface, textures, byTexture, address, children }
}

async function materialSamples(
  source: Source,
  footprint: Footprint,
  bary: number[][],
  read: Read,
  progress: (n: number) => void,
  material: ReturnType<typeof indexMaterials>,
) {
  if (!material) return read(source, footprint.uv, progress)
  const { surface, textures, byTexture, address } = material
  const v = surface.vertices
  const { triangle, weights } = sourceTriangles(footprint, material, bary)
  const pixels = new Uint8Array(triangle.length * 4)
  // Count once, then read only the samples used by each material. Rebuild
  // UVs from the imported GLB, independently of the transfer shader.
  const offsets = new Uint32Array(textures.length + 2)
  for (const f of triangle) offsets[byTexture[f] + 2]++
  for (let k = 1; k < offsets.length; k++) offsets[k] += offsets[k - 1]
  const cursors = offsets.slice(),
    order = new Uint32Array(triangle.length)
  for (let i = 0; i < triangle.length; i++) order[cursors[byTexture[triangle[i]] + 1]++] = i
  for (let k = -1; k < textures.length; k++) {
    const layer = textures[k],
      start = offsets[k + 1],
      end = offsets[k + 2]
    if (start === end) continue
    let raw: Uint8Array | undefined
    if (layer) {
      const points = new Float64Array((end - start) * 2)
      for (let j = start; j < end; j++) {
        const i = order[j],
          f = triangle[i],
          a = weights[2 * i],
          b = weights[2 * i + 1]
        for (let c = 0; c < 2; c++) {
          const base = f * 18 + c
          const value = (1 - a - b) * v[base] + a * v[base + 6] + b * v[base + 12]
          points[2 * (j - start) + c] = Math.min(
            1 - Number.EPSILON,
            wrap(value, c ? address[f] >> 2 : address[f] & 3),
          )
        }
      }
      raw = await read({ width: layer.width, height: layer.height, layers: [layer] }, points, (t) =>
        progress((k + t) / textures.length),
      )
    }
    for (let j = start; j < end; j++) {
      const i = order[j],
        f = triangle[i],
        a = weights[2 * i],
        b = weights[2 * i + 1]
      for (let d = 0; d < 4; d++) {
        const base = f * 18 + 2 + d
        const tint = (1 - a - b) * v[base] + a * v[base + 6] + b * v[base + 12]
        const texel = raw?.[4 * (j - start) + d] ?? 255
        pixels[4 * i + d] = d === 3 ? Math.round(tint * texel) : channel(tint * linear[texel])
      }
    }
  }
  return pixels
}

function sourceTriangles(
  footprint: Footprint,
  material: NonNullable<ReturnType<typeof indexMaterials>>,
  bary: number[][],
) {
  const { parent, local, uv } = footprint
  const triangle = new Uint32Array(uv.length / 2),
    weights = new Float32Array(uv.length)
  const {
    surface: { local: xy },
    children,
  } = material
  for (let i = 0; i < triangle.length; i++) {
    const j = i - parent.length
    const p = j < 0 ? parent[i] : Math.floor(j / bary.length)
    const a = j < 0 ? local[2 * i] : bary[j % bary.length][0],
      b = j < 0 ? local[2 * i + 1] : bary[j % bary.length][1]
    if (!children || !xy) {
      triangle[i] = p
      weights[2 * i] = a
      weights[2 * i + 1] = b
      continue
    }
    let found = false
    for (let j = children.offsets[p]; j < children.offsets[p + 1]; j++) {
      const f = children.ids[j]
      const o = 6 * f
      const u = xy[o + 2] - xy[o],
        v = xy[o + 3] - xy[o + 1],
        r = xy[o + 4] - xy[o],
        s = xy[o + 5] - xy[o + 1]
      const x = a - xy[o],
        y = b - xy[o + 1],
        d = u * s - v * r
      const m = (x * s - y * r) / d,
        n = (u * y - v * x) / d
      if (Math.min(m, n, 1 - m - n) < -1e-5) continue
      triangle[i] = f
      weights[2 * i] = m
      weights[2 * i + 1] = n
      found = true
      break
    }
    if (!found) throw Error('模型细分后存在未覆盖的图案。')
  }
  return { triangle, weights }
}
