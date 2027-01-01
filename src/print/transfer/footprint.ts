import { wrap } from '../../engine/texture.ts'
import type { MeshData } from '../../engine/mesh.ts'
import type { SurfaceBinding } from '../../engine/surface.ts'
import type { Projection } from './project.ts'
import type { Source, Size } from '../plan.ts'

// The measured colour of a resolved pixel of a bitmap corresponds to
// four source texels. Comparing it with the texel underneath a single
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
) {
  const { probes, model } = mapping
  const v = model.vertices,
    cells = triangles(mapping)
  const { borders, parents } = model.transfer!
  const interior = parents.length - borders.length / 4
  const count = probes.length / 2
  // The four samples cover all pixels, including the seam probes. Append
  // original design centres for the independent opaque-to-transparent test.
  const uv = new Float64Array(count * 8 + center.length)
  const parent = new Uint32Array(count * 4)
  const local = new Float32Array(count * 8)
  uv.set(center, count * 8)
  for (let i = 0; i < count; i++) {
    const u = Math.floor(probes[i * 2] * size.width),
      w = Math.floor(probes[i * 2 + 1] * size.height)
    for (let k = 0; k < 4; k++) {
      const x = (u + samples[k][0] / 8) / size.width,
        y = (w + samples[k][1] / 8) / size.height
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
        const at = 4 * i + k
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
  const pixels = new Uint8Array(4 * count)
  for (let j = 0; j < count; j++) {
    const i = 16 * j
    const a = texels[i + 3],
      b = texels[i + 7],
      c = texels[i + 11],
      d = texels[i + 15]
    const alpha = a + b + c + d
    if (!alpha) continue
    for (let l = 0; l < 3; l++)
      pixels[4 * j + l] = Math.round(
        (a * texels[i + l] +
          b * texels[i + 4 + l] +
          c * texels[i + 8 + l] +
          d * texels[i + 12 + l]) /
          alpha,
      )
    pixels[4 * j + 3] = Math.round(alpha / 4)
  }
  return { pixels, points: texels.subarray(count * 16) }
}

type Read = (
  source: Source,
  coords: Float64Array,
  progress: (n: number) => void,
) => Promise<Uint8Array>
export async function referencePixels(
  mesh: MeshData,
  source: Source,
  projection: Projection,
  size: Size,
  center: Float64Array,
  bary: number[][],
  read: Read,
  progress: (n: number) => void,
  binding?: SurfaceBinding,
) {
  const footprint = footprints(mesh, projection, size, center)
  const { uv, count } = footprint
  const model = source.model
  if (!model && !binding) return resolvePixels(await read(source, uv, progress), count)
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
  const { triangle, weights } = sourceTriangles(footprint, surface, bary)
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
  return resolvePixels(pixels, count)
}

function sourceTriangles(
  footprint: Footprint,
  surface: NonNullable<NonNullable<Source['model']>['surface']>,
  bary: number[][],
) {
  const { parent, local, uv } = footprint
  const triangle = new Uint32Array(uv.length / 2),
    weights = new Float32Array(uv.length)
  const { parentOf, local: xy } = surface
  const byParent: Array<number[]> = []
  if (parentOf) parentOf.forEach((p, i) => (byParent[p] ??= []).push(i))
  for (let i = 0; i < triangle.length; i++) {
    const j = i - parent.length
    const p = j < 0 ? parent[i] : Math.floor(j / bary.length)
    const a = j < 0 ? local[2 * i] : bary[j % bary.length][0],
      b = j < 0 ? local[2 * i + 1] : bary[j % bary.length][1]
    if (!parentOf || !xy) {
      triangle[i] = p
      weights[2 * i] = a
      weights[2 * i + 1] = b
      continue
    }
    let found = false
    for (const f of byParent[p]) {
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
