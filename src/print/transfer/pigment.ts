import type { SurfaceBinding } from '../../engine/surface.ts'
import type { Source, InkMesh } from '../plan.ts'

// One compact array per parent triangle. Evaluate the original per-corner
// colours in the parent simplex at the actual print sample, including when
// only one side of a subdivided edge was refined by the design tool.
// local XY × 3, corner RGBA × 3, texture id, wrap modes, material UV × 3
export const record = 26
export function pigment(
  source: Source,
  binding: SurfaceBinding | undefined,
  count: number,
  preview = false,
) {
  const model = source.model
  if (!model)
    return { bitmaps: [source], offsets: new Uint32Array(1), pigments: new Float32Array(1) }
  const art = model.surface ?? binding
  if (!art) throw Error('模型缺少原始设计面，无法转印。')
  const { vertices: v, parentOf, local } = art
  const total = v.length / 18
  const offsets = new Uint32Array(count + 1)
  for (let j = 0; j < total; j++) offsets[(parentOf?.[j] ?? j) + 1]++
  for (let j = 1; j <= count; j++) {
    if (!preview && !offsets[j]) throw Error('设计没有覆盖整件衣服。')
    offsets[j] += offsets[j - 1]
  }
  const groups: InkMesh['groups'] = model.surface?.groups ?? [{ start: 0, count: total * 3 }]
  const pigments = new Float32Array(record * total)
  let plain = !!model.surface
  const cursors = offsets.slice()
  for (const { start, count: n, texture, wrap } of groups) {
    for (let j = start / 3; j < (start + n) / 3; j++) {
      const f = parentOf?.[j] ?? j
      if (texture === undefined || offsets[f + 1] - offsets[f] !== 1) plain = false
      const a = cursors[f]++ * record
      for (let k = 0; k < 3; k++) {
        pigments[a + k * 2] = local?.[j * 6 + 2 * k] ?? Number(k === 1)
        pigments[a + k * 2 + 1] = local?.[j * 6 + 2 * k + 1] ?? Number(k === 2)
        pigments[a + 20 + k * 2] = v[18 * j + k * 6]
        pigments[a + 21 + k * 2] = v[18 * j + k * 6 + 1]
        for (let c = 0; c < 4; c++) {
          const value = v[18 * j + k * 6 + 2 + c]
          if (value !== 1) plain = false
          pigments[a + 6 + k * 4 + c] = value
        }
      }
      pigments[a + 19] = wrap ?? 0
      pigments[a + 18] = texture === undefined ? 0 : texture + 1
    }
  }
  const bitmaps = model.textures.map((l) => ({ width: l.width, height: l.height, layers: [l] }))
  return { offsets, pigments, bitmaps, plain }
}

// One original face per parent is by far the common case. Compose its
// affine map just once, at the corners of the body/cloth intersection.
// A subdivided parent can change material inside an intersection, so its
// actual child is selected in the fragment shader instead.
export function materialUV(
  v: Float32Array,
  { offsets, pigments: p, parents, bitmaps }: NonNullable<InkMesh['transfer']>,
) {
  if (offsets.length === 1 || !bitmaps.length) return
  for (let f = 0; f < parents.length; f++) {
    const id = parents[f],
      t = offsets[id]
    if (t + 1 !== offsets[id + 1]) continue
    const i = t * record
    if (p[i + 18] === 0) continue
    const a = p[i + 2] - p[i],
      b = p[i + 3] - p[i + 1],
      c = p[i + 4] - p[i],
      d = p[i + 5] - p[i + 1]
    const det = a * d - b * c
    if (!det) throw Error('贴图对应的原面退化。')
    for (let j = 18 * f; j < 18 * f + 18; j += 6) {
      const x = v[j + 2] - p[i],
        y = v[j + 3] - p[i + 1]
      const m = (x * d - y * c) / det,
        n = (y * a - x * b) / det
      for (let l = 0; l < 2; l++) {
        const q = i + 20 + l
        v[j + 4 + l] = (1 - m - n) * p[q] + m * p[q + 2] + n * p[q + 4]
      }
    }
  }
}
