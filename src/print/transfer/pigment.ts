import type { SurfaceBinding } from '../../engine/surface.ts'
import type { Source, InkMesh } from '../plan.ts'

// One compact array per parent triangle. Evaluate the original per-corner
// colours in the parent simplex at the actual print sample, including when
// only one side of a subdivided edge was refined by the design tool.
export const record = 19
export function pigment(source: Source, binding: SurfaceBinding | undefined, count: number) {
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
    if (!offsets[j]) throw Error('设计没有覆盖整件衣服。')
    offsets[j] += offsets[j - 1]
  }
  const groups: InkMesh['groups'] = model.surface?.groups ?? [{ start: 0, count: total * 3 }]
  const pigments = new Float32Array(record * total)
  const cursors = offsets.slice()
  for (const { start, count: n, texture } of groups) {
    for (let j = start / 3; j < (start + n) / 3; j++) {
      const a = cursors[parentOf?.[j] ?? j]++ * record
      for (let k = 0; k < 3; k++) {
        pigments[a + k * 2] = local?.[j * 6 + 2 * k] ?? Number(k === 1)
        pigments[a + k * 2 + 1] = local?.[j * 6 + 2 * k + 1] ?? Number(k === 2)
        for (let c = 0; c < 4; c++) pigments[a + 6 + k * 4 + c] = v[18 * j + k * 6 + 2 + c]
      }
      pigments[a + 18] = texture === undefined ? 0 : texture + 1
    }
  }
  const bitmaps = model.textures.map((l) => ({ width: l.width, height: l.height, layers: [l] }))
  return { offsets, pigments, bitmaps }
}
