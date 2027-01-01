import type { MeshData } from '../engine/mesh.ts'
import { mask, materialLayer } from './source.ts'
import { pigment, materialUV } from './transfer/pigment.ts'
import { buildPages } from './transfer/cache.ts'
import {
  maxSize,
  nativePrintSize,
  type Source,
  type Size,
  type Rect,
  type Layout,
  type InkMesh,
  type Layer,
} from './plan.ts'
import { rasterize } from './raster.ts'
import regions from '../engine/regions.json' with { type: 'json' }

// Determine the equivalent sheet density per image, accounting for the
// actual surface it paints. A small logo texture cannot cap the other
// panels. Repeated islands may intentionally use the same texels.
type Template = Pick<MeshData, 'uv' | 'index'>
export function materialSize(model: InkMesh, aligned = false, template?: Template): Size {
  const { surface, vertices, textures } = model
  if (!surface || !textures.length) return { width: 3000, height: 4000 }
  const l = textures[0]
  if (
    aligned &&
    textures.length === 1 &&
    l.width * 4 === l.height * 3 &&
    l.width >= 96 &&
    l.width <= maxSize.width
  )
    return { width: l.width, height: l.height }
  const used = new Float64Array(textures.length),
    area = used.slice()
  function det(v: Float32Array, i: number, stride: number) {
    return Math.abs(
      (v[i + stride] - v[i]) * (v[i + 2 * stride + 1] - v[i + 1]) -
        (v[i + 2 * stride] - v[i]) * (v[i + stride + 1] - v[i + 1]),
    )
  }
  function templateArea(f: number) {
    // The preview support extends slightly beyond the outline. Measure
    // against the exact original UV to preserve the density of a re-pack.
    if (!template) return det(vertices, f * 18, 6)
    const { index, uv } = template,
      a = 2 * index[3 * f],
      b = 2 * index[3 * f + 1],
      c = 2 * index[3 * f + 2]
    return Math.abs(
      (uv[b] - uv[a]) * (uv[c + 1] - uv[a + 1]) - (uv[c] - uv[a]) * (uv[b + 1] - uv[a + 1]),
    )
  }
  for (const { start, count, texture: k } of surface.groups) {
    if (k === undefined) continue
    for (let i = start / 3; i < (start + count) / 3; i++) {
      const f = surface.parentOf?.[i] ?? i
      const a = templateArea(f) * (surface.local ? det(surface.local, i * 6, 2) : 1)
      area[k] += a
      used[k] += det(surface.vertices, i * 18, 6)
    }
  }
  let units = 0
  textures.forEach(({ width, height }, k) => {
    if (area[k] > 0) units = Math.max(units, Math.sqrt(((used[k] / area[k]) * width * height) / 12))
  })
  // The smallest draft must still resolve seams between separate materials.
  const n = Math.min(maxSize.width / 3, Math.max(1000, Math.round(units)))
  return { width: 3 * n, height: 4 * n }
}
export async function materialSource(
  paint: Omit<InkMesh, 'textures'> & {
    images: Blob[]
    raster?: Pick<InkMesh, 'vertices' | 'panels' | 'groups'>
  },
  progress?: (n: number) => void,
  aligned = false,
  template?: Template,
): Promise<Source> {
  const { images, raster, ...attributes } = paint
  const textures: Layer[] = []
  let total = 0
  for (const blob of images) {
    const l = await materialLayer(blob)
    total += l.width * l.height
    if (total > 1024 ** 3) throw Error('贴图总像素超过 10 亿，请移除未使用的贴图。')
    textures.push(l)
  }
  let done = 0
  for (const l of textures) {
    const size = l.width * l.height
    l.cache = await buildPages({ width: l.width, height: l.height, layers: [l] }, (v) =>
      progress?.((done + size * v) / total),
    )
    done += size
  }
  const model = { ...(raster ?? attributes), textures, surface: paint.surface }
  return { ...materialSize(model, aligned, template), layers: [], model }
}

function previewMesh(source: Source) {
  const model = source.model!
  if (!model.surface || model.transfer) return model
  const n = model.panels.length
  const transfer = {
    ...pigment(source, undefined, n, true),
    parents: Uint32Array.from({ length: n }, (_, i) => i),
    borders: new Float32Array(),
  }
  const vertices = model.vertices.slice()
  materialUV(vertices, transfer)
  return { ...model, vertices, transfer, textures: [] }
}

export async function inkPainter(source: Source, size: Size, outlines: Layout) {
  const render = await rasterize(previewMesh(source), size)
  const names = Object.keys(regions)
  const entries = Object.entries(outlines)
  async function* crop(box: Rect, key?: string, untrimmed = false) {
    const chosen = key ? entries.filter(([name]) => name === key) : entries
    const paths = chosen.map(([, d]) => d)
    const ids = chosen.map(([name]) => names.indexOf(name) + 1)
    for (let y = box.y; y < box.y + box.height;) {
      const rect = { ...box, y, height: Math.min(128 - (y % 128), box.y + box.height - y) }
      const owner = new Uint8Array(Math.ceil((rect.width * rect.height) / 4) * 4)
      const clip = untrimmed ? owner.fill(255) : mask(paths, rect, size, owner, ids)
      yield { y, height: rect.height, pixels: await render.run(rect, clip, owner) }
      y += rect.height
    }
  }
  return { ...render, crop }
}

// The model viewer needs a single small canonical texture. Render it
// directly, with no temporary PNG encode/decode or full-res CPU atlas.
export async function previewInk(source: Source, progress: (n: number) => void) {
  const size = nativePrintSize(source, 1536)
  const renderer = await inkPainter(source, size, regions)
  const canvas = new OffscreenCanvas(size.width, size.height)
  const ctx = canvas.getContext('2d')!
  try {
    for await (const { pixels, y, height } of renderer.crop(
      { x: 0, y: 0, ...size },
      undefined,
      true,
    )) {
      ctx.putImageData(
        new ImageData(new Uint8ClampedArray(pixels.buffer), size.width, height),
        0,
        y,
      )
      progress((y + height) / size.height)
    }
    return { preview: canvas.transferToImageBitmap(), tiles: {}, onlyCoverage: false }
  } finally {
    renderer.close()
  }
}
