import type { Source, Size, Rect, Layout, InkMesh } from './plan.ts'
import { directInk } from './plan.ts'
import { mask, inspect, bands } from './source.ts'
import { rasterize } from './raster.ts'
import { cpu, blockRows, inputRows } from './resample.ts'
import regions from '../engine/regions.json' with { type: 'json' }

export async function materialSource(
  paint: Omit<InkMesh, 'textures'> & { images: Blob[]; raster?: Omit<InkMesh, 'textures'> },
): Promise<Source> {
  const { images, raster, ...attributes } = paint
  const textures = []
  for (const blob of images) textures.push((await inspect(blob, false)).layers[0])
  const width = textures.length ? Math.min(...textures.map((l) => l.width)) : 3000
  const height = textures.length ? Math.min(...textures.map((l) => l.height)) : 4000
  return {
    width,
    height,
    layers: [],
    model: { ...(raster ?? attributes), textures, surface: paint.surface },
  }
}

export async function inkPainter(source: Source, size: Size, outlines: Layout) {
  const model = source.model!
  const render = await rasterize(model, size)
  const names = Object.keys(regions)
  const entries = Object.entries(outlines)
  const ratio = Math.max(1, ...model.textures.map((l) => l.height / size.height))
  const step = Math.max(1, Math.min(blockRows, Math.floor((inputRows - 4) / ratio)))
  async function* crop(box: Rect, key?: string, untrimmed = false) {
    const chosen = key ? entries.filter(([name]) => name === key) : entries
    const paths = chosen.map(([, d]) => d)
    const ids = chosen.map(([name]) => names.indexOf(name) + 1)
    const readers = model.textures.map((layer) => ({
      layer,
      stream: bands({ width: layer.width, height: layer.height, layers: [layer] }, blockRows),
      queue: [] as { y: number; height: number; pixels: Uint8Array }[],
    }))
    try {
      for (let y = box.y; y < box.y + box.height;) {
        const rect = {
          ...box,
          y,
          height: Math.min(step, blockRows - (y % blockRows), box.y + box.height - y),
        }
        const owner = new Uint8Array(Math.ceil((rect.width * rect.height) / 4) * 4)
        // The 3D preview needs the untrimmed UV surface. Every print
        // goes through the unchanged, independently rasterized cut path.
        const clip = untrimmed
          ? new Uint8Array(owner.length).fill(255)
          : mask(paths, rect, size, owner, ids)
        if (untrimmed) owner.fill(255)
        const colors = []
        for (const { layer, stream, queue } of readers) {
          const scale = layer.height / size.height
          const first = Math.floor(y * scale),
            last = Math.ceil((y + rect.height) * scale)
          while (queue.length && queue[0].y + queue[0].height <= first) queue.shift()
          while (!queue.length || queue.at(-1)!.y + queue.at(-1)!.height < last) {
            const next = await stream.next()
            if (next.done) throw Error('材质贴图不完整。')
            if (next.value.y + next.value.height > first) queue.push(next.value)
          }
          const stride = layer.width * 4
          const pixels = new Uint8Array((last - first) * stride)
          for (const row of queue) {
            const from = Math.max(first, row.y),
              to = Math.min(last, row.y + row.height)
            pixels.set(
              row.pixels.subarray((from - row.y) * stride, (to - row.y) * stride),
              (from - first) * stride,
            )
          }
          const bitmap = {
            size,
            source: { width: layer.width, height: layer.height, layers: [layer] },
          }
          colors.push(
            cpu(bitmap, { pixels, first, rect, mask: new Uint8Array(clip.length).fill(255) }),
          )
        }
        yield {
          y: rect.y,
          height: rect.height,
          pixels: await render.run(rect, colors, clip, owner),
        }
        y += rect.height
      }
    } finally {
      for (const { stream } of readers) await stream.return(undefined)
    }
  }
  return { ...render, crop }
}

// Downscaled preview is never a print input. A scanline stream avoids
// constructing a whole production image even for very large maps.
async function canvasFor(source: Source, size: Size) {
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
    }
    return canvas
  } finally {
    renderer.close()
  }
}

export async function previewInk(source: Source) {
  const size = directInk(source)
    ? { width: source.width, height: source.height }
    : { width: Math.min(3000, source.width), height: Math.min(4000, source.height) }
  const canvas = await canvasFor(source, size)
  return inspect(await canvas.convertToBlob({ type: 'image/png' }), false)
}
