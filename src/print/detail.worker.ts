import { inkPainter } from './ink.ts'
import type { Source, Rect, Size } from './plan.ts'
import regions from '../engine/regions.json' with { type: 'json' }

// One painter at a time: the staging buffer cannot be mapped twice and
// hundreds of small pan/zoom requests must not accumulate GPU devices.
type Tile = { id: string; rect: Rect; size: Size }
let source: Source
let painter: Awaited<ReturnType<typeof inkPainter>> | undefined
let resolution = 0
async function draw({ id, rect, size }: Tile) {
  if (!painter || resolution !== size.width) {
    painter?.close()
    painter = undefined
    painter = await inkPainter(source, size, regions)
    resolution = size.width
  }
  const tile = new OffscreenCanvas(rect.width, rect.height)
  const ctx = tile.getContext('2d')!
  for await (const { y, height, pixels } of painter.crop(rect)) {
    ctx.putImageData(
      new ImageData(new Uint8ClampedArray(pixels.buffer), rect.width, height),
      0,
      y - rect.y,
    )
  }
  const bitmap = tile.transferToImageBitmap()
  self.postMessage({ id, bitmap }, { transfer: [bitmap] })
}
let queue = Promise.resolve()
self.onmessage = ({ data }: MessageEvent<Tile | { source: Source }>) => {
  if ('source' in data) {
    source = data.source
    return
  }
  queue = queue.then(() => draw(data)).catch(() => self.postMessage({ id: data.id }))
}
