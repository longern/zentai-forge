import { pageBuilder } from './transfer/cache.ts'
import { bands, matchesUVMask } from './source.ts'
import { tileSize, levels, type Source, type Size, type Tiles } from './plan.ts'

// Build only the high-resolution levels. The smallest level doubles as
// the lightweight texture for the 3D view. Tiles stay local to this design.
export async function pyramid(
  source: Source,
  progress: (n: number) => void,
  preserveAlpha = false,
) {
  const sink = pyramidSink(source, preserveAlpha)
  // An aligned GLB needs its true alpha in the design view and the same
  // full-resolution page cache as a standalone UV image.
  const cache = pageBuilder(source)
  let onlyCoverage = true
  for await (const { y, height, pixels } of bands(source, tileSize)) {
    if (onlyCoverage) onlyCoverage = matchesUVMask(source, y, height, pixels)
    cache.add(y, height, pixels)
    await sink.add(y, height, pixels)
    progress((y + height) / source.height)
  }
  source.cache = cache.finish()
  return { ...sink.finish(), onlyCoverage }
}

// Supply decoded print strips directly. The viewer must zoom into the
// file the printer receives, never re-render the design in another UV.
export function pyramidSink(source: Size, preserveAlpha = false) {
  const depth = levels(source),
    factor = 2 ** depth,
    tiles: Tiles = {}
  const preview = new OffscreenCanvas(
    Math.ceil(source.width / factor),
    Math.ceil(source.height / factor),
  )
  const base = preview.getContext('2d', { willReadFrequently: true })!
  base.fillStyle = 'white'
  if (!preserveAlpha) base.fillRect(0, 0, preview.width, preview.height)
  const block = new OffscreenCanvas(tileSize, tileSize)
  const ctx = block.getContext('2d', { willReadFrequently: true })!
  const pending = new Map<string, OffscreenCanvas>()
  async function add(y: number, height: number, pixels: Uint8Array<ArrayBuffer>) {
    // Overlap tile encoding with row assembly, bounded to a few 1 MiB
    // canvases. No full-size intermediate or alternate source for proof.
    const encoding: Promise<void>[] = []
    const rgba = new ImageData(
      new Uint8ClampedArray(pixels.buffer, pixels.byteOffset, pixels.byteLength),
      source.width,
      height,
    )
    for (let x = 0; x < source.width; x += tileSize) {
      const w = Math.min(tileSize, source.width - x)
      ctx.putImageData(rgba, -x, 0, x, 0, w, height)
      base.drawImage(block, 0, 0, w, height, x / factor, y / factor, w / factor, height / factor)
      for (let level = depth; level > 0; level--) {
        const step = 2 ** (depth - level),
          span = tileSize * step
        const col = Math.floor(x / span),
          row = Math.floor(y / span)
        const id = [level, col, row].join('/')
        let tile = pending.get(id)
        if (!tile) {
          tile = new OffscreenCanvas(
            Math.min(tileSize, Math.ceil((source.width - col * span) / step)),
            Math.min(tileSize, Math.ceil((source.height - row * span) / step)),
          )
          pending.set(id, tile)
        }
        tile
          .getContext('2d', { willReadFrequently: true })!
          .drawImage(
            block,
            0,
            0,
            w,
            height,
            (x % span) / step,
            (y % span) / step,
            w / step,
            height / step,
          )
        if (
          (x + w === source.width || (x + w) % span === 0) &&
          (y + height === source.height || (y + height) % span === 0)
        ) {
          const ready = tile
          pending.delete(id)
          encoding.push(
            ready.convertToBlob({ type: 'image/png' }).then((blob) => {
              tiles[id] = blob
              ready.width = 1
            }),
          )
          if (encoding.length >= 3) await Promise.all(encoding.splice(0))
        }
      }
    }
    await Promise.all(encoding)
  }
  return { add, finish: () => ({ tiles, preview: preview.transferToImageBitmap() }) }
}
