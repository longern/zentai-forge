import { bands } from './source.ts'
import { tileSize, levels, type Source, type Tiles } from './plan.ts'

// Build only the high-resolution levels. The smallest level doubles as
// the lightweight texture for the 3D view. Tiles stay local to this design.
export async function pyramid(source: Source, progress: (n: number) => void, preserveAlpha = false) {
  const depth = levels(source),
    factor = 2 ** depth,
    tiles: Tiles = {}
  const preview = new OffscreenCanvas(
    Math.ceil(source.width / factor),
    Math.ceil(source.height / factor),
  )
  const base = preview.getContext('2d')!
  base.fillStyle = 'white'
  if (!preserveAlpha) base.fillRect(0, 0, preview.width, preview.height)
  const block = new OffscreenCanvas(tileSize, tileSize)
  const ctx = block.getContext('2d')!
  const pending = new Map<string, OffscreenCanvas>()
  for await (const { y, height, pixels } of bands(source, tileSize)) {
    const rgba = new ImageData(new Uint8ClampedArray(pixels.buffer), source.width, height)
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
          .getContext('2d')!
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
          tiles[id] = await tile.convertToBlob({ type: 'image/png' })
          tile.width = 1
          pending.delete(id)
        }
      }
    }
    progress((y + height) / source.height)
  }
  return { tiles, preview: preview.transferToImageBitmap() }
}
