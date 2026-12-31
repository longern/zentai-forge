import { fits, type Job, type Rect } from './plan.ts'
import type { Bytes } from './png.ts'

// Sampling always uses full-atlas coordinates. Never restart a filter at a
// crop edge. Only native pixels and area reduction are supported.
function requireReduction(job: Pick<Job, 'source' | 'size'>) {
  if (!fits({ width: job.source.width, height: job.source.height }, job.size))
    throw Error('禁止放大位图。')
}
export const blockRows = 128
export const inputRows = 192
type Window = { pixels: Bytes; first: number; rect: Rect; mask: Bytes }
export function cpu(
  job: Pick<Job, 'source' | 'size'>,
  { pixels, first, rect: r, mask }: Window,
): Bytes {
  requireReduction(job)
  const out = new Uint8Array(r.width * r.height * 4)
  const { width, height } = job.source,
    rx = width / job.size.width,
    ry = height / job.size.height
  for (let j = 0, t = 0; j < r.height; j++) {
    const y0 = (j + r.y) * ry,
      y1 = Math.min(height, (j + r.y + 1) * ry)
    for (let i = 0; i < r.width; i++, t++) {
      if (!mask[t]) continue
      const x0 = (i + r.x) * rx,
        x1 = Math.min(width, (i + r.x + 1) * rx)
      let a = 0,
        red = 0,
        green = 0,
        blue = 0
      for (let y = Math.floor(y0); y < y1; y++)
        for (let x = Math.floor(x0); x < x1; x++) {
          const p = ((y - first) * width + x) * 4
          const w =
            (Math.min(x1, x + 1) - Math.max(x0, x)) *
            (Math.min(y1, y + 1) - Math.max(y0, y)) *
            pixels[p + 3]
          a += w
          red += w * pixels[p]
          green += w * pixels[p + 1]
          blue += w * pixels[p + 2]
        }
      if (a) {
        out[4 * t] = Math.round(red / a)
        out[4 * t + 1] = Math.round(green / a)
        out[4 * t + 2] = Math.round(blue / a)
        out[4 * t + 3] = Math.min(mask[t], Math.round(a / ((x1 - x0) * (y1 - y0))))
      }
    }
  }
  return out
}
