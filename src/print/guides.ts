import { width, height } from '../engine/atlas.ts'
import { traces, traceKinds, type TraceKind } from '../cut/traces.ts'
import { encode, type Bytes } from './png.ts'
import type { Lines } from './transfer/layout.ts'
import type { Size } from './plan.ts'

export type GuideMode = 'off' | 'outline' | 'visible' | 'all'
const colors = { visible: '#007aa9', marks: '#ce2674', inferred: '#c56800' }
export function guidePaths(lines?: Lines) {
  if (lines)
    return [
      { kind: 'visible' as const, path: new Path2D(Object.values(lines.net).join(' ')) },
      { kind: 'marks' as const, path: new Path2D(Object.values(lines.cut).join(' ')) },
    ]
  return traceKinds.map((kind) => ({
    kind,
    path: new Path2D(
      Object.values(traces)
        .map((p) => p[kind] ?? '')
        .join(' '),
    ),
  }))
}
export function drawGuides(
  ctx: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D,
  paths: { kind: TraceKind; path: Path2D }[],
  inferred: boolean,
  stroke: number,
  halo = false,
) {
  ctx.save()
  ctx.lineJoin = ctx.lineCap = 'round'
  for (const { kind, path } of paths) {
    if (kind === 'inferred' && !inferred) continue
    ctx.setLineDash(kind === 'inferred' ? [Math.max(5, stroke * 3), Math.max(3, stroke * 2)] : [])
    const line = kind === 'marks' ? 1.6 * stroke : stroke
    if (halo) {
      ctx.lineWidth = line * 2.1
      ctx.strokeStyle = 'rgba(255,255,255,.85)'
      ctx.stroke(path)
    }
    ctx.strokeStyle = colors[kind]
    ctx.lineWidth = line
    ctx.stroke(path)
  }
  ctx.restore()
}

// Transparent registration layer only. Tile both axes so 18k exports never
// allocate a full-size canvas. This stream never enters print verification.
export async function guideFile(
  size: Size,
  cm: number,
  inferred: boolean,
  progress: (n: number) => void,
  lines?: Lines,
) {
  const paths = guidePaths(lines)
  const strip = new OffscreenCanvas(Math.min(3072, size.width), 96)
  const g = strip.getContext('2d', { willReadFrequently: true })!
  const sx = size.width / width,
    sy = size.height / height
  async function* bands() {
    for (let y = 0; y < size.height; y += strip.height) {
      const h = Math.min(strip.height, size.height - y)
      const out = new Uint8Array(size.width * h * 4)
      for (let x = 0; x < size.width; x += strip.width) {
        const w = Math.min(strip.width, size.width - x)
        g.resetTransform()
        g.clearRect(0, 0, strip.width, strip.height)
        g.setTransform(sx, 0, 0, sy, -x, -y)
        drawGuides(g, paths, inferred, Math.max(1 / sx, lines?.cut ? (0.3 * 120) / cm : 0.4))
        const data = g.getImageData(0, 0, w, h).data
        for (let j = 0; j < h; j++)
          out.set(data.subarray(j * w * 4, (j + 1) * w * 4), 4 * (j * size.width + x))
      }
      yield out
      progress((y + h) / size.height)
    }
  }
  const data: Bytes[] = []
  for await (const bytes of encode(
    size.width,
    size.height,
    Math.round((size.width * 100) / cm),
    bands(),
  ))
    data.push(bytes)
  return new Blob(data, { type: 'image/png' })
}
