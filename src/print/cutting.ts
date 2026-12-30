import type { CuttingPlan, XY } from '../simulation/sewn/allowance.ts'
import { encode, type Bytes } from './png.ts'

// Keep paths in mm until the final raster. Never use the studio thumbnail
// or a rescaled guide as the print source.
export function polyline(points: XY[]) {
  const path = new Path2D()
  points.forEach(([x, y], i) => (i ? path.lineTo(x, y) : path.moveTo(x, y)))
  path.closePath()
  return path
}

export function allowanceBand(net: XY[], cut: XY[]) {
  const shape = polyline(cut)
  shape.addPath(polyline(net))
  return shape
}

function ink(plan: CuttingPlan) {
  const cuts = new Path2D(),
    sewn = new Path2D()
  const draw = (points: XY[], [x, y]: XY) => polyline(points.map(([u, v]) => [x + u, y + v]))
  let top = Infinity
  for (const part of plan.pieces) {
    cuts.addPath(draw(part.cut, part.shift))
    sewn.addPath(draw(part.net, part.shift))
    for (const [, y] of part.cut) top = Math.min(top, y + part.shift[1])
  }
  return (g: OffscreenCanvasRenderingContext2D) => {
    g.lineJoin = 'round'
    g.lineCap = 'butt'
    g.lineWidth = 0.4
    g.strokeStyle = '#16283c'
    g.setLineDash([])
    g.stroke(cuts)
    g.setLineDash([2, 1])
    g.strokeStyle = '#0069c7'
    g.stroke(sewn)
    g.setLineDash([])
    if (top >= 24 && plan.sheetMm[0] > 370) {
      g.beginPath()
      g.moveTo(12, 14)
      g.lineTo(112, 14)
      for (let i = 0; i <= 10; i++) {
        g.moveTo(12 + 10 * i, i % 5 ? 12 : 10)
        g.lineTo(12 + 10 * i, 16)
      }
      g.strokeStyle = '#16283c'
      g.stroke()
      g.fillStyle = '#16283c'
      g.font = '5px system-ui, sans-serif'
      g.fillText(
        '100 mm     数字试样   /   缝份 ' +
          plan.widthMm +
          ' mm   /   实线裁剪   ·   虚线缝合   /   不含印花',
        121,
        15,
      )
    }
  }
}

export async function cuttingPNG(
  plan: CuttingPlan,
  progress: (part: number) => void,
  signal: AbortSignal,
) {
  if (plan.problems.length) throw Error('裁剪排料未通过，无法导出')
  const ppm = 10000,
    px = ppm / 1000
  const [w, h] = plan.sheetMm.map((s) => Math.round(s * px))
  if (w < 1 || h < 1 || w > 48000 || h > 64000) throw Error('超出试样图幅范围')
  const stroke = ink(plan)
  const tw = Math.min(4096, w),
    th = Math.min(128, h)
  const canvas = new OffscreenCanvas(tw, th)
  const g = canvas.getContext('2d', { willReadFrequently: true })!
  async function* rows() {
    let start = performance.now()
    for (let v = 0; v < h; v += th) {
      signal.throwIfAborted()
      const height = Math.min(th, h - v)
      const data = new Uint8Array(w * height * 4)
      for (let u = 0; u < w; u += tw) {
        const width = Math.min(tw, w - u)
        g.resetTransform()
        g.clearRect(0, 0, tw, th)
        g.setTransform(px, 0, 0, px, -u, -v)
        stroke(g)
        const tile = g.getImageData(0, 0, width, height).data
        for (let j = 0; j < height; j++)
          data.set(tile.subarray(4 * j * width, 4 * (j + 1) * width), 4 * (w * j + u))
      }
      yield data
      progress((v + height) / h)
      if (performance.now() - start > 70) {
        await new Promise<void>((resolve) => setTimeout(resolve, 0))
        start = performance.now()
      }
    }
  }
  const png: Bytes[] = []
  for await (const bytes of encode(w, h, ppm, rows())) png.push(bytes)
  signal.throwIfAborted()
  return new Blob(png, { type: 'image/png' })
}
