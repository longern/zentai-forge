// A material point has an address before grading and a position after
// sewing. Both sides of a stitch arrive at the same point, but can carry
// completely different ink. Never look up colour by nearest body vertex.
import { width, height } from '../engine/atlas.ts'
import { profile, texturedMesh } from '../engine/glb.ts'
import regions from '../engine/regions.json' with { type: 'json' }
import { samples } from '../simulation/traceNet.ts'
import { trialField, type Field } from '../simulation/field.ts'
import { normals4 } from '../simulation/sewn/normals.ts'
import type { Block } from '../simulation/sewn/template.ts'
import type { Trial } from '../simulation/sewn/trial.ts'
import type { Frame } from '../simulation/sewn/frames.ts'
import { encode, type Bytes } from './png.ts'
import type { Readback } from './plan.ts'

export type PrintedLayer = 'art' | 'pieces' | 'stretch' | 'load'

function polygonTest(path: string) {
  // Bin the outline by scanline to make checking the entire net cheap.
  const points = samples(path)
  const rows = new Map<number, number[]>()
  let [x0, y0] = points.at(-1)!
  for (const [x, y] of points) {
    if (y !== y0)
      for (let i = Math.floor(Math.min(y0, y)); i <= Math.floor(Math.max(y0, y)); i++) {
        if (!rows.has(i)) rows.set(i, [])
        rows.get(i)!.push(x0, y0, x, y)
      }
    x0 = x
    y0 = y
  }
  return (x: number, y: number) => {
    const list = rows.get(Math.floor(y))
    if (!list) return false
    let inside = false
    for (let i = 0; i < list.length; i += 4) {
      const a = list[i],
        b = list[i + 1],
        c = list[i + 2],
        d = list[i + 3]
      if (b > y !== d > y && x < a + ((c - a) * (y - b)) / (d - b)) inside = !inside
    }
    return inside
  }
}

const charts = new WeakMap<Block, Float32Array>()
export function materialUV(block: Block) {
  const cached = charts.get(block)
  if (cached) return cached
  const { raw, triangles: t, panel, panels, paperNodes: n } = block
  const names = Object.keys(regions)
  if (
    block.id !== profile ||
    panels.length !== names.length ||
    !names.every((key) => panels.includes(key)) ||
    raw.length !== 2 * n ||
    !raw.every(Number.isFinite)
  )
    throw Error('印花与纸样模板不匹配')
  const contains = panels.map((key) => polygonTest(regions[key as keyof typeof regions]))
  const owners = new Int16Array(n).fill(-1)
  for (let k = 0; k < t.length; k += 3) {
    const owner = panel[k / 3]
    const i = t[k] * 2,
      j = t[k + 1] * 2,
      l = t[k + 2] * 2
    if (
      !(
        (raw[j] - raw[i]) * (raw[l + 1] - raw[i + 1]) -
          (raw[l] - raw[i]) * (raw[j + 1] - raw[i + 1]) <
        0
      )
    )
      throw Error('印花纸样存在翻面')
    for (let a = k; a < k + 3; a++) {
      const v = t[a]
      if (owners[v] === owner) continue
      if (owners[v] !== -1 || !contains[owner]?.(raw[2 * v], raw[2 * v + 1]))
        throw Error('净样取图点超出对应印花分区')
      owners[v] = owner
    }
  }
  if (owners.includes(-1)) throw Error('印花取图节点缺失')
  for (const { points } of block.seams) {
    for (let i = 2; i < points.length; i++) {
      const a = 2 * points[i - 2],
        b = 2 * points[i]
      const dx = raw[b] - raw[a],
        dy = raw[b + 1] - raw[a + 1]
      const count = Math.ceil(Math.hypot(dx, dy) * 2)
      for (let j = 1; j < count; j++)
        if (!contains[owners[a / 2]](raw[a] + (dx * j) / count, raw[a + 1] + (dy * j) / count))
          throw Error('缝线超出对应印花分区')
    }
  }
  const uv = Float32Array.from(raw, (x, i) => x / (i % 2 ? height : width))
  charts.set(block, uv)
  return uv
}

// Validate the exact paper scale in the as-printed workflow. A graded
// comparison must keep the original UV and be labelled as a different cut.
export function checkPrintScale(r: Trial, cm: number) {
  if (!(cm >= 1 && cm <= 1000)) throw Error('印刷宽度无效')
  const { block: b, paper, report } = r
  if (!paper.every(Number.isFinite) || paper.length !== b.raw.length || report.template !== b.id)
    throw Error('试缝净样不完整')
  if (report.mode === 'balanced') return 'graded'
  const mm = (cm * 10) / width
  if (
    report.mode !== cm ||
    Math.abs(report.mmPerPixel - mm) > 1e-9 ||
    !paper.every((x, i) => Math.abs(x - b.raw[i] * mm) < 1e-6)
  )
    throw Error('试缝净样与本次印刷宽度不符')
  return 'printed'
}

// Face corners and their UV never change while scrubbing the sequence.
// Only the 3D position and lighting normal follow the current step.
const expanded = new WeakMap<Block, Float32Array>()
function corners(b: Block) {
  let uv = expanded.get(b)
  if (!uv) {
    const net = materialUV(b)
    uv = Float32Array.from(
      { length: 2 * b.triangles.length },
      (_, i) => net[2 * b.triangles[i >> 1] + (i & 1)],
    )
    expanded.set(b, uv)
  }
  return uv
}

export function sewnField(
  r: Trial,
  layer: PrintedLayer,
  seams: boolean,
  selected = -1,
  frame?: Frame,
): Field {
  const printed = layer === 'art'
  const moving = printed ? frame : undefined
  return trialField(
    r,
    seams ? selected : -1,
    moving ? 'open' : printed ? 'pieces' : layer,
    moving,
    printed ? corners(r.block) : undefined,
    seams,
  )
}

export function sewnMesh(r: Trial) {
  const { block: b, points } = r
  const src = normals4(points, b.sewn)
  const positions = new Float32Array(b.paperNodes * 3)
  const normals = new Float32Array(positions.length)
  for (let i = 0; i < b.paperNodes; i++)
    for (let j = 0; j < 3; j++) {
      const idx = 4 * b.weld[i] + j
      positions[3 * i + j] = points[idx] * 0.001
      normals[3 * i + j] = src[idx]
    }
  return { positions, normals, index: b.triangles, uv: materialUV(b) }
}

export async function sewnPrintGLB(r: Trial, readback: Readback, cm: number, signal: AbortSignal) {
  signal.throwIfAborted()
  const grading = checkPrintScale(r, cm)
  const mesh = sewnMesh(r)
  const { width: w, height: h, rgba } = readback
  if (rgba.length !== w * h * 4) throw Error('回读图尺寸有误')
  // The viewport uses premultiplied coverage. glTF expects straight sRGB.
  async function* bands() {
    const step = 64 * w * 4
    for (let i = 0; i < rgba.length; i += step) {
      signal.throwIfAborted()
      const data = rgba.slice(i, i + step)
      for (let j = 0; j < data.length; j += 4) {
        const alpha = data[j + 3]
        if (!alpha || alpha === 255) continue
        for (let k = 0; k < 3; k++)
          data[j + k] = Math.min(255, Math.round((data[j + k] * 255) / alpha))
      }
      yield data
    }
  }
  const chunks: Bytes[] = []
  for await (const part of encode(w, h, Math.round((w * 100) / cm), bands())) chunks.push(part)
  const image = new Uint8Array(await new Blob(chunks).arrayBuffer())
  signal.throwIfAborted()
  return texturedMesh(mesh, image, 'image/png', {
    format: 'ZF-SEWN-PRINT-1',
    template: r.block.id,
    productionReady: false,
    printWidthCm: cm,
    grading,
    source: 'decoded-output-preview',
    textureSize: [w, h],
    material: r.report.fabric,
    backingKPaPerMm: r.report.backingKPaPerMm,
    digitalPass: r.report.digitalPass,
    adjustment: r.report.adjustment,
    paperToSewn: Array.from(r.block.weld),
    panels: r.block.panels,
    panelPerFace: Array.from(r.block.panel),
    seams: r.block.seams.map(({ key, points }) => ({ key, pairedPaperIds: Array.from(points) })),
  })
}
