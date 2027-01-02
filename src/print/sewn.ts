// A material point has an address before grading and a position after
// sewing. Both sides of a stitch arrive at the same point, but can carry
// completely different ink. Never look up colour by nearest body vertex.
import { width, height } from '../engine/atlas.ts'
import { profile, texturedMesh } from '../engine/glb.ts'
import { trialField, type Field, type StitchRanges } from '../simulation/field.ts'
import { normals4 } from '../simulation/sewn/normals.ts'
import type { Seam } from '../simulation/sewn/template.ts'
import { fabricAt } from '../engine/surface.ts'
import type { Trial } from '../simulation/sewn/trial.ts'
import type { Frame } from '../simulation/sewn/frames.ts'
import type { Mannequin } from '../engine/mannequin.ts'
import { encode, type Bytes } from './png.ts'
import { validateSize, type FittedReadback, type Readback } from './plan.ts'

export type PrintedLayer = 'art' | 'pieces' | 'stretch' | 'load'

// The only admissible packing is translation in physical millimetres.
// This rejects stale charts, mirrored panels and the old raw-outline UV,
// even when they have exactly the right number of vertices.
export function checkMaterial(r: Trial, net: Float32Array, cm = r.report.sheetWidthCm) {
  const { report, paper, block: b } = r
  const scale = report.mmPerPixel
  const fail = () => {
    throw Error('印花与这次试穿的版型不一致，请重新生成。')
  }
  if (
    !report.digitalPass ||
    b.id !== profile ||
    !net ||
    net.length !== 2 * b.paperNodes ||
    !(scale > 0 && Math.abs(cm * 10 - scale * width) < 1e-6)
  )
    fail()
  checkPrintScale(r, cm)
  const shift = new Float64Array(b.panels.length * 2).fill(NaN)
  for (let i = 0; i < b.triangles.length; i++) {
    const v = 2 * b.triangles[i],
      j = 2 * b.panel[Math.floor(i / 3)]
    for (let k = 0; k < 2; k++) {
      const q = net[v + k],
        extent = scale * (k ? height : width)
      const offset = q * extent - paper[v + k]
      if (Number.isNaN(shift[j + k])) shift[j + k] = offset
      // Two independently rounded f32 coordinates, at most 1 ulp.
      if (!(q > 0 && q < 1 && Math.abs(offset - shift[j + k]) <= extent * 2 ** -24)) fail()
    }
    if (i % 3 === 2) {
      const a = 2 * b.triangles[i - 2],
        c = 2 * b.triangles[i - 1]
      if (
        !(
          (net[c] - net[a]) * (net[v + 1] - net[a + 1]) <
          (net[c + 1] - net[a + 1]) * (net[v] - net[a])
        )
      )
        fail()
    }
  }
  if (!shift.every(Number.isFinite)) fail()
  return net
}

// Raw widths are diagnostic inputs. A graded net has its own derived width.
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
const expanded = new WeakMap<Float32Array, { paper: Float64Array; uv: Float32Array }>()
function corners(r: Trial, layout?: Float32Array) {
  if (!layout) throw Error('缺少这次试穿对应的印花位置。')
  const cached = expanded.get(layout)
  if (cached && cached.paper === r.paper) return cached.uv
  const net = checkMaterial(r, layout)
  const t = r.block.triangles
  const uv = Float32Array.from({ length: 2 * t.length }, (_, i) => net[2 * t[i >> 1] + (i & 1)])
  expanded.set(layout, { paper: r.paper, uv })
  return uv
}

// Sample both lips in paper coordinates before animating them. A stitch
// belongs to the garment only where there is visible fabric on both sides.
// This affects the overlay only, never the seam constraints in the solver.
export function visibleStitches(
  seams: Seam[],
  uv?: Float32Array,
  print?: Readback,
): StitchRanges | undefined {
  if (!uv || !print?.fabric) return
  const { width, height } = print
  function length(a: number, b: number) {
    return Math.hypot((uv![2 * b] - uv![2 * a]) * width, (uv![2 * b + 1] - uv![2 * a + 1]) * height)
  }
  function visible(a: number, b: number, t: number) {
    const u = uv![2 * a] * (1 - t) + uv![2 * b] * t
    const v = uv![2 * a + 1] * (1 - t) + uv![2 * b + 1] * t
    return fabricAt(print!, u, v)
  }
  return seams.map(({ points: q }) => {
    const spans: StitchRanges[number] = []
    for (let i = 0; i + 3 < q.length; i += 2) {
      const a = q[i],
        b = q[i + 2],
        c = q[i + 1],
        d = q[i + 3]
      const steps = Math.max(1, Math.ceil(2 * Math.max(length(a, b), length(c, d))))
      let start = -1
      for (let k = 0; k <= steps; k++) {
        const t = (k + 0.5) / steps
        if (k < steps && visible(a, b, t) && visible(c, d, t)) {
          if (start < 0) start = k
        } else if (start >= 0) {
          spans.push({ offset: i, start: start / steps, end: k / steps })
          start = -1
        }
      }
    }
    return spans
  })
}

export function sewnField(
  r: Trial,
  layer: PrintedLayer,
  seams: boolean,
  selected = -1,
  frame?: Frame,
  layout?: Float32Array,
  ranges?: StitchRanges,
): Field {
  const printed = layer === 'art'
  const moving = printed ? frame : undefined
  return trialField(
    r,
    seams ? selected : -1,
    moving ? 'open' : printed ? 'pieces' : layer,
    moving,
    printed ? corners(r, layout) : undefined,
    seams,
    printed ? ranges : undefined,
  )
}

export function sewnMesh(r: Trial, layout: Float32Array) {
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
  return { positions, normals, index: b.triangles, uv: checkMaterial(r, layout) }
}

// Export only the referenced part of the garment. Keeping an unused hood in
// POSITION would make viewers and editors frame a headless suit as a full one.
// Preserve the paper IDs separately for tracing seams back to the actual cut.
function displayMesh(full: ReturnType<typeof sewnMesh>, fabric?: Uint8Array) {
  if (!fabric) return { mesh: full }
  if (fabric.length * 3 !== full.index.length || !fabric.some(Boolean))
    throw Error('试穿模型缺少可显示的布面。')
  const index = full.index.filter((_, i) => !!fabric[Math.floor(i / 3)])
  const ids = new Uint16Array(full.positions.length / 3)
  for (const id of index) ids[id] = 1
  const originalPaperVertex: number[] = []
  for (let id = 0; id < ids.length; id++) if (ids[id]) ids[id] = originalPaperVertex.push(id) - 1
  function gather(data: Float32Array, stride: number) {
    const result = new Float32Array(originalPaperVertex.length * stride)
    for (let i = 0; i < originalPaperVertex.length; i++)
      for (let j = 0; j < stride; j++)
        result[stride * i + j] = data[stride * originalPaperVertex[i] + j]
    return result
  }
  const mesh = {
    positions: gather(full.positions, 3),
    normals: gather(full.normals, 3),
    uv: gather(full.uv, 2),
    index: index.map((id) => ids[id]),
  }
  return { mesh, originalPaperVertex }
}

export async function sewnPrintGLB(
  r: Trial,
  readback: FittedReadback,
  cm: number,
  signal: AbortSignal,
  layout: Float32Array,
  body?: Mannequin,
) {
  signal.throwIfAborted()
  const grading = checkPrintScale(r, cm)
  if (readback.net !== layout) throw Error('印花文件与裁片位置不一致。')
  const { print } = readback
  if (!print.checked) throw Error('图案检查未通过，无法保存试穿模型。')
  validateSize(print.width, print.height)
  if (print.cm !== cm || print.width * height !== print.height * width || !(print.allowanceMm > 0))
    throw Error('试穿模型与印花尺寸不一致。')
  checkMaterial(r, layout, cm)
  const { width: w, height: h, rgba, fabric } = readback
  const { mesh, originalPaperVertex } = displayMesh(sewnMesh(r, layout), fabric)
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
  return texturedMesh(
    mesh,
    image,
    'image/png',
    {
      format: 'ZF-SEWN-PRINT-2',
      coordinates: 'sewn-material-v1',
      template: r.block.id,
      productionReady: false,
      printWidthCm: cm,
      printHeightCm: (cm * height) / width,
      printSize: [print.width, print.height],
      seamAllowanceMm: print.allowanceMm,
      grading,
      transfer: 'equilibrium-material-v1',
      source: 'decoded-output-preview',
      textureSize: [w, h],
      material: r.report.fabric,
      bendingRigidityMicroNm: r.report.bendingRigidityMicroNm,
      transferBackingKPaPerMm: 0,
      backingKPaPerMm: r.report.backingKPaPerMm,
      digitalPass: r.report.digitalPass,
      adjustment: r.report.adjustment,
      paperToSewn: Array.from(r.block.weld),
      panels: r.block.panels,
      panelPerFace: Array.from(fabric ? r.block.panel.filter((_, i) => fabric[i]) : r.block.panel),
      ...(fabric && {
        openings: 'preview-mask',
        originalPaperVertex,
        originalFace: Array.from(fabric.keys()).filter((i) => fabric[i]),
      }),
      seams: r.block.seams.map(({ key, points }) => ({ key, pairedPaperIds: Array.from(points) })),
    },
    fabric ? { body } : undefined,
  )
}
