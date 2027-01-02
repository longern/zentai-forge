import { normals4 } from './sewn/normals.ts'
import { pieceColor, panelNames } from './sewn/labels.ts'
import { seamView } from './sewn/view.ts'
import type { Trial } from './sewn/trial.ts'
import type { Frame } from './sewn/frames.ts'
import type { Pattern, Conditions } from './pattern.ts'
import { parts } from './pattern.ts'
import type { Run } from './report.ts'

export type Mode = 'pressure' | 'stretch' | 'gap' | 'raw'
export const maps: Record<Mode, string> = {
  pressure: '压强',
  stretch: '拉伸',
  gap: '间隙',
  raw: '原 UV',
}
export const palette = ['#22358b', '#197de1', '#17c7ca', '#fac947', '#ff7b39', '#db2749']
const linear = palette.map((hex) =>
  [1, 3, 5].map((i) => ((parseInt(hex.slice(i, i + 2), 16) / 255 + 0.055) / 1.055) ** 2.4),
)
export interface Field {
  positions: Float32Array
  colors: Float32Array
  // One material address per face corner. Sewing welds the positions,
  // never the addresses on opposite sides of a seam.
  print?: { uv: Float32Array; normals: Float32Array }
  lines?: Float32Array
  // Coordinates in the currently tested paper metric, before allowance.
  locator?: { path: string; box: string; marks: [number, number][]; span: number }
  focus?: { segments: Float32Array; seam: number; yaw: number; pitch: number; paired?: boolean }
  sample: (face: number) => string
  maximum: number
  unit: string
}
export function field(
  p: Pattern,
  run: Run,
  conditions: Conditions,
  mode: Mode,
  seams: boolean,
): Field {
  const { triangles, body, normals } = p
  const coords = mode === 'raw' ? body : run.cloth
  const { maxStretch, pressureLimit, gapLimit, stiffness } = conditions
  const span =
    mode === 'pressure'
      ? pressureLimit
      : mode === 'gap'
        ? gapLimit
        : mode === 'raw'
          ? maxStretch
          : Math.min(25, maxStretch)
  const unit = mode === 'pressure' ? 'kPa' : mode === 'gap' ? 'mm' : '%'
  const positions = new Float32Array(triangles.length * 3),
    colors = new Float32Array(positions.length)
  function value(f: number, node: number) {
    if (mode === 'pressure') return run.pressure[node] * stiffness
    if (mode === 'gap') return run.distances[f]
    const ratio = mode === 'raw' ? p.rawRatio[f] / (1 - run.reduction / 100) : run.stretch[f]
    return Math.max(0, ratio - 1) * 100
  }
  for (let i = 0; i < triangles.length; i++) {
    const v = triangles[i],
      amount = value(Math.floor(i / 3), v)
    const r = Math.min(1, amount / span) * (linear.length - 1)
    const lo = Math.floor(r),
      hi = Math.ceil(r)
    for (let j = 0; j < 3; j++) {
      positions[i * 3 + j] = coords[3 * v + j]
      colors[i * 3 + j] = Number.isFinite(amount)
        ? linear[lo][j] * (hi - r) + linear[hi][j] * (1 - hi + r)
        : 0.25
    }
  }
  const lines = seams ? new Float32Array(p.boundaries.length * 3) : undefined
  if (lines)
    p.boundaries.forEach((v, i) => {
      for (let j = 0; j < 3; j++) lines[3 * i + j] = coords[3 * v + j] + 0.0007 * normals[3 * v + j]
    })
  function sample(face: number) {
    let mean = 0
    for (let i = 0; i < 3; i++) mean += value(face, triangles[face * 3 + i]) / 3
    return (
      parts[p.zones[face]] +
      ' · ' +
      (Number.isFinite(mean) ? mean.toFixed(mode === 'pressure' ? 2 : 1) + ' ' + unit : '未命中')
    )
  }
  return { positions, colors, lines, sample, maximum: span, unit }
}

export const trialViews = { pieces: '缝片', open: '拉合', stretch: '伸长', load: '载荷' }
export type TrialView = keyof typeof trialViews

const directions = new WeakMap<Trial, Map<number, ReturnType<typeof seamView>>>()
export type StitchRanges = { offset: number; start: number; end: number }[][]
// Reuse the exact closed seam framing for the source design. The source
// only needs the camera, never a second set of coloured triangle corners.
export function seamOverlay(
  result: Trial,
  selected: number,
  src = result.points,
  open = false,
  normals = normals4(src, open ? result.block.triangles : result.block.sewn),
  ranges?: StitchRanges,
): Pick<Field, 'lines' | 'focus'> {
  const b = result.block
  const segments: number[] = []
  const outward: number[] = []
  const add = (a: number, c: number, t: number) => {
    const first = 4 * (open ? a : b.weld[a]),
      last = 4 * (open ? c : b.weld[c])
    for (let d = 0; d < 3; d++) {
      const n = normals[first + d] * (1 - t) + normals[last + d] * t
      segments.push((src[first + d] * (1 - t) + src[last + d] * t + n * 0.85) * 0.001)
      if (selected >= 0) outward.push(n)
    }
  }
  b.seams.forEach(({ points: q }, i) => {
    if (selected >= 0 && i !== selected) return
    const line = (j: number, start: number, end: number) => {
      for (let k = j; k <= j + Number(open); k++) {
        add(q[k], q[k + 2], start)
        add(q[k], q[k + 2], end)
      }
    }
    if (ranges) for (const r of ranges[i]) line(r.offset, r.start, r.end)
    else for (let j = 0; j + 2 < q.length; j += 2) line(j, 0, 1)
  })
  if (!segments.length) return {}
  const lines = new Float32Array(segments)
  const focus = () => {
    if (selected < 0) return
    let cache = directions.get(result)
    if (!cache) {
      cache = new Map()
      directions.set(result, cache)
    }
    let view = ranges ? undefined : cache.get(selected)
    if (!view) {
      view = seamView(src, open ? b.triangles : b.sewn, lines, new Float32Array(outward))
      if (!ranges) cache.set(selected, view)
    }
    return { segments: lines, seam: selected, paired: open, ...view }
  }
  return { lines, focus: focus() }
}

export function trialField(
  result: Trial,
  selected: number,
  mode: TrialView,
  frame?: Frame,
  uv?: Float32Array,
  showSeams = true,
  ranges?: StitchRanges,
): Field {
  const { block: b, points, loose, strain, load } = result
  const shown = mode === 'open' ? frame : undefined
  const open = shown?.separate ?? mode === 'open',
    paper = mode === 'pieces' || mode === 'open'
  const src = shown?.src ?? (open ? loose : points)
  const ids = open ? b.triangles : b.sewn
  const positions = new Float32Array(ids.length * 3),
    colors = uv ? new Float32Array(0) : new Float32Array(positions.length)
  const print = uv ? { uv, normals: new Float32Array(positions.length) } : undefined
  const maximum = mode === 'load' ? 3 : 50
  const swatches = b.panels.map((key) => {
    const hex = pieceColor[key[0]]
    return [1, 3, 5].map((i) => ((parseInt(hex.slice(i, i + 2), 16) / 255 + 0.055) / 1.055) ** 2.4)
  })
  const normals = normals4(src, ids)
  ids.forEach((id, i) => {
    const j = 4 * id,
      f = Math.floor(i / 3)
    if (print) {
      for (let d = 0; d < 3; d++) {
        positions[3 * i + d] = src[j + d] * 0.001
        print.normals[3 * i + d] = normals[j + d]
      }
      return
    }
    const n = paper
      ? 0.66 + 0.32 * (0.66 * Math.abs(normals[j + 2]) + 0.43 * normals[j + 1] - 0.21 * normals[j])
      : 1
    const value = mode === 'load' ? load[id] : strain[f] * 100
    const r = Math.min(1, value / maximum) * (linear.length - 1)
    const lo = Math.floor(r),
      hi = Math.ceil(r)
    for (let d = 0; d < 3; d++) {
      positions[3 * i + d] = src[j + d] * 0.001
      colors[3 * i + d] = paper
        ? n * swatches[b.panel[f]][d]
        : linear[lo][d] * (hi - r) + linear[hi][d] * (1 - hi + r)
    }
  })
  return {
    positions,
    colors,
    print,
    ...(showSeams ? seamOverlay(result, selected, src, open, normals, ranges) : {}),
    maximum,
    unit: mode === 'load' ? 'kPa' : '%',
    sample: (f) => {
      const key = b.panels[b.panel[f]]
      const label = key + ' · ' + panelNames[key[0]]
      if (print && !shown) return label + ' · 伸长 ' + (strain[f] * 100).toFixed(1) + '%'
      if (paper) return label
      const pressure = (load[ids[3 * f]] + load[ids[3 * f + 1]] + load[ids[3 * f + 2]]) / 3
      return (
        label +
        ' · ' +
        (mode === 'load' ? pressure.toFixed(2) + ' kPa' : (100 * strain[f]).toFixed(1) + '%')
      )
    },
  }
}
