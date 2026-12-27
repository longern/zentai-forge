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
  lines?: Float32Array
  sample: (face: number) => string
  maximum: number
  unit: string
}
export function field(p: Pattern, run: Run, conditions: Conditions, mode: Mode, seams: boolean): Field {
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
