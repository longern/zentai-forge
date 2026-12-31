import { Vector3 } from 'three'
import { length } from '../simulation/sewn/assemble.ts'
import { normals4 } from '../simulation/sewn/normals.ts'
import { seamName } from '../simulation/sewn/labels.ts'
import { limits, outlines, type XY } from '../simulation/sewn/placement.ts'
import type { Trial } from '../simulation/sewn/trial.ts'
import { seamView } from '../simulation/sewn/view.ts'
import type { Field } from '../simulation/field.ts'

export type StitchAddress = { seam: number; step: number }
export type StretchTarget = 'peak' | StitchAddress
type State = Pick<Trial, 'paper' | 'points' | 'strain' | 'block'>

// Keep the two independent paper addresses. The welded node carries one
// 3-D position, but it cannot tell us either of the relaxed edge lengths.
function position(t: State, i: number) {
  return new Vector3().fromArray(t.points, 4 * t.block.weld[i])
}
export function stitchLengths(t: State, { seam, step }: StitchAddress) {
  const line = t.block.seams[seam]
  const q = line?.points
  const i = 2 * step
  if (!q || !Number.isInteger(step) || step < 0 || i + 3 >= q.length) throw Error('没有这段缝线')
  const x = length(t.paper, q[i], q[i + 2])
  const y = length(t.paper, q[i + 1], q[i + 3])
  const worn = position(t, q[i]).distanceTo(position(t, q[i + 2]))
  return { seam, step, count: q.length / 2 - 1, title: seamName(line.key), x, y, worn }
}

// A seam can pass next to a hot face without sharing an edge. Only
// identify a seam if we find the actual (unwelded) material edge.
// At a dart tip there can be two. Report the more stretched of the two.
export function peakFace(t: State) {
  let face = 0
  for (let i = 1; i < t.strain.length; i++) if (t.strain[i] > t.strain[face]) face = i
  const ids = Array.from(t.block.triangles.subarray(3 * face, 3 * face + 3))
  const panel = t.block.panels[t.block.panel[face]]
  let shared: (StitchAddress & { ratio: number; a: number; b: number }) | undefined
  t.block.seams.forEach(({ points: q }, seam) => {
    for (let i = 0; i + 2 < q.length; i++) {
      const a = q[i],
        b = q[i + 2]
      if (!ids.includes(a) || !ids.includes(b)) continue
      const ratio = position(t, a).distanceTo(position(t, b)) / length(t.paper, a, b)
      if (!shared || ratio > shared.ratio) shared = { seam, step: i >> 1, ratio, a, b }
    }
  })
  return { face, ids, panel, extension: t.strain[face], shared }
}

// In a local rest frame aligned to the edge, the right eigenvector of
// FᵀF gives the angle between peak extension and the seam. Equal singular
// values have no unique direction.
export function strainAngle(t: State, ids: number[], a: number, b: number) {
  const c = ids.find((v) => v !== a && v !== b)!
  const L = length(t.paper, a, b)
  const dx = t.paper[2 * c] - t.paper[2 * a],
    dy = t.paper[2 * c + 1] - t.paper[2 * a + 1]
  const u = (t.paper[2 * b] - t.paper[2 * a]) / L,
    v = (t.paper[2 * b + 1] - t.paper[2 * a + 1]) / L
  const org = position(t, a)
  const X = position(t, b).sub(org).divideScalar(L)
  const Y = position(t, c)
    .sub(org)
    .addScaledVector(X, -(dx * u + dy * v))
    .divideScalar(dy * u - dx * v)
  const x = X.lengthSq() - Y.lengthSq(),
    y = 2 * X.dot(Y)
  return Math.hypot(x, y) > 1e-6 ? (Math.abs(Math.atan2(y, x)) * 90) / Math.PI : undefined
}

export function tightestStep(t: State, seam: number) {
  const count = t.block.seams[seam].points.length / 2 - 1
  let step = 0,
    best = -Infinity
  for (let i = 0; i < count; i++) {
    const row = stitchLengths(t, { seam, step: i })
    const value = row.worn / Math.min(row.x, row.y)
    if (value > best) {
      step = i
      best = value
    }
  }
  return { seam, step }
}

export function stretchDetail(t: State, target: StretchTarget) {
  const peak = target === 'peak' ? peakFace(t) : undefined
  const edge = target === 'peak' ? peak?.shared : target
  const row = edge && stitchLengths(t, edge)
  const angle = peak?.shared && strainAngle(t, peak.ids, peak.shared.a, peak.shared.b)
  const b = t.block
  const addresses: number[] = []
  if (peak) {
    for (let j = 0; j < 3; j++) addresses.push(peak.ids[j], peak.ids[(j + 1) % 3])
  } else if (row) {
    const q = b.seams[row.seam].points
    addresses.push(q[2 * row.step], q[2 * row.step + 2])
  }
  return { peak, row, angle, addresses }
}

export type StretchDetail = ReturnType<typeof stretchDetail>

const sheets = new WeakMap<State, Pick<NonNullable<Field['locator']>, 'path' | 'box' | 'span'>>()
export function paperLocator(t: State, { peak, row }: StretchDetail) {
  let outline = sheets.get(t)
  if (!outline) {
    const rims = outlines(t.block, t.paper)
    const { left, right, top, bottom } = limits(rims.flatMap((r) => r.net))
    const width = right - left,
      height = bottom - top
    const span = Math.max(width, height)
    const pad = 0.14 * span
    const path = rims
      .map(
        ({ net }) => 'M' + net.map(([x, y]) => x.toFixed(2) + ',' + y.toFixed(2)).join(' ') + 'Z',
      )
      .join('')
    outline = {
      path,
      span,
      box: [left - pad, top - pad, width + 2 * pad, height + 2 * pad].join(' '),
    }
    sheets.set(t, outline)
  }
  function center(ids: number[]): XY {
    let x = 0,
      y = 0
    for (const i of ids) {
      x += t.paper[2 * i]
      y += t.paper[2 * i + 1]
    }
    return [x / ids.length, y / ids.length]
  }
  const marks: XY[] = []
  if (row) {
    const { points: q } = t.block.seams[row.seam]
    const k = 2 * row.step
    marks.push(center([q[k], q[k + 2]]), center([q[k + 1], q[k + 3]]))
  } else if (peak) marks.push(center(peak.ids))
  return { ...outline, marks }
}

// Use the fitted geometry for camera selection. The marker is a viewer
// overlay only, never part of the print, the exported GLB or a force term.
export function locateStretch(t: State, field: Field, detail: StretchDetail): Field {
  const { block: b } = t
  const { peak, row, addresses } = detail
  const line = new Float32Array(3 * addresses.length)
  const normal = new Float32Array(line.length)
  // Sample the actual shell normals at the marker. The offset also stops
  // the viewing ray from intersecting the source surface at its origin.
  const normals = normals4(t.points, b.sewn)
  addresses.forEach((id, j) => {
    const dir = new Vector3().fromArray(normals, 4 * b.weld[id])
    dir.toArray(normal, j * 3)
    position(t, id)
      .addScaledVector(dir, 0.85)
      .multiplyScalar(0.001)
      .toArray(line, 3 * j)
  })
  const { yaw, pitch } = seamView(t.points, b.sewn, line, normal)
  const marker = peak ? -3 - peak.face : -3 - b.faces - row!.seam - b.seams.length * row!.step
  return {
    ...field,
    lines: line,
    locator: paperLocator(t, detail),
    focus: { segments: line, seam: marker, yaw, pitch },
  }
}
