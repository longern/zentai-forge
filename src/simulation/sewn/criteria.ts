// Trial screening assumptions, not calibrated limits of a specific fabric.
export const screens = {
  gapMaxMm: 3,
  movement99Mm: 0.1,
  movementMaxMm: 0.1,
  movementWindow: 64,
  planeErrorMm: 0.001,
  extensionMax: 0.5,
  planningMax: 0.45,
  feedMax: 0.15,
  travelMaxMm: 15,
  ringErrorMm: 1,
  coreMin: 0.05,
  coreMax: 0.18,
  bandMin: 0.03,
  bandMax: 0.18,
} as const
export const trialFormat = 'ZF-SEWN-4' as const

// A tighter ankle may exceed the normal circumferential target. Do not
// exempt a slack ankle, any other section or the global strain limit.
export function bandStatus(key: string, extension: number) {
  if (!(extension >= screens.bandMin && extension <= screens.extensionMax)) return 'fail'
  if (extension <= screens.bandMax) return 'normal'
  return key === 'ankle' ? 'tightAnkle' : 'fail'
}
// Isotropic thin-sheet assumption, pending a cantilever test of the printed fabric.
export const bendingRigidityMicroNm = 12
export const materialSupport = {
  line: 180,
  backing: 1.5,
} as const
export type Support = {
  line: number
  backing: number
  // Offline material initialisation may use a maximum-margin separator.
  // All studio trials and acceptance runs use outward normal preference.
  separator?: 'margin' | 'normal'
}

// Hold the section tracks fixed on the solved mesh. Re-scaling the
// source sheet scales the relaxed lengths, not these 3D tracks. This
// diagnostic is conditional; it cannot identify the original roll width.
export function widthBounds<Key extends string>(
  sheetCm: number,
  rings: { key: Key; raw: number; worn: number }[],
) {
  const ranges = rings.map(({ key, raw, worn }) => {
    const neutral = (sheetCm * worn) / raw
    if (!(neutral > 0) || !Number.isFinite(neutral)) throw Error('截线长度无效')
    return { key, min: neutral / (1 + screens.coreMax), max: neutral / (1 + screens.coreMin) }
  })
  if (!ranges.length) throw Error('缺少截线测量')
  const lower = ranges.reduce((a, b) => (a.min > b.min ? a : b))
  const upper = ranges.reduce((a, b) => (a.max < b.max ? a : b))
  return { ranges, lower, upper, overlap: lower.min <= upper.max }
}

// For any common 2D linear transform T the length of a path with vectors
// d is proportional to the average of sum |d · (T' u)| on the unit circle.
// Between consecutive directions perpendicular to an edge, each projected
// sum is linear in u. Thus bounding a ratio on these rays bounds the ratio
// after every shared affine map, including non-uniform scaling and shear.
// It says nothing about how a different pose would move these paths.
export function scaleConflict<Key extends string>(
  sections: { key: Key; worn: number; vectors: readonly (readonly [number, number])[] }[],
) {
  const rays: [number, number][] = [
    [1, 0],
    [0, 1],
  ]
  for (const { vectors, worn } of sections) {
    if (!(worn > 0 && Number.isFinite(worn)) || !vectors.length) throw Error('截线长度无效')
    for (const [x, y] of vectors) {
      const size = Math.hypot(x, y)
      if (!Number.isFinite(size)) throw Error('截线坐标无效')
      if (size) rays.push([-y / size, x / size])
    }
  }
  const projections = sections.map(({ vectors }) => {
    const v = new Float64Array(rays.length)
    for (let j = 0; j < rays.length; j++) {
      const [a, b] = rays[j]
      for (let k = 0; k < vectors.length; k++)
        v[j] += Math.abs(a * vectors[k][0] + b * vectors[k][1])
    }
    return v
  })
  let result: null | {
    numerator: Key
    denominator: Key
    highestProjectionRatio: number
    lowestTargetRatio: number
    errorLowerMm: number
  } = null
  for (let j = 0; j < sections.length; j++) {
    const upper = sections[j].worn / (1 + screens.coreMin)
    if (projections[j].some((value) => value <= 1e-10)) continue
    for (let i = 0; i < sections.length; i++) {
      if (i === j) continue
      let bound = 0
      for (let k = 0; k < rays.length; k++)
        bound = Math.max(bound, projections[i][k] / projections[j][k])
      const lower = sections[i].worn / (1 + screens.coreMax)
      const errorLowerMm = (lower - bound * upper) / (1 + bound)
      if (errorLowerMm <= (result?.errorLowerMm ?? 0.0001)) continue
      result = {
        numerator: sections[i].key,
        denominator: sections[j].key,
        highestProjectionRatio: bound,
        lowestTargetRatio: lower / upper,
        errorLowerMm,
      }
    }
  }
  return result
}
