import { uncovered, type Cut } from '../cut/mapping.ts'
import paths from '../engine/paths.json' with { type: 'json' }

export const torso = ['chest', 'underbust', 'waist', 'abdomen', 'highHip', 'hip'] as const
export type Section = (typeof torso)[number]

// A landmark is an ordered list of edge crossings on the welded mesh. Each
// consecutive pair belongs to one face. Only measure within that face, never
// across the blank space between two panel copies of the same point.
// These are print coordinates, NOT physical sewing-line lengths.
export function printedSections(cut: Cut) {
  const result = {} as Record<Section, { pixels: number; panels: string[] } | null>
  for (const name of torso) {
    const panels = new Set<string>()
    let pixels = 0
    // Paths are split at every refined edge in the parent triangle.
    for (const [f, a, b, c, d, e, g] of paths[name]) {
      if (cut.piece[f] === uncovered) {
        pixels = NaN
        break
      }
      panels.add(cut.panels[cut.piece[f]].id)
      const difference = (i: number) =>
        (a - d) * cut.uv[i] + (b - e) * cut.uv[i + 2] + (c - g) * cut.uv[i + 4]
      pixels += Math.hypot(difference(6 * f) * cut.width, difference(6 * f + 1) * cut.height)
    }
    result[name] = Number.isFinite(pixels) ? { pixels, panels: [...panels].sort() } : null
  }
  return result
}

export type FitCase = {
  pose: string
  bodyCm: number
  errorCm?: number
  // Engineering strain fractions for this fabric, direction, zone and pose.
  minStrain: number
  maxStrain: number
}

// Intersect the relaxed-length bounds of all poses, allowing for errors in
// measuring and cutting. A nonempty interval is necessary, not sufficient,
// for the one-dimensional model. Never silently relax a conflicting bound.
export function sectionWindow(cases: FitCase[], sewingErrorCm = 0) {
  if (!cases.length || !Number.isFinite(sewingErrorCm) || sewingErrorCm < 0)
    throw Error('请提供姿势数据和有效的制作公差')
  let lowCm = -Infinity,
    highCm = Infinity,
    tightPose = '',
    loosePose = ''
  for (const { pose, bodyCm, errorCm = 0, minStrain, maxStrain } of cases) {
    if (
      !pose ||
      ![bodyCm, errorCm, minStrain, maxStrain].every(Number.isFinite) ||
      errorCm < 0 ||
      bodyCm <= errorCm ||
      minStrain < 0 ||
      minStrain > maxStrain
    )
      throw Error('请核对围度、误差和面料伸长范围')
    const min = (bodyCm + errorCm) / (1 + maxStrain) + sewingErrorCm
    const max = (bodyCm - errorCm) / (1 + minStrain) - sewingErrorCm
    if (min > lowCm) {
      lowCm = min
      tightPose = pose
    }
    if (max < highCm) {
      highCm = max
      loosePose = pose
    }
  }
  // Decimal stretch limits can put equal endpoints one ULP apart.
  if (lowCm > highCm && lowCm - highCm <= 4 * Number.EPSILON * lowCm) lowCm = highCm
  return { lowCm, highCm, tightPose, loosePose, feasible: lowCm <= highCm }
}
