import { uncovered, type Cut } from '../cut/mapping.ts'
import measurements from '../engine/landmarks.json' with { type: 'json' }

export const torso = ['chest', 'underbust', 'waist', 'abdomen', 'highHip', 'hip'] as const
export type Section = (typeof torso)[number]

// A landmark is an ordered list of edge crossings on the welded mesh. Each
// consecutive pair belongs to one face. Only measure within that face, never
// across the blank space between two panel copies of the same point.
// These are print coordinates, NOT physical sewing-line lengths.
export function printedSections(cut: Cut) {
  const faces = new Map<string, number>()
  const key = (ids: number[]) => ids.sort((a, b) => a - b).join(',')
  for (let i = 0; i < cut.body.length; i += 3)
    faces.set(key([cut.body[i], cut.body[i + 1], cut.body[i + 2]]), i)

  const result = {} as Record<Section, { pixels: number; panels: string[] } | null>
  for (const name of torso) {
    const loop = measurements.landmarks[name]
    const panels = new Set<string>()
    let pixels = 0
    for (let j = 0; j < loop.length; j++) {
      const a = loop[j],
        b = loop[(j + 1) % loop.length]
      const ids = [...new Set([a[0], a[1], b[0], b[1]])]
      const i = faces.get(key(ids))
      if (i === undefined) throw Error('围度标记与人体三角面不匹配')
      if (cut.piece[i / 3] === uncovered) {
        pixels = NaN
        break
      }
      panels.add(cut.panels[cut.piece[i / 3]].id)
      const uv = (id: number, dim: number) => {
        const corner = cut.body[i] === id ? i : cut.body[i + 1] === id ? i + 1 : i + 2
        return cut.uv[2 * corner + dim]
      }
      const coord = ([u, v, t]: number[], d: number) => (1 - t) * uv(u, d) + t * uv(v, d)
      pixels += Math.hypot(
        (coord(a, 0) - coord(b, 0)) * cut.width,
        (coord(a, 1) - coord(b, 1)) * cut.height,
      )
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
