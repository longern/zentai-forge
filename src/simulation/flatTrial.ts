import type { Pattern } from './pattern.ts'
import { width } from '../engine/atlas.ts'
import { grade } from './grade.ts'
import { assembleCloth, inspectCloth, type Fabric } from './stitch.ts'
import { relaxCloth } from './stitchGPU.ts'

// Separate two-plate experiment. The cloth starts in the projected A-pose.
// There is no target silhouette, photographic constraint or body tether.
// It cannot test pressure or the orientation of a face relative to the body.
export async function flatTrial(
  p: Pattern,
  fabric: Fabric,
  progress: (steps: number) => void,
  signal: AbortSignal,
  {
    sheetWidthCm = 150,
    steps = 8192,
    initial,
  }: {
    sheetWidthCm?: number
    steps?: number
    initial?: Float32Array
  } = {},
) {
  const g = grade(p, (10 * sheetWidthCm) / width, 8, 'trace')
  const cloth = assembleCloth(p, g, fabric)
  const { start } = cloth
  if (initial) {
    if (initial.length !== start.length || !initial.every(Number.isFinite))
      throw Error('平铺初始位置无效')
    start.set(initial)
  } else {
    for (let i = 2; i < start.length; i += 4) start[i] = Math.max(-3, Math.min(3, start[i] * 0.025))
  }
  const { points, prev } = await relaxCloth(cloth, steps, progress, signal, true)
  const { report, triangles } = inspectCloth(p, g, cloth, points, prev)
  const { gap95, gapMax, movement99, seams } = report
  return {
    points,
    triangles,
    grade: g,
    report: { sheetWidthCm, steps, fabric, gap95, gapMax, movement99, seams },
  }
}
