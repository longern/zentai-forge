// Visible inset strokes only. The outer colour boundary may include print
// overscan. Its separation from a stroke does not specify a seam allowance.
import regions from '../../engine/regions.json' with { type: 'json' }
import { traces } from '../../cut/traces.ts'
import { samples } from '../traceNet.ts'
import { nearestEdge } from './nearestEdge.ts'

type Row = { distance: number; weight: number }
function median(rows: Row[]) {
  if (!rows.length) return null
  rows.sort((a, b) => a.distance - b.distance)
  let half = rows.reduce((sum, r) => sum + r.weight, 0) * 0.5
  for (const row of rows) if ((half -= row.weight) <= 0) return row.distance
  return null
}
function read() {
  const stations: Row[] = []
  const byPanel: Record<string, number | null> = {}
  for (const name of Object.keys(regions) as (keyof typeof regions)[]) {
    const outer = samples(regions[name])
    const rows: Row[] = []
    for (const stroke of (traces[name].visible ?? '').split(/ (?=M)/)) {
      const q = samples(stroke)
      for (let j = 1; j < q.length; j++) {
        const [x, y] = q[j - 1],
          [u, v] = q[j]
        const distance = nearestEdge([(x + u) * 0.5, (y + v) * 0.5], outer).distance
        const weight = Math.hypot(u - x, v - y)
        if (weight > 0) rows.push({ weight, distance })
      }
    }
    byPanel[name] = median(rows)
    stations.push(...rows)
  }
  return { byPanel, median: median(stations) }
}
let cached: ReturnType<typeof read> | undefined
export function referenceSpacingPx() {
  return (cached ??= read())
}
