import type { Trial } from './trial.ts'

// Scrub the *checked* piecewise linear positions only. A step is a
// geometric parameter with no time scale. Seed and iterates stay private.
export function atClosure(
  result: Pick<Trial, 'parted' | 'loose' | 'points' | 'waypoint' | 'block' | 'report'>,
  position: number,
) {
  const { parted, loose, points, waypoint, block, report } = result
  if (!parted || !report.digitalPass || !report.opening?.passed || !report.path?.passed) return
  const keyframes = waypoint ? ['分开', '拉合', '并边', '合缝'] : ['分开', '拉合', '合缝']
  const last = keyframes.length - 1
  const t = Number.isFinite(position) ? Math.max(0, Math.min(last, position)) : 1
  const separate = t < 2
  const src =
    t === 1
      ? loose
      : t === last
        ? points
        : new Float32Array(separate ? loose.length : points.length)
  if (src !== loose && src !== points) {
    for (let i = 0; i < src.length / 4; i++) {
      const j = separate ? block.weld[i] : i
      for (let k = 0; k < 3; k++) {
        const a = 4 * i + k,
          c = 4 * j + k
        if (t < 1) src[a] = (1 - t) * parted[3 * i + k] + t * loose[a]
        else if (t < 2) src[a] = (2 - t) * loose[a] + (t - 1) * (waypoint?.[3 * j + k] ?? points[c])
        else src[a] = (3 - t) * waypoint![3 * j + k] + (t - 2) * points[c]
      }
    }
  }
  let gap = 0
  // The norm of affine differences is convex along each paired edge.
  if (separate)
    for (const { points: ids } of block.seams) {
      for (let i = 0; i < ids.length; i += 2) {
        const a = 4 * ids[i],
          c = 4 * ids[i + 1]
        gap = Math.max(
          gap,
          Math.hypot(src[a] - src[c], src[a + 1] - src[c + 1], src[a + 2] - src[c + 2]),
        )
      }
    }
  const u = Math.floor(t)
  const label =
    u === t
      ? keyframes[u]
      : keyframes[u] + ' 到 ' + keyframes[u + 1] + ' ' + Math.round(100 * (t - u)) + '%'
  return { src, separate, gap, position: t, keyframes, label }
}
export type Frame = NonNullable<ReturnType<typeof atClosure>>
