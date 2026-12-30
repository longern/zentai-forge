import type { Trial } from './trial.ts'
import type { Frame } from './frames.ts'

// Use arc length on the common curve to select an interval. The same
// interpolation coordinate addresses both lips, even with differential feed.
export function probe(
  result: Pick<Trial, 'points' | 'loose' | 'block' | 'paper'>,
  run: number,
  part: number,
  frame?: Frame,
) {
  const { block, points, loose, paper } = result
  const seam = block.seams[run]
  if (!seam || !Number.isFinite(part)) return
  const q = seam.points
  const dist = (i: number, j: number) =>
    Math.hypot(
      points[4 * i] - points[4 * j],
      points[4 * i + 1] - points[4 * j + 1],
      points[4 * i + 2] - points[4 * j + 2],
    )
  const arc = [0]
  for (let j = 2; j < q.length; j += 2)
    arc.push(arc.at(-1)! + dist(block.weld[q[j - 2]], block.weld[q[j]]))
  const at = arc.at(-1)! * Math.min(1, Math.max(0, part))
  let interval = 1
  while (interval < arc.length - 1 && arc[interval] < at) interval++
  const size = arc[interval] - arc[interval - 1]
  if (!(size > 0)) return
  const t = (at - arc[interval - 1]) / size
  const a = q[2 * interval - 2],
    b = q[2 * interval - 1],
    c = q[2 * interval],
    d = q[2 * interval + 1]
  const mix = (p: ArrayLike<number>, stride: number, i: number, j: number, n: number) =>
    Array.from({ length: n }, (_, k) => p[stride * i + k] * (1 - t) + p[stride * j + k] * t)
  const left = mix(loose, 4, a, c, 3),
    right = mix(loose, 4, b, d, 3)
  const center = mix(points, 4, block.weld[a], block.weld[c], 3)
  const shown =
    frame &&
    (frame.separate
      ? [mix(frame.src, 4, a, c, 3), mix(frame.src, 4, b, d, 3)]
      : [mix(frame.src, 4, block.weld[a], block.weld[c], 3)])
  return {
    at,
    interval,
    t,
    gap: Math.hypot(...left.map((x, i) => x - right[i])),
    shownCm: shown?.[0].map((v, i) => (v + (shown[1]?.[i] ?? v)) / 20),
    shownGap: shown?.[1] ? Math.hypot(...shown[0].map((x, i) => x - shown[1][i])) : 0,
    paper: [mix(paper, 2, a, c, 2), mix(paper, 2, b, d, 2)],
    closedCm: center.map((x) => x / 10),
    openCm: left.map((x, i) => (x + right[i]) / 20),
  }
}
export type Probe = ReturnType<typeof probe>
