import type { Key } from './measurements.ts'

type Point = number[]
const path = (points: Point[]) =>
  'M' + points.map(([x, y]) => x.toFixed(2) + ',' + y.toFixed(2)).join('L')

// The renderer supplies screen x/y and camera depth. Use the longest projected
// diameter to split a section, including near-vertical wrist and forefoot rings.
function ring(points: Point[]) {
  let xx = 0,
    xy = 0,
    yy = 0
  const mx = points.reduce((sum, p) => sum + p[0], 0) / points.length
  const my = points.reduce((sum, p) => sum + p[1], 0) / points.length
  for (const p of points) {
    const x = p[0] - mx,
      y = p[1] - my
    xx += x * x
    xy += x * y
    yy += y * y
  }
  const angle = 0.5 * Math.atan2(2 * xy, xx - yy)
  const dx = Math.cos(angle),
    dy = Math.sin(angle)
  const along = points.map(([x, y]) => x * dx + y * dy)
  const [a, b] = [along.indexOf(Math.min(...along)), along.indexOf(Math.max(...along))].sort(
    (i, j) => i - j,
  )
  const arcs = [points.slice(a, b + 1), points.slice(b).concat(points.slice(0, a + 1))]
  const depth = (arc: Point[]) => arc.reduce((sum, p) => sum + p[2], 0) / arc.length
  arcs.sort((u, v) => depth(u) - depth(v))
  return {
    front: path(arcs[0]),
    back: path(arcs[1]),
    extensions: '',
    ends: [],
    left: points.reduce((p, q) => (p[0] < q[0] ? p : q)),
    right: points.reduce((p, q) => (p[0] > q[0] ? p : q)),
  }
}

export function projectTape(key: Key, points: Point[], width: number, height: number, detail = false) {
  if (points.length > 2) return ring(points)
  const [a, b] = points
  const vertical = key === 'height' || key === 'waistHeight' || key === 'kneeHeight'
  // Put plumb lines outside the silhouette, with witness lines back to the
  // actual anchors. Keep measurements along limbs directly on the limb.
  let x = 0,
    y = 0
  if (vertical) {
    const span = Math.abs(b[1] - a[1])
    const offset = detail
      ? key === 'kneeHeight'
        ? 78
        : 122
      : key === 'height'
        ? Math.max(175, span * 0.49)
        : span * (key === 'waistHeight' ? 0.31 : 0.3)
    x = Math.max(0, Math.min(width - Math.max(a[0], b[0]) - 12, offset))
  } else if (key === 'shoulder' && detail) y = -Math.min(25, Math.max(0, Math.min(a[1], b[1]) - 8))
  else if (key === 'foot') y = Math.min(29, Math.max(0, height - Math.max(a[1], b[1]) - 6))
  const ends = points.map(([u, v]) => [u + x, v + y])
  const midpoint = [(a[0] + b[0]) / 2 + x, (a[1] + b[1]) / 2 + y]
  // Attach horizontal callouts at the outside end, clear of the face and foot.
  const across = key === 'shoulder' || key === 'foot' || key === 'footWidth'
  const [left, right] = across ? [...ends].sort((a, b) => a[0] - b[0]) : [midpoint, midpoint]
  return {
    front: path(ends),
    back: '',
    extensions: x || y ? path([a, ends[0]]) + path([b, ends[1]]) : '',
    ends,
    left,
    right,
  }
}
export type TapeShape = ReturnType<typeof projectTape>
