import { Box3, Vector3 } from 'three'
import { Surface, type Indices } from './surface.ts'

// Sufficient continuous separation test on a *linear* segment. A failed
// certificate is always unresolved, never converted into a pass by sampling.
const depthLimit = 13
type Points = Vector3[]
const vectors = (n: number) => Array.from({ length: n }, () => new Vector3())

// The inequalities must lie in an open hemisphere. Incremental plane/line
// intersections propose a direction. Always check that direction against
// every coefficient, even when tolerances were used in the search.
class Hemisphere {
  private readonly q = vectors(27)
  private readonly n = new Vector3()
  private readonly p = new Vector3()
  private readonly line = new Vector3()
  private readonly origin = new Vector3()
  count = 0
  add(v: Vector3) {
    const length = v.length()
    if (!(length > 1e-10 && Number.isFinite(length))) return false
    this.q[this.count++].copy(v).divideScalar(length)
    return true
  }
  separates() {
    const { q, n, p, line, origin, count } = this
    n.set(0, 0, 0)
    for (let i = 0; i < count; i++) {
      if (n.dot(q[i]) >= 1 - 1e-9) continue
      p.copy(q[i]).divideScalar(q[i].lengthSq())
      n.copy(p)
      for (let j = 0; j < i; j++) {
        if (n.dot(q[j]) >= 1 - 1e-9) continue
        line.crossVectors(q[i], q[j])
        const len2 = line.lengthSq()
        if (!(len2 >= 1e-26)) return false
        origin
          .crossVectors(line, q[i])
          .multiplyScalar((1 - p.dot(q[j])) / len2)
          .add(p)
        let lo = -Infinity,
          hi = Infinity
        for (let k = 0; k < j; k++) {
          const a = line.dot(q[k]),
            b = 1 - origin.dot(q[k])
          if (a > 0) lo = Math.max(lo, b / a)
          else if (a < 0) hi = Math.min(hi, b / a)
          else if (b > 1e-10) return false
        }
        if (lo > hi + 1e-9) return false
        n.copy(origin).addScaledVector(line, Math.max(lo, Math.min(hi, 0)))
      }
    }
    const len = n.length()
    if (!(count && len > 1e-18 && Number.isFinite(len))) return false
    for (let i = 0; i < count; i++) if (!(q[i].dot(n) > 1e-10 * len)) return false
    return true
  }
}

function stats() {
  return { sweptPairs: 0, unresolved: 0, intervals: 0, deepest: 0 }
}
type Counts = ReturnType<typeof stats>

class Interval {
  private readonly axes = new Hemisphere()
  private readonly ia = new Uint8Array(3)
  private readonly ib = new Uint8Array(3)
  private readonly first = Array.from({ length: depthLimit }, () => vectors(3))
  private readonly second = Array.from({ length: depthLimit }, () => vectors(3))
  private readonly e = new Vector3()
  private readonly f = new Vector3()
  private readonly d = new Vector3()
  private readonly D = new Vector3()
  private readonly v = new Vector3()
  private readonly u = new Vector3()
  private common = 0
  private touch = 0
  private permanent = 0
  private joined = false

  pair(x: Points, X: Points, y: Points, Y: Points, self: boolean, result: Counts) {
    result.sweptPairs++
    this.common = this.permanent = this.touch = 0
    if (self) {
      // Identity is topological, never a proximity test. A node can be
      // merged at the end of a segment but must never be split.
      for (let i = 0; i < 3; i++)
        for (let j = 0; j < 3; j++) {
          if (x[i] === y[j]) this.permanent |= 1 << (i * 3 + j)
          if (X[i] === Y[j]) {
            this.ia[this.common] = i
            this.ib[this.common++] = j
          }
        }
      if (this.common > 2) return false
      for (let i = 0; i < this.common; i++)
        for (let j = 0; j < this.common; j++) this.touch |= 1 << (this.ia[i] * 3 + this.ib[j])
    }
    this.joined =
      this.common === 2 && x[this.ia[0]] === y[this.ib[0]] && x[this.ia[1]] === y[this.ib[1]]
    return this.check(x, X, y, Y, true, 0, result)
  }
  private edge(e: Vector3, x: Points, y: Points) {
    e.subVectors(x[this.ia[1]], x[this.ia[0]])
      .add(this.v.subVectors(y[this.ib[1]], y[this.ib[0]]))
      .multiplyScalar(0.5)
  }
  private certificate(x: Points, X: Points, y: Points, Y: Points, last: boolean) {
    const { axes, u, v, d, D, e, f } = this
    axes.count = 0
    if (this.common === 2) {
      this.edge(e, x, y)
      this.edge(f, X, Y)
    }
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++) {
        const bit = 1 << (i * 3 + j)
        const shared = this.touch & bit
        if (this.permanent & bit || (this.joined && shared)) continue
        d.subVectors(x[i], y[j])
        D.subVectors(X[i], Y[j])
        if (this.common < 2) {
          // Dot products of all pairwise differences are linear in time.
          if (!axes.add(d) || (!(last && shared) && !axes.add(D))) return false
        } else {
          // Allow a rotating separating normal e(t) × r. Test all three
          // Bernstein coefficients of r · (d(t) × e(t)). Omit only the
          // exact zero at a topologically declared edge closure.
          if (
            !axes.add(v.crossVectors(d, e)) ||
            !axes.add(v.crossVectors(d, f).add(u.crossVectors(D, e)).multiplyScalar(0.5)) ||
            (!(last && shared) && !axes.add(v.crossVectors(D, f)))
          )
            return false
        }
      }
    return axes.separates()
  }
  private check(
    x: Points,
    X: Points,
    y: Points,
    Y: Points,
    last: boolean,
    depth: number,
    s: Counts,
  ): boolean {
    s.intervals++
    s.deepest = Math.max(s.deepest, depth)
    if (this.certificate(x, X, y, Y, last)) return true
    // An interval strictly before the join has no shared edge yet.
    // The two lips can be skew, so a separator perpendicular to their
    // averaged edge need not exist. A fixed normal strictly separating
    // every nonidentical vertex pair at BOTH ends certifies the whole
    // interval by linearity. Still require the rotating proof at t=1.
    if (!last && this.common === 2 && !this.joined && this.skew(x, X, y, Y)) return true
    if (depth >= depthLimit) return false
    const a = this.first[depth],
      b = this.second[depth]
    for (let i = 0; i < 3; i++) {
      a[i].addVectors(x[i], X[i]).multiplyScalar(0.5)
      b[i].addVectors(y[i], Y[i]).multiplyScalar(0.5)
    }
    return this.check(x, a, y, b, false, depth + 1, s) && this.check(a, X, b, Y, last, depth + 1, s)
  }
  private skew(x: Points, X: Points, y: Points, Y: Points) {
    this.axes.count = 0
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++) {
        if (this.permanent & (1 << (i * 3 + j))) continue
        if (
          !this.axes.add(this.d.subVectors(x[i], y[j])) ||
          !this.axes.add(this.D.subVectors(X[i], Y[j]))
        )
          return false
      }
    return this.axes.separates()
  }
}

type Branch = Surface['root']
function bounds(node: Branch, order: number[], boxes: Box3[]): Branch {
  const { start, stop } = node,
    box = new Box3()
  if (node.left && node.right) {
    const left = bounds(node.left, order, boxes),
      right = bounds(node.right, order, boxes)
    box.union(left.box).union(right.box)
    return { start, stop, box, left, right }
  }
  for (let i = start; i < stop; i++) box.union(boxes[order[i]])
  return { start, stop, box }
}

// Static BVHs miss mid-segment contacts. Enclose both endpoints of
// every vertex in the leaves and refit every ancestor for this sweep.
export function sweep(
  source: Surface,
  end: Points,
  body: Surface,
  weld?: Indices,
  unresolved?: (a: number, b: number, self: boolean) => void,
) {
  if (
    (weld?.length ?? end.length) !== source.points.length ||
    new Set(source.points).size !== source.points.length ||
    new Set(end).size !== end.length
  )
    throw Error('合缝路径节点不一致')
  const target = weld ? Array.from(weld, (i) => end[i]) : end
  for (const list of [source.points, target, body.points])
    for (const p of list)
      if (!p || !Number.isFinite(p.x + p.y + p.z)) throw Error('合缝路径坐标无效')
  const boxes = source.boxes.map((b, i) => {
    const box = b.clone(),
      k = i * 3,
      t = source.indices
    const a = target[t[k]],
      v = target[t[k + 1]],
      c = target[t[k + 2]]
    if (a === v || a === c || v === c) throw Error('合缝后三角面出现重合节点')
    return box.expandByPoint(a).expandByPoint(v).expandByPoint(c)
  })
  const root = bounds(source.root, source.order, boxes)
  const failed = new Set<number>()
  const interval = new Interval()
  const run = (self: boolean) => {
    const s = stats(),
      other = self ? source : body,
      bb = self ? boxes : body.boxes
    const x = Array<Vector3>(3),
      X = Array<Vector3>(3),
      y = Array<Vector3>(3),
      Y = Array<Vector3>(3)
    const read = (p: Points, q: Points, i: number, mesh: Surface, dest: Points) => {
      for (let k = 0; k < 3; k++) {
        const u = mesh.indices[3 * i + k]
        p[k] = mesh.points[u]
        q[k] = dest[u]
      }
    }
    const walk = (i: number, b: Box3, node: Branch) => {
      if (!node.box.intersectsBox(b)) return
      if (node.left && node.right) {
        walk(i, b, node.left)
        walk(i, b, node.right)
        return
      }
      for (let k = node.start; k < node.stop; k++) {
        const j = other.order[k]
        if ((self && j <= i) || !bb[j].intersectsBox(b)) continue
        read(y, Y, j, other, self ? target : body.points)
        if (!interval.pair(x, X, y, Y, self, s)) {
          unresolved?.(i, j, self)
          s.unresolved++
          failed.add(i)
          if (self) failed.add(j)
        }
      }
    }
    boxes.forEach((b, i) => {
      read(x, X, i, source, target)
      walk(i, b, self ? root : other.root)
    })
    return s
  }
  return { self: run(true), body: run(false), failed }
}
