import { Box3, Triangle, Vector3 } from 'three'

// All collision and acceptance tests use millimetres and JS doubles.
// The narrow phase works on entire triangles including co-planar edges.
export type Indices = Uint16Array | Uint32Array
export type Coordinates = Float32Array | Float64Array
export const xyz = (x: Coordinates, scale = 1, stride = 3) =>
  Array.from({ length: x.length / stride }, (_, i) =>
    new Vector3().fromArray(x, i * stride).multiplyScalar(scale),
  )
export const vertices = (t: Triangle) => [t.a, t.b, t.c]
export const middle = (t: Triangle) => t.getMidpoint(new Vector3())

const relative = new Vector3(),
  edge = new Vector3(),
  normal = new Vector3()
const du = new Vector3(),
  dv = new Vector3(),
  tmp = new Vector3()
const epsilon = 1e-7 // mm, below GPU position precision

function cuts(x: Vector3, y: Vector3, t: Triangle) {
  const n = t.getNormal(normal)
  const h = relative.subVectors(x, t.a).dot(n)
  const k = relative.subVectors(y, t.a).dot(n)
  if ((h > epsilon && k > epsilon) || (h < -epsilon && k < -epsilon) || Math.abs(h - k) < 1e-12)
    return false
  const a = h / (h - k)
  if (a < -1e-8 || a > 1.00000001) return false
  const p = edge.lerpVectors(x, y, a)
  return t.containsPoint(p)
}

const area = (o: Vector3, p: Vector3, q: Vector3, n: Vector3) =>
  du.subVectors(p, o).cross(dv.subVectors(q, o)).dot(n)

function coplanar(a: Triangle, b: Triangle, shared: number) {
  const n = a.getNormal(new Vector3())
  if (!vertices(b).every((v) => Math.abs(n.dot(relative.subVectors(v, a.a))) <= epsilon))
    return false
  const p = vertices(a),
    q = vertices(b)
  for (let i = 0; i < 3; i++) {
    const x = p[i],
      y = p[(i + 1) % 3]
    if (!q.includes(x) && b.containsPoint(x)) return true
    if (!p.includes(q[i]) && a.containsPoint(q[i])) return true
    for (let j = 0; j < 3; j++) {
      const r = q[j],
        s = q[(j + 1) % 3]
      if (area(x, y, r, n) * area(x, y, s, n) < 0 && area(r, s, x, n) * area(r, s, y, n) < 0)
        return true
      if (
        shared === 0 &&
        Math.abs(area(x, y, r, n)) < 1e-9 &&
        relative.subVectors(r, x).dot(tmp.subVectors(r, y)) <= 0
      )
        return true
    }
  }
  // Shared-edge neighbours are allowed to meet on the edge only.
  if (shared === 2) {
    const [u, v] = p.filter((x) => q.includes(x))
    return (
      area(
        u,
        v,
        p.find((x) => !q.includes(x))!,
        n,
      ) *
        area(
          u,
          v,
          q.find((x) => !p.includes(x))!,
          n,
        ) >
      0
    )
  }
  return false
}

export function crosses(a: Triangle, b: Triangle, self = false) {
  const has = (t: Triangle, v: Vector3) => v === t.a || v === t.b || v === t.c
  const common = self ? Number(has(b, a.a)) + Number(has(b, a.b)) + Number(has(b, a.c)) : 0
  if (common === 3) return true
  if (common < 2) {
    if (!common) {
      if (
        cuts(a.a, a.b, b) ||
        cuts(a.b, a.c, b) ||
        cuts(a.c, a.a, b) ||
        cuts(b.a, b.b, a) ||
        cuts(b.b, b.c, a) ||
        cuts(b.c, b.a, a)
      )
        return true
    } else {
      const [p, q] = vertices(a).filter((x) => !has(b, x)),
        [r, s] = vertices(b).filter((x) => !has(a, x))
      if (cuts(p, q, b) || cuts(r, s, a)) return true
    }
  }
  // Cheap rejection avoids allocating arrays for non-coplanar pairs.
  const n = a.getNormal(normal)
  if (
    Math.abs(n.dot(relative.subVectors(b.a, a.a))) > epsilon ||
    Math.abs(n.dot(relative.subVectors(b.b, a.a))) > epsilon ||
    Math.abs(n.dot(relative.subVectors(b.c, a.a))) > epsilon
  )
    return false
  return coplanar(a, b, common)
}

type Branch = { box: Box3; start: number; stop: number; left?: Branch; right?: Branch }
type Hit = { face: number; point: Vector3; distance: number }
export type Pair = [number, number]
function distance(b: Box3, p: Vector3) {
  const x = Math.max(b.min.x - p.x, p.x - b.max.x, 0)
  const y = Math.max(b.min.y - p.y, p.y - b.max.y, 0)
  const z = Math.max(b.min.z - p.z, p.z - b.max.z, 0)
  return x * x + y * y + z * z
}
function contains(b: Box3, a: Box3) {
  return (
    b.max.x >= a.min.x &&
    b.min.x <= a.max.x &&
    b.max.y >= a.min.y &&
    b.min.y <= a.max.y &&
    b.max.z >= a.min.z &&
    b.min.z <= a.max.z
  )
}

export class Surface {
  readonly faces: Triangle[]
  readonly normals: Vector3[]
  readonly order: number[]
  readonly boxes: Box3[]
  private tree?: Branch
  readonly points: Vector3[]
  readonly indices: Indices
  constructor(points: Vector3[], indices: Indices) {
    this.points = points
    this.indices = indices
    this.normals = points.map(() => new Vector3())
    this.faces = Array.from({ length: indices.length / 3 }, (_, f) => {
      const a = indices[3 * f],
        b = indices[3 * f + 1],
        c = indices[3 * f + 2]
      const t = new Triangle(points[a], points[b], points[c])
      const v = du.subVectors(t.b, t.a).cross(dv.subVectors(t.c, t.a))
      if (!(v.lengthSq() > 1e-18)) throw Error('检测到退化三角形')
      this.normals[a].add(v)
      this.normals[b].add(v)
      this.normals[c].add(v)
      return t
    })
    this.normals.forEach((n) => n.normalize())
    this.order = this.faces.map((_, i) => i)
    this.boxes = this.faces.map((t) => new Box3().setFromPoints([t.a, t.b, t.c]))
  }

  // A moving garment can be rejected by the fixed body BVH before
  // any self query. Build its own tree only on the first query.
  get root(): Branch {
    if (this.tree) return this.tree
    const centres = this.faces.map(middle)
    const build = (lo: number, hi: number): Branch => {
      const box = new Box3()
      for (let i = lo; i < hi; i++) box.union(this.boxes[this.order[i]])
      const node: Branch = { box, start: lo, stop: hi }
      if (hi - lo > 8) {
        const s = box.getSize(tmp)
        const axis = s.x >= s.y && s.x >= s.z ? 'x' : s.y >= s.z ? 'y' : 'z'
        const mid = (lo + hi) >> 1
        const sorted = this.order.slice(lo, hi).sort((a, b) => centres[a][axis] - centres[b][axis])
        for (let i = lo; i < hi; i++) this.order[i] = sorted[i - lo]
        node.left = build(lo, mid)
        node.right = build(mid, hi)
      }
      return node
    }
    return (this.tree = build(0, this.order.length))
  }

  private query(p: Vector3, n: Branch, hit: Hit) {
    if (n.left && n.right) {
      const dl = distance(n.left.box, p),
        dr = distance(n.right.box, p)
      const first = dl < dr ? n.left : n.right,
        second = dl < dr ? n.right : n.left
      if (Math.min(dl, dr) < hit.distance) this.query(p, first, hit)
      if (Math.max(dl, dr) < hit.distance) this.query(p, second, hit)
    } else {
      for (let i = n.start; i < n.stop; i++) {
        const f = this.order[i]
        if (distance(this.boxes[f], p) > hit.distance) continue
        const q = this.faces[f].closestPointToPoint(p, tmp)
        const d = q.distanceToSquared(p)
        if (d < hit.distance) {
          hit.distance = d
          hit.face = f
          hit.point.copy(q)
        }
      }
    }
  }
  nearest(x: Vector3) {
    const h: Hit = { face: -1, distance: Infinity, point: new Vector3() }
    this.query(x, this.root, h)
    const i = 3 * h.face
    const w = this.faces[h.face].getBarycoord(h.point, new Vector3())
    if (!w) throw Error('曲面投影失败')
    const n = new Vector3()
      .addScaledVector(this.normals[this.indices[i]], w.x)
      .addScaledVector(this.normals[this.indices[i + 1]], w.y)
      .addScaledVector(this.normals[this.indices[i + 2]], w.z)
      .normalize()
    return { face: h.face, point: h.point, distance: Math.sqrt(h.distance), normal: n, w }
  }

  // Traversal order matters when the resulting planes are packed.
  // A query appends every body triangle met by a single fabric face.
  faceQuery(other: Surface) {
    const self = other === this,
      root = other.root
    const walk = (i: number, box: Box3, node: Branch, result: Pair[]) => {
      if (!contains(box, node.box)) return
      if (node.left && node.right) {
        walk(i, box, node.left, result)
        walk(i, box, node.right, result)
      } else {
        for (let k = node.start; k < node.stop; k++) {
          const j = other.order[k]
          if (self && i >= j) continue
          if (contains(box, other.boxes[j]) && crosses(this.faces[i], other.faces[j], self))
            result.push([i, j])
        }
      }
    }
    return (face: number, result: Pair[]) => walk(face, this.boxes[face], root, result)
  }

  intersections(other: Surface = this) {
    const result: Pair[] = []
    const query = this.faceQuery(other)
    for (let f = 0; f < this.faces.length; f++) query(f, result)
    return result
  }

  // Oriented solid angle. For two disjoint connected closed surfaces, a
  // single point distinguishes enclosure from two disconnected side-by-side
  // components. Check both directions so an inside-out nesting cannot pass.
  winding(x: Vector3) {
    let angle = 0
    for (const t of this.faces) {
      const a = du.subVectors(t.a, x),
        b = dv.subVectors(t.b, x),
        c = relative.subVectors(t.c, x)
      const p = a.length(),
        q = b.length(),
        r = c.length()
      angle += Math.atan2(
        a.dot(tmp.crossVectors(b, c)),
        p * q * r + a.dot(b) * r + b.dot(c) * p + c.dot(a) * q,
      )
    }
    return angle / (2 * Math.PI)
  }
}
