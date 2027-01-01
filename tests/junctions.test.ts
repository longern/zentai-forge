import { test } from 'node:test'
import assert from 'node:assert/strict'
import { Vector3 } from 'three'
import { intersectCharts, type Chart } from '../src/print/transfer/common.ts'
import { fair } from '../src/print/transfer/fair.ts'

function chart(points: Vector3[], indices: number[]): Chart {
  const nodes = new Float64Array(points.length * 3)
  for (const [i, point] of points.entries())
    point
      .clone()
      .normalize()
      .toArray(nodes, 3 * i)
  return { nodes, index: Uint32Array.from(indices) }
}

// Make the same polyhedron twice, using opposite diagonals on each face
// and reversing the vertex ids on the second copy. Physical trapezoids
// do not meet at the chart-space midpoint of each diagonal.
function box(reverse: boolean) {
  const points = Array.from(
    { length: 8 },
    (_, i) => new Vector3(i & 1 ? 1 : -1, i & 2 ? 1 : -1, i & 4 ? 1 : -1),
  )
  const indices: number[] = []
  for (let k = 0; k < 3; k++) {
    const axis = 1 << k,
      u = 1 << ((k + 1) % 3),
      v = 1 << ((k + 2) % 3)
    for (const h of [0, axis]) {
      const a = h,
        b = h | (h ? u : v),
        c = h | u | v,
        d = h | (h ? v : u)
      if (reverse) indices.push(d, a, b, d, b, c)
      else indices.push(a, b, c, a, c, d)
    }
  }
  if (reverse) {
    points.reverse()
    indices.forEach((v, i) => (indices[i] = 7 - v))
  }
  const model = chart(points, indices)
  const xyz = points.map(({ x, y, z }) => new Vector3(x * (10 + 2 * y), 8 * y, 12 * z))
  return { model, xyz }
}

function mismatch(a: Chart, b: Chart, A: Vector3[], B: Vector3[]) {
  const at = (chart: Chart, x: Vector3[], f: number, u: number, v: number) => {
    const i = chart.index,
      o = 3 * f
    return x[i[o]]
      .clone()
      .multiplyScalar(1 - u - v)
      .addScaledVector(x[i[o + 1]], u)
      .addScaledVector(x[i[o + 2]], v)
  }
  let worst = 0
  const { residual } = intersectCharts(a, b, (f, g, p, n) => {
    for (let j = 0; j < n * 4; j += 4)
      worst = Math.max(
        worst,
        at(a, A, f, p[j], p[j + 1]).distanceTo(at(b, B, g, p[j + 2], p[j + 3])),
      )
  })
  assert.ok(residual < 1e-12)
  return worst
}

test('crossing edges slide to the same physical point across reversed half-edges and worker clones', () => {
  const { model: a, xyz: A } = box(false)
  const { model: b, xyz: B } = box(true)
  const before = mismatch(a, b, A, B)
  assert.ok(before > 1)
  const original = structuredClone({
    a,
    b,
    A: A.map((v) => v.toArray()),
    B: B.map((v) => v.toArray()),
  })
  const junctions = fair(a, b, A, B)
  const corrected = { ...b, junctions }
  const after = mismatch(a, corrected, A, B)
  assert.ok(after < 0.05 * before, String(after))
  const cached = structuredClone({ a, b: corrected })
  assert.equal(mismatch(cached.a, cached.b, A, B), after)
  assert.deepEqual({ a, b, A: A.map((v) => v.toArray()), B: B.map((v) => v.toArray()) }, original)
  assert.throws(() => mismatch({ ...a, nodes: a.nodes.slice() }, corrected, A, B), /不匹配/)
  cached.b.junctions.shift.fill(10)
  assert.throws(() => mismatch(cached.a, cached.b, A, B), /不匹配|覆盖/)
})

test('interior vertices move in the opposing simplex, in either transfer direction', () => {
  const { model: a, xyz: A } = box(false)
  const B = A.slice()
  const directions = A.map((_, i) => new Vector3().fromArray(a.nodes, 3 * i))
  const indices: number[] = []
  for (let k = 0; k < a.index.length; k += 3) {
    const [u, v, w] = a.index.slice(k, k + 3)
    const center = B.length
    B.push(
      A[u]
        .clone()
        .add(A[v])
        .add(A[w])
        .multiplyScalar(1 / 3),
    )
    directions.push(
      directions[u]
        .clone()
        .multiplyScalar(0.5)
        .addScaledVector(directions[v], 0.3)
        .addScaledVector(directions[w], 0.2),
    )
    indices.push(u, v, center, v, w, center, w, u, center)
  }
  const b = chart(directions, indices)
  const before = mismatch(a, b, A, B)
  assert.ok(before > 2)
  const forward = mismatch(a, { ...b, junctions: fair(a, b, A, B) }, A, B)
  const reverse = mismatch(b, { ...a, junctions: fair(b, a, B, A) }, B, A)
  assert.ok(forward < 0.05 * before, String(forward))
  assert.ok(Math.abs(forward - reverse) < 1e-9)
})

test('a vertex exactly on the other chart edge stays anchored on shared boundary segments', () => {
  const { model: a, xyz: A } = box(false)
  const i = a.index[0],
    j = a.index[1]
  const B = A.concat(A[i].clone().lerp(A[j], 0.5))
  const dirs = A.map((_, k) => new Vector3().fromArray(a.nodes, 3 * k))
  dirs.push(dirs[i].clone().lerp(dirs[j], 0.5))
  const indices: number[] = []
  for (let k = 0; k < a.index.length; k += 3) {
    const face = Array.from(a.index.slice(k, k + 3))
    if (face.includes(i) && face.includes(j)) {
      const start = face.findIndex((v, l) => v !== i && v !== j)
      const u = face[(start + 1) % 3],
        v = face[(start + 2) % 3],
        w = face[start]
      indices.push(w, u, A.length, w, A.length, v)
    } else indices.push(...face)
  }
  const b = chart(dirs, indices)
  const junctions = fair(a, b, A, B)
  assert.ok(junctions.shift.every((d) => d === 0))
  assert.ok(mismatch(a, { ...b, junctions }, A, B) < 1e-10)
})
