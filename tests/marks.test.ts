import { test } from 'node:test'
import assert from 'node:assert/strict'
import { Vector3, Ray } from 'three'
import { auditSphere, intersectCharts, type Chart } from '../src/print/transfer/common.ts'
import { closedMarks } from '../src/print/transfer/marks.ts'
import { auditMarks } from '../tools/sewing/transfer/contours.ts'
import { extentConstraint } from '../src/print/transfer/extent.ts'
import { preserve } from '../src/print/transfer/preserve.ts'
import { xyz } from '../src/simulation/sewn/surface.ts'

// A colour cap on a sphere with every original UV edge split. The
// registration is tested in physical millimetres without rendering it.
const N = 16
function fixture() {
  const points = [0, 0, 1, 0, 0, -1]
  const faces: number[] = []
  const ring = (i: number, j: number) => 2 + (i - 1) * N + (j % N)
  for (let i = 1; i < N / 2; i++) {
    const lat = (i * Math.PI * 2) / N
    for (let j = 0; j < N; j++) {
      const lon = (j * Math.PI * 2) / N
      points.push(Math.sin(lat) * Math.cos(lon), Math.sin(lat) * Math.sin(lon), Math.cos(lat))
      const a = ring(i, j),
        b = ring(i, j + 1)
      if (i === 1) faces.push(0, a, b)
      else {
        const c = ring(i - 1, j),
          d = ring(i - 1, j + 1)
        faces.push(c, a, d, a, b, d)
      }
      if (i === N / 2 - 1) faces.push(1, b, a)
    }
  }
  const chart = {
    nodes: Float64Array.from(points),
    index: Uint16Array.from(faces),
  }
  const mesh = {
    positions: Float32Array.from(
      faces.flatMap((id) => points.slice(3 * id, 3 * id + 3).map((x) => x * 0.025)),
    ),
    weld: Uint16Array.from(faces),
    index: Uint16Array.from(faces, (_, i) => i),
  }
  const art = (red: (i: number) => number) => ({
    vertices: Float32Array.from(faces.flatMap((_, i) => [i, -i, red(i), 0, 0, 1])),
  })
  const cap = art((i) => Number(i < 3 * N))
  const worn = (radius: number) =>
    Float32Array.from(xyz(chart.nodes).flatMap((p) => [...p.multiplyScalar(radius).toArray(), 1]))
  return { chart, mesh, art, cap, worn }
}

test('colour contours use welded topology and physical length across UV splits', () => {
  const { mesh, cap, art } = fixture()
  const marks = closedMarks(mesh, cap)
  assert.equal(marks.length, 1)
  const [loop] = marks
  assert.ok(loop.normal.z > 0.999)
  const expected = N * 50 * Math.sin((2 * Math.PI) / N) * Math.sin(Math.PI / N)
  assert.ok(Math.abs(loop.length - expected) < 1e-5)
  assert.ok(Math.abs(loop.sites.reduce((v, p) => v + p.weight, 0) - loop.length) < 1e-9)
  assert.ok(loop.sites.every((p) => Math.abs(p.point.z - 25 * Math.cos((2 * Math.PI) / N)) < 1e-5))
  // Smooth pigment, two triangles meeting only at a point, an open rim
  // and a hole in a painted surface must not generate shape constraints.
  assert.deepEqual(
    closedMarks(
      mesh,
      art((i) => mesh.positions[3 * i + 2] * 10 + 0.5),
    ),
    [],
  )
  assert.deepEqual(
    closedMarks(
      mesh,
      art((i) => Number([0, 2].includes(Math.floor(i / 3)))),
    ),
    [],
  )
  assert.deepEqual(closedMarks(mesh, { vertices: cap.vertices.slice(0, 18 * N) }), [])
  cap.vertices[6 + 5] = 0
  assert.deepEqual(closedMarks(mesh, cap), [])
})

test('a wrap with no dominant front has one continuous boundary, independent of UV seams', () => {
  const { mesh, art, chart, worn } = fixture()
  // Split by hemisphere. Adjacent faces on opposite sides of the
  // equator have opposite normal components along the polar axis.
  const ink = art((i) => {
    const off = i - (i % 3)
    return Number([0, 1, 2].some((k) => mesh.positions[3 * (off + k) + 2] > 0.001))
  })
  const marks = closedMarks(mesh, ink)
  assert.equal(marks.length, 1)
  assert.ok(marks[0].curved)
  const q = preserve(mesh, chart, chart, worn(28), marks)
  auditSphere(q.body)
  auditSphere(q.cloth)
})

test('projected spans have the right gradient even on a wrapping contour far from the origin', () => {
  const shift = new Vector3(-0.41, 1.33, 0.72)
  const points = [1.7, 0.9, 3.1, 4.2, 2.8].map((weight, i) => {
    const point = new Vector3(
      871 + Math.sin(i * 1.5) * 4,
      -1455 + Math.cos(i * 1.5) * 3,
      122 + 2 * i,
    )
    return { point, weight, y: point.clone(), gradient: new Vector3() }
  })
  for (const curved of [true, false]) {
    const energy = extentConstraint(
      points,
      points.reduce((a, b) => a + b.weight, 0),
      curved,
    )
    points.forEach((p) => p.y.copy(p.point))
    assert.equal(energy(new Vector3()), 0)
    points.forEach((p, i) => p.y.addScaledVector(shift, 0.23 * i))
    const before = energy(shift)
    assert.ok(before > 0 && Number.isFinite(before))
    const gradients = points.map((p) => p.gradient.clone())
    points.forEach((p, i) => {
      for (const coord of ['x', 'y', 'z'] as const) {
        const initial = p.y[coord],
          h = 0.00002
        p.y[coord] = initial + h
        const plus = energy(shift)
        p.y[coord] = initial - h
        const minus = energy(shift)
        p.y[coord] = initial
        assert.ok(Math.abs((plus - minus) / (4 * h) - gradients[i][coord]) < 1e-5)
      }
    })
    assert.equal(energy(shift), before)
  }
})

test('a small inserted facet lives in the parent face, even with no original corner', () => {
  const mesh = {
    positions: Float32Array.of(0, 0, 0, 0.03, 0, 0, 0, 0.03, 0),
    index: Uint16Array.of(0, 1, 2),
    weld: Uint16Array.of(0, 1, 2),
  }
  const points = [
    [0, 0],
    [1, 0],
    [0, 1],
    [0.25, 0.25],
    [0.5, 0.25],
    [0.25, 0.5],
  ]
  const ids = [3, 4, 5, 0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4, 2, 0, 3, 2, 3, 5]
  const art = {
    local: Float32Array.from(ids.flatMap((i) => points[i])),
    parentOf: new Uint32Array(ids.length / 3),
    vertices: Float32Array.from(ids.flatMap((_, i) => [0, 0, 0, Number(i < 3), 0, 1])),
  }
  const marks = closedMarks(mesh, art)
  assert.equal(marks.length, 1)
  assert.ok(Math.abs(marks[0].length - 7.5 * (2 + Math.SQRT2)) < 1e-5)
  for (const p of marks[0].sites) {
    assert.equal(p.face, 0)
    assert.ok(p.bary.every((x) => x >= 0.25))
  }
})

function ringRadius(body: Chart, cloth: Chart, physical: Float32Array) {
  const d = xyz(body.nodes),
    q = xyz(cloth.nodes)
  const world = xyz(physical, 1, 4)
  const hits: number[] = []
  for (let j = 0; j < N; j++) {
    const ray = new Ray(new Vector3(), d[2 + j])
    for (let i = 0; i < cloth.index.length; i += 3) {
      const [a, b, c] = cloth.index.subarray(i, i + 3)
      const hit = ray.intersectTriangle(q[a], q[b], q[c], false, new Vector3())
      if (!hit) continue
      const u = q[b].clone().sub(q[a]),
        v = q[c].clone().sub(q[a]),
        r = hit.sub(q[a])
      const n = u.clone().cross(v)
      const x = n.dot(r.clone().cross(v)) / n.lengthSq()
      const y = n.dot(u.cross(r)) / n.lengthSq()
      const p = world[a]
        .clone()
        .multiplyScalar(1 - x - y)
        .addScaledVector(world[b], x)
        .addScaledVector(world[c], y)
      hits.push(Math.hypot(p.x, p.y))
      break
    }
  }
  assert.equal(hits.length, N)
  return hits.reduce((a, b) => a + b, 0) / N
}

test('the outline audit recovers the shared edge of separately rounded GLB coordinates', () => {
  const { mesh, cap, chart, worn } = fixture()
  const marks = closedMarks(mesh, cap)
  const site = marks[0].sites[marks[0].edges[0][1]]
  const s = Math.fround(0.8),
    t = Math.fround(0.2)
  assert.ok(s + t > 1)
  site.bary = [1 - s - t, s, t]
  const world = xyz(worn(25), 1, 4)
  assert.equal(auditMarks(marks, chart, chart, world)[0].segments, N)
  site.bary = [-0.01, 0.81, 0.2]
  assert.throws(() => auditMarks(marks, chart, chart, world))
})

test('a larger garment can keep the cap size without editing the blank, stitches or design', () => {
  const { mesh, cap, chart, worn } = fixture()
  const body = structuredClone(chart),
    cloth = structuredClone(chart)
  const marks = closedMarks(mesh, cap)
  assert.equal(preserve(mesh, body, cloth, worn(25), []).body, body)
  assert.equal(preserve(mesh, body, cloth, worn(25), marks).cloth, cloth)
  const actual = worn(28)
  const moved = preserve(mesh, body, cloth, actual, marks)
  const delta = Math.abs(
    ringRadius(moved.body, moved.cloth, actual) - 25 * Math.sin((2 * Math.PI) / N),
  )
  assert.ok(delta < 0.2, `ring radius error ${delta} mm`)
  const world = xyz(actual, 1, 4)
  const [before] = auditMarks(marks, body, cloth, world)
  const [after] = auditMarks(marks, moved.body, moved.cloth, world)
  assert.equal(before.axisCount, 321)
  assert.equal(before.segments, N)
  assert.ok(after.segments > N)
  assert.ok(after.absoluteWidthDifferenceMm.mean < before.absoluteWidthDifferenceMm.mean * 0.2)
  auditSphere(moved.body)
  auditSphere(moved.cloth)
  intersectCharts(moved.body, moved.cloth, () => {})
  assert.deepEqual(body, chart)
  assert.deepEqual(cloth, chart)
  assert.deepEqual(actual, worn(28))
  assert.deepEqual(preserve(mesh, body, cloth, actual, marks), moved)
})
