import { test } from 'node:test'
import assert from 'node:assert/strict'
import { Vector3 } from 'three'
import { auditSphere, intersectCharts, type Chart } from '../src/print/transfer/common.ts'
import { closedMarks } from '../tools/sewing/transfer/marks.ts'
import { auditMarks } from '../tools/sewing/transfer/contours.ts'
import { refine } from '../src/print/transfer/motion.ts'
import { subdivide } from '../src/print/transfer/subdivide.ts'
import { xyz } from '../src/simulation/sewn/surface.ts'

// A colour cap on a sphere with every original UV edge split. The
// registration is tested in physical millimetres without rendering it.
const N = 16
function fixture(latitudes = N / 2) {
  const points = [0, 0, 1, 0, 0, -1]
  const faces: number[] = []
  const ring = (i: number, j: number) => 2 + (i - 1) * N + (j % N)
  for (let i = 1; i < latitudes; i++) {
    const lat = (i * Math.PI) / latitudes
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
      if (i === latitudes - 1) faces.push(1, b, a)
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
  // and a hole in a painted surface must not count as measured contours.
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
  const q = refine(chart, chart, worn(28), mesh)
  auditSphere(q.body)
  auditSphere(q.cloth)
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

test('all edge split combinations tile the same physical parents across UV cuts', () => {
  const { chart } = fixture()
  const trio = Array.from(chart.index.slice(0, 3))
  for (let mask = 0; mask < 8; mask++) {
    const edges: [number, number][] = []
    for (let i = 0; i < 3; i++) if (mask & (1 << i)) edges.push([trio[i], trio[(i + 1) % 3]])
    const detail = subdivide(chart, edges)
    auditSphere(detail.chart)
    const areas = new Float64Array(chart.index.length / 3)
    const counts = new Uint32Array(areas.length)
    intersectCharts(chart, { ...chart, detail }, (f, g, p, n) => {
      assert.equal(f, g)
      counts[g]++
      for (let i = 0; i < n; i++) {
        const j = i * 4,
          k = 4 * ((i + 1) % n)
        areas[g] += p[j + 2] * p[k + 3] - p[k + 2] * p[j + 3]
        assert.ok(Math.abs(p[j + 2] - p[j]) < 1e-10)
        assert.ok(Math.abs(p[j + 3] - p[j + 1]) < 1e-10)
      }
    })
    assert.equal(counts[0], edges.length + 1)
    assert.ok(areas.every((v) => Math.abs(v - 1) < 1e-10))
  }
})

test('the registration follows a translated, tilted surface without reading any artwork', () => {
  const { chart, mesh, worn } = fixture()
  const tilt = new Vector3(0.5, -0.2, 0.7).normalize()
  const z = new Vector3(0, 0, 1).applyAxisAngle(tilt, 0.65)
  const center = new Vector3(370, 610, 412)
  const physical = worn(65)
  const nodes = xyz(chart.nodes)
  for (let i = 0; i < nodes.length; i++) {
    const q = nodes[i]
    const ripple = 1.3 * Math.sin(3 * Math.atan2(q.y, q.x)) * (1 - q.z * q.z)
    q.clone()
      .multiplyScalar(65)
      .applyAxisAngle(tilt, 0.65)
      .add(center)
      .addScaledVector(z, ripple)
      .toArray(physical, 4 * i)
  }
  for (let i = 0; i < mesh.index.length; i++) {
    nodes[chart.index[i]]
      .clone()
      .multiplyScalar(65)
      .applyAxisAngle(tilt, 0.65)
      .add(center)
      .multiplyScalar(0.001)
      .toArray(mesh.positions, 3 * i)
  }
  const saved = physical.slice()
  const untouched = structuredClone(chart)
  const adjusted = refine(chart, chart, physical, mesh)
  assert.ok(adjusted.cloth.detail)
  assert.deepEqual(physical, saved)
  assert.deepEqual(chart, untouched)
  assert.deepEqual(adjusted, refine(chart, chart, physical, mesh))
  const world = xyz(physical, 1, 4)
  function verify(body: Chart, cloth: Chart) {
    const fractions = new Float64Array(chart.index.length / 3)
    let worst = 0
    intersectCharts(body, cloth, (f, g, p, n) => {
      for (let j = 0; j < n * 4; j += 4) {
        // The child addresses must be in the original face for both
        // forward colour and inverse file checks, including split edges.
        const h = (j + 4) % (n * 4)
        fractions[f] += p[j] * p[h + 1] - p[j + 1] * p[h]
        const bary = [1 - p[j] - p[j + 1], p[j], p[j + 1]]
        assert.ok(Math.min(...bary) > -1e-9)
        const at = bary.reduce((s, b, k) => s + b * nodes[chart.index[3 * f + k]].z, 0)
        if (Math.abs(at) > 1e-9) continue
        const q = new Vector3().sub(center)
        ;[1 - p[j + 2] - p[j + 3], p[j + 2], p[j + 3]].forEach((b, k) =>
          q.addScaledVector(world[chart.index[3 * g + k]], b),
        )
        worst = Math.max(worst, Math.abs(q.dot(z)))
      }
    })
    assert.ok(fractions.every((x) => Math.abs(x - 1) < 1e-9))
    return worst
  }
  const before = verify(chart, chart)
  const after = verify(adjusted.body, adjusted.cloth)
  assert.ok(before > 1 && after < before * 0.25, `tilted rim drift ${before} -> ${after}`)
})
