import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { defaults } from '../src/engine/measurements.ts'
import { createTemplate } from '../src/engine/mesh.ts'
import { assemble, solveReference } from '../src/simulation/membrane.ts'
import { pattern, fitMetric, settings } from '../src/simulation/pattern.ts'
import { experiment, report } from '../src/simulation/report.ts'
import { field } from '../src/simulation/field.ts'

const template = readFileSync(new URL('../public/garment.bin', import.meta.url))
const fit = await createTemplate(new Uint8Array(template).buffer)
const mesh = await fit(defaults)
const p = pattern(mesh)

function cylinder(radius: number, scale: number) {
  const n = 48,
    height = 0.2,
    chord = 2 * radius * Math.sin(Math.PI / n)
  const body = new Float32Array(n * 6),
    normals = new Float32Array(n * 6)
  const triangles = new Uint32Array(n * 6),
    metric = new Float32Array(n * 8)
  for (let i = 0; i < n; i++) {
    const t = (2 * Math.PI * i) / n,
      x = Math.cos(t),
      y = Math.sin(t),
      j = (i + 1) % n
    for (let k = 0; k < 2; k++) {
      body.set([radius * x, radius * y, height * k], (k * n + i) * 3)
      normals.set([x, y, 0], (k * n + i) * 3)
      metric.set(
        [1 / (scale * chord), 0, 1 / (scale * height), (scale * scale * chord * height) / 2],
        8 * i + 4 * k,
      )
    }
    triangles.set([i, j, i + n, j + n, i + n, j], 6 * i)
  }
  const run = solveReference(assemble({ body, normals, triangles }, metric), 8)
  assert.ok(run.gap.every((x) => x === 0))
  return (settings.stiffness * run.gradient.reduce((a, b) => a + b, 0)) / (n * chord * height)
}

test('cylindrical membrane reproduces Laplace pressure in pascals and carries no compression', () => {
  for (const radius of [0.025, 0.05, 0.1]) {
    // Cauchy tension per deformed length for equibiaxial stretch.
    const expected = (settings.stiffness * 0.08) / radius
    assert.ok(Math.abs(cylinder(radius, 0.92) - expected) < 0.01)
    assert.equal(cylinder(radius, 1.1), 0)
  }
})
test('only cross-panel half-edges are counted as candidate stitches', () => {
  assert.equal(p.pieces.length, 11)
  assert.equal(p.joins.length, 15)
  assert.equal(p.boundaries.length / 2, 3012)
  assert.equal(p.internalCuts, 1044)
  assert.equal(
    p.joins.reduce((a, j) => a + j.edges, 0),
    3012,
  )
  const weld = mesh.weld.slice()
  weld[weld.indexOf(p.boundaries[0])] = p.body.length / 3
  assert.throws(() => pattern({ ...mesh, weld }), /缝边/)
})
test('preserve each chart group area under redistribution, and total area under uniform reduction', () => {
  for (const cut of ['panels', 'uniform'] as const) {
    const { metric, scales } = fitMetric(p, 8, cut)
    const area = metric.reduce((s, a, i) => (i % 4 === 3 ? s + a : s), 0)
    assert.ok(Math.abs(area - p.total * 0.92 ** 2) < 1e-7)
    p.pieces.forEach((piece, i) => {
      const target = (cut === 'panels' ? piece.pixels * p.nominal ** 2 : piece.area) * 0.92 ** 2
      assert.ok(Math.abs(piece.area * scales[i] ** 2 - target) < 1e-8)
    })
  }
})
test('contact resolves, measured pressure scales with stiffness and raw UV stays independent', async () => {
  const run = await experiment(p, 8, 'panels')
  const a = report(p, run, settings)
  const b = report(p, run, { ...settings, stiffness: 500 })
  assert.ok(run.gap.every((x) => Number.isFinite(x) && x >= 0))
  assert.ok(
    run.pressure.every((v, i) => Number.isFinite(v) && v >= 0 && (v === 0 || run.gap[i] < 1e-6)),
  )
  assert.ok(a.residual99KPa < 0.005)
  assert.equal(a.shortGroups, 12)
  assert.equal(a.shortEdges, 1558)
  assert.ok(Math.abs(a.shortSeamFraction - 0.67225) < 0.001)
  const elastic = report(p, run, { ...settings, maxStretch: 100 })
  assert.ok(elastic.shortEdges < a.shortEdges && elastic.shortGroups < a.shortGroups)
  assert.ok(a.overall.withinRawStretch > 0.79 && a.overall.withinRawStretch < 0.8)
  assert.ok(a.overall.near > 0.98 && a.overall.near < 1 && a.overall.loaded < a.overall.near)
  assert.equal(b.overall.p95KPa, a.overall.p95KPa * 2)
  assert.equal(b.overall.near, a.overall.near)
  assert.ok(
    Math.abs(
      a.regions.reduce((s, r) => s + r.loaded * r.areaCm2, 0) - a.overall.loaded * a.overall.areaCm2,
    ) < 1e-6,
  )
  for (const mode of ['raw', 'gap', 'stretch', 'pressure'] as const) {
    const v = field(p, run, settings, mode, true)
    assert.equal(v.positions.length, mesh.index.length * 3)
    assert.ok(v.colors.every((x) => Number.isFinite(x) && x >= 0 && x <= 1))
    assert.ok(!v.sample(1).includes('NaN'))
  }
  const c = report(p, await experiment(p, 8, 'zoned'), settings)
  assert.equal(c.overall.withinRawStretch, a.overall.withinRawStretch)
  assert.ok(c.restAreaM2 > a.restAreaM2)
  assert.ok(c.overall.highPressure < a.overall.highPressure * 0.4)
  for (const name of ['手与指', '踝部']) {
    assert.ok(
      c.regions.find((r) => r.name === name)!.p95KPa < a.regions.find((r) => r.name === name)!.p95KPa,
    )
  }
})
