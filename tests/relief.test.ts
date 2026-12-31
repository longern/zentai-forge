import { test } from 'node:test'
import assert from 'node:assert/strict'
import { Vector3 } from 'three'
import { reliefMm } from '../src/simulation/sewn/metric.ts'
import { seamRecovery, stretchLoss } from '../src/simulation/sewn/relief.ts'

function near(actual: number, expected: number, tolerance = 1e-7) {
  assert.ok(
    Math.abs(actual - expected) <= tolerance * Math.max(1, Math.abs(expected)),
    `${actual} vs ${expected}`,
  )
}

test('inverse strain derivative agrees with central differences for an oblique 3-D face', () => {
  for (const a of [
    [1.8, 0.14, 0.07, 0.1, 1.1, -0.32],
    [0.8, 0, -0.5, -0.3, 1.64, 0.58],
    [1.45, 0.75, 0.35, 0.8, 0.62, 1.12],
  ]) {
    const F = Float64Array.from(a)
    const { value, derivative } = stretchLoss(F, reliefMm)!
    const h = 1e-6
    for (let i = 0; i < 6; i++) {
      const v = (sign: number) => {
        const g = F.slice()
        g[i] += sign * h
        return stretchLoss(g, reliefMm)!.value
      }
      near((v(1) - v(-1)) / (2 * h), derivative[i], 3e-6)
    }
    near(stretchLoss(F, 2 * reliefMm)!.value, value * 4)
    assert.deepEqual(Array.from(F), a)
  }
})

test('the design threshold is inactive below 45% and symmetric on equibiaxial extension', () => {
  for (const scale of [0.7, 1, 1.45]) {
    const F = Float64Array.of(0, scale, 0, 0, 0, -scale)
    assert.equal(stretchLoss(F, reliefMm), undefined)
  }
  const F = Float64Array.of(0, 1.6, 0, 0, 0, -1.6)
  const s = stretchLoss(F, reliefMm)!
  near(s.value, 0.5 * (0.15 * reliefMm) ** 2)
  near(s.derivative[1], -s.derivative[5])
  near(s.derivative[1] - s.derivative[5], 0.15 * reliefMm ** 2)
  assert.ok(s.derivative.every((x, i) => i === 1 || i === 5 || x === 0))
})

test('loaded seam corrections rotate with the chart and cannot bleed into nearby disconnected material', () => {
  // Two lips facing each other, plus a third disconnected triangle in
  // the recovery radius. Only the shorter lip exceeds the planning limit.
  const b = {
    paperNodes: 9,
    triangles: Uint16Array.of(0, 2, 1, 3, 4, 5, 6, 8, 7),
    weld: Uint16Array.of(0, 1, 2, 0, 1, 3, 4, 5, 6),
    seams: [{ key: 's', points: Uint16Array.of(0, 3, 1, 4) }],
  }
  const chart = Float64Array.of(0, 0, 10, 0, 0, 8, 0, -2, 12, -2, 0, -9, 5, 1, 7, 1, 7, 2)
  const p = [new Vector3(1, 0, 1), new Vector3(1, 16, 1)]
  const update = seamRecovery(b, chart, p)
  assert.ok(update[0] < 0 && update[2] > 0 && update[4] < 0)
  assert.ok(update.every((v, i) => (i < 6 && i % 2 === 0) || v === 0))
  near(update[0], -update[2])
  const rotated = chart.map((v, i) => (i % 2 ? chart[i - 1] + 300 : 100 - chart[i + 1]))
  const u = seamRecovery(b, rotated, p)
  u.forEach((v, i) => near(v, i % 2 ? update[i - 1] : -update[i + 1]))
  const reverse = { ...b, seams: [{ key: 's', points: Uint16Array.of(4, 1, 3, 0) }] }
  assert.deepEqual(seamRecovery(reverse, chart, p), update)
  const reference = p.map((v) => v.clone().sub(new Vector3(0, 5, 0)))
  const drifted = seamRecovery(b, chart, p, undefined, reference)
  assert.ok(drifted[0] < update[0] && drifted[2] < update[2])
  near(drifted[2] - drifted[0], update[2] - update[0])
  const opposite = seamRecovery(reverse, chart, p, undefined, reference)
  drifted.forEach((v, i) => near(opposite[i], v))
  const lifted = p.map((v) => v.clone().sub(new Vector3(0, 0, 20)))
  assert.deepEqual(seamRecovery(b, chart, p, undefined, lifted), update)
  p[1].y = 14
  assert.ok(seamRecovery(b, chart, p).every((v) => v === 0))
  p[1].y = 19
  const both = seamRecovery(b, chart, p)
  assert.ok(both[0] < 0 && both[2] > 0 && both[6] < 0 && both[8] > 0)
  assert.ok(both.slice(12).every((v) => v === 0))
  assert.equal(p[1].y, 19)
  assert.equal(chart[2], 10)
})
