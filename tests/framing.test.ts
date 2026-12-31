import { test } from 'node:test'
import assert from 'node:assert/strict'
import { bodyBounds, bodySpan, detailBounds } from '../src/engine/framing.ts'

// Asymmetric arms, one hand reaching forward, and an off-axis foot.
// The widest projection is not the frontal one.
const positions = [-0.2, 0, 0.14, 0, 1.8, 0, -0.75, 1.2, -0.13, 0.55, 0.9, 0.63, 0.1, 0.12, -0.18]

test('one body frame contains full turns in a split pane, portrait and landscape', () => {
  const bounds = bodyBounds(positions, 1.8)
  assert.ok(bounds.width > 1.3)
  for (const [w, h] of [
    [167, 480],
    [390, 350],
    [844, 390],
  ]) {
    const span = bodySpan(bounds, w, h, 1)
    for (let i = 0; i < 360; i++) {
      const a = (Math.PI * i) / 180
      const turned = []
      for (let j = 0; j < positions.length; j += 3) {
        const x = positions[j] * Math.cos(a) + positions[j + 2] * Math.sin(a)
        const y = positions[j + 1] - 0.9
        const z = positions[j + 2] * Math.cos(a) - positions[j] * Math.sin(a)
        turned.push(x, y + 0.9, z)
        assert.ok(Math.abs(x) * 2 < (span * w) / h)
        for (const pitch of [-0.75, 0, 0.12, 0.75])
          assert.ok(Math.abs(y * Math.cos(pitch) - z * Math.sin(pitch)) * 2 < span)
      }
      assert.ok(Math.abs(bodySpan(bodyBounds(turned, 1.8), w, h, 1) - span) < 1e-10)
    }
    assert.equal(bodySpan(bounds, w, h, 2), span / 2)
  }
})
test('rotating details track a real 3D center, including narrow and point selections', () => {
  const { center, diameter } = detailBounds([
    [20, 2, -10],
    [20, 2, 15],
    [26, 4, 20],
  ])
  assert.deepEqual(center, [23, 3, 5])
  assert.ok(Math.abs(diameter - Math.hypot(6, 2, 30)) < 1e-10)
  assert.deepEqual(detailBounds([[4, 5, 6]]), { center: [4, 5, 6], diameter: 0 })
})
