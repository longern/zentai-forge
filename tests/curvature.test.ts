import { test } from 'node:test'
import assert from 'node:assert/strict'
import { hinges } from '../src/simulation/sewn/curvature.ts'

const net = Float64Array.of(0, 0, 1, 0, 0.38, 1, 0.81, -1)
const index = Uint16Array.of(0, 2, 1, 0, 1, 3)
const near = (a: number, b: number) => assert.ok(Math.abs(a - b) < 1e-10, a + ' != ' + b)

test('the edge matrix is symmetric, remains flat under affine motion and measures a folded strip', () => {
  const diagonal = new Float64Array(4)
  const D = 4
  const rows = hinges(net, index, index, diagonal, D)
  const energy = (p: number[][]) => {
    let value = 0
    for (let i = 0; i < 4; i++) {
      let sum = 0
      for (const [j, w] of rows[i]) {
        near(w, rows[j].get(i)!)
        sum += w
        for (let k = 0; k < 3; k++) value += 0.25 * w * (p[i][k] - p[j][k]) ** 2
      }
      near(sum, diagonal[i])
    }
    return value
  }
  const strip = [
    [0, 0, 0],
    [1, 0, 0],
    [0.38, 1, 0],
    [0.81, -1, 0],
  ]
  near(energy(strip.map(([u, v]) => [10 + 2 * u + v, 5 * u - 2 * v, u + v - 3])), 0)
  for (let angle = 0; angle < Math.PI; angle += 0.13) {
    strip[3] = [0.81, -Math.cos(angle), Math.sin(angle)]
    // Both altitudes and the shared edge are one millimetre.
    near(energy(strip), 1.5 * D * (1 - Math.cos(angle)))
  }
})

test('a cut transmits a moment only after sewing, in each lip’s own material frame', () => {
  // Second side translated and rotated by 90°, with twice the edge
  // length. Both material heights are 1 mm.
  const net2 = Float64Array.of(...net.subarray(0, 6), 7, 6.62, 6, 5, 6, 7)
  const t = Uint16Array.of(0, 2, 1, 4, 5, 3)
  const diagonal = new Float64Array(6)
  const open = hinges(net2, t, t, diagonal, 4)
  assert.ok(open.every((r) => !r.size))
  assert.ok(diagonal.every((d) => !d))
  const closed = hinges(net2, t, index, diagonal, 4)
  near(closed[2].get(3)!, -9)
  near(closed[2].get(1)!, 9 * (0.38 + 0.81))
  near(diagonal[2], 9)
  near(diagonal[3], 9)
  // Uniform scale leaves a hinge's energy at a fixed angle unchanged.
  const k = (s: number) =>
    hinges(
      net.map((v) => s * v),
      index,
      index,
      new Float64Array(4),
      4,
    )
  near(k(1)[0].get(3)!, k(0.5)[0].get(3)! * 0.25)
})
