import { test } from 'node:test'
import assert from 'node:assert/strict'
import type { Block } from '../src/simulation/sewn/template.ts'
import { checkedLayout, inspectRims } from '../src/simulation/sewn/placement.ts'
import { basis } from '../src/simulation/sewn/metric.ts'
import { cutLayout } from '../src/simulation/sewn/allowance.ts'

function squares() {
  const block = {
    paperNodes: 10,
    panels: ['P', 'Q'],
    mmPerPixel: 1,
    triangles: Uint16Array.from(
      [0, 1, 2, 3, 4]
        .slice(0, 4)
        .flatMap((i) => [0, 5].flatMap((o) => [o + i, o + ((i + 1) % 4), o + 4])),
    ),
    panel: new Uint8Array([0, 1, 0, 1, 0, 1, 0, 1]),
    seams: [{ key: 'perimeter', points: new Uint16Array([0, 5, 1, 6, 2, 7, 3, 8, 0, 5]) }],
  } as Block
  const box = (x: number, w: number) => [x, 20, x, 80, x + w, 80, x + w, 20, x + w / 2, 50]
  return {
    block,
    standard: new Float64Array([...box(40, 44), ...box(100, 48)]),
    overlap: new Float64Array([...box(40, 67), ...box(100, 48)]),
  }
}
test('rigid placement preserves every material edge, including interior points, through a grade overlap', () => {
  const { block, standard, overlap } = squares()
  const copy = overlap.slice()
  assert.ok(inspectRims(block, overlap).between > 0)
  const { paper, rims } = checkedLayout(block, overlap, standard)
  assert.deepEqual(rims, { self: 0, between: 0 })
  assert.deepEqual(overlap, copy)
  assert.notEqual(paper, overlap)
  const original = basis(overlap, block.triangles)
  basis(paper, block.triangles).forEach((v, i) => assert.ok(Math.abs(v - original[i]) < 1e-9))
  for (const base of [0, 10]) {
    for (let i = base; i < base + 10; i++) {
      const j = base + (i % 2)
      assert.ok(Math.abs(paper[i] - overlap[i] - (paper[j] - overlap[j])) < 1e-9)
    }
  }
  assert.deepEqual(cutLayout(block, paper, block.mmPerPixel, 6).problems, [])
  assert.equal(checkedLayout(block, paper, standard).paper, paper)
})
test('fixed nets, impossible sheets, and self-crossings remain unmodified and keep their failures', () => {
  const { block, standard, overlap } = squares()
  const fixed = checkedLayout(block, overlap)
  assert.equal(fixed.paper, overlap)
  assert.ok(fixed.rims.between > 0)
  const tiny = checkedLayout({ ...block, mmPerPixel: 0.05 }, overlap, standard)
  assert.equal(tiny.paper, overlap)
  assert.ok(tiny.rims.between > 0)
  const inverted = overlap.slice()
  inverted.set([107, 80, 40, 80], 2)
  const bad = checkedLayout(block, inverted, standard)
  assert.equal(bad.paper, inverted)
  assert.ok(bad.rims.self > 0)
})
