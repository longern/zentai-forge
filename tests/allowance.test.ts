import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  cutLayout,
  offsetPiece,
  outlines,
  planCut,
  translate,
  type XY,
  type Outline,
} from '../src/simulation/sewn/allowance.ts'
import { nearestEdge } from '../src/simulation/sewn/nearestEdge.ts'
import { referenceSpacingPx } from '../src/simulation/sewn/sourceMargin.ts'
import { decodeBlock } from '../src/simulation/sewn/template.ts'
import { createTemplate } from '../src/engine/mesh.ts'
import { defaults } from '../src/engine/measurements.ts'
import { pattern } from '../src/simulation/pattern.ts'
import { decodeTrial, digest, trialKey } from '../src/simulation/sewn/snapshot.ts'
import { trialFile } from '../src/simulation/sewn/export.ts'
import { probe } from '../src/simulation/sewn/probe.ts'
import { atClosure } from '../src/simulation/sewn/frames.ts'

const file = (path: string) => readFileSync(new URL('../public/' + path, import.meta.url))
const block = decodeBlock(file('cuts/ZF-Atlas-6.zfsew'))
test('the comparison measures only visible continuous strokes and leaves unknown parts blank', () => {
  const result = referenceSpacingPx()
  assert.ok(result.median !== null && Math.abs(result.median - 18.082) < 0.01)
  assert.equal(result.byPanel['C-L'], null)
  assert.equal(result.byPanel['C-R'], null)
  assert.ok(Math.abs(result.byPanel['B-L']! - result.byPanel['B-R']!) < 1e-6)
})
const piece = (name: string, net: XY[]): Outline => ({ name, net, ids: net.map((_, i) => i) })
const rectangle = (x = 20) =>
  piece('A' + x, [
    [x, 20],
    [x + 45, 20],
    [x + 45, 85],
    [x, 85],
  ])
test('a closed offset preserves the net, both windings, straight widths and round corners', () => {
  for (const w of [1, 4.5, 6, 15, 30])
    for (const flip of [false, true]) {
      const a = rectangle()
      if (flip) a.net.reverse()
      const saved = structuredClone(a)
      const plan = offsetPiece(a, w)
      assert.deepEqual(a, saved)
      assert.ok(plan.minimumMm >= w && plan.minimumMm < w + 0.03)
      for (const x of [
        [37, 20],
        [65, 41],
        [39, 85],
        [20, 44],
        [20, 20],
      ]) {
        const width = nearestEdge(x, plan.cut).distance
        assert.ok(width >= w && width < w + 0.03)
      }
    }
  for (const w of [0, -1, NaN, Infinity, 31]) assert.throws(() => offsetPiece(rectangle(), w))
})
test('a narrow slit stays inside an unbroken outer cut with both sewing lines and a trim flag', () => {
  const slot = piece('split', [
    [0, 0],
    [20, 0],
    [20, 42],
    [22, 42],
    [22, 0],
    [45, 0],
    [45, 70],
    [0, 70],
  ])
  const part = offsetPiece(slot, 5)
  assert.deepEqual(part.ids, slot.ids)
  assert.ok(part.extra.some((s) => s.id === 2 && s.clearanceMm > 20))
  assert.ok(nearestEdge([21, 25], part.cut).distance > 15)
  assert.ok(part.minimumMm >= 5)
})
test('packing only translates panels, rejects insufficient usable space and never reduces the allowance', () => {
  const a = rectangle(),
    b = rectangle(70)
  const plan = planCut([a, b], 6, [160, 130])
  assert.deepEqual(plan.problems, [])
  assert.ok(plan.clearanceMm >= 6 && plan.gapMm >= 2)
  assert.ok(Math.hypot(...plan.pieces[0].shift) > 0)
  for (const p of plan.pieces) {
    const q = translate(p.net, p.shift)
    assert.equal(q[1][0] - q[0][0], 45)
    assert.equal(q[2][1] - q[1][1], 65)
  }
  const failed = planCut([a, b], 10, [85, 78])
  assert.ok(failed.problems.length > 0)
  assert.ok(failed.clearanceMm >= 10)
  assert.equal(failed.productionReady, false)
})
test('whole net consumes every seam edge once and preserves all 52 correspondences', () => {
  const paper = Float64Array.from(block.balanced)
  const copy = paper.slice()
  const rims = outlines(block, paper)
  const keys = new Set<string>()
  const label = (i: number, j: number) => [Math.min(i, j), Math.max(i, j)].join('/')
  for (const { ids } of rims) ids.forEach((x, i) => keys.add(label(x, ids[(i + 1) % ids.length])))
  assert.equal(rims.length, 11)
  assert.equal(keys.size, 2304)
  for (const run of block.seams) {
    const q = run.points
    for (let j = 2; j < q.length; j++) assert.ok(keys.delete(label(q[j - 2], q[j])))
  }
  assert.equal(keys.size, 0)
  for (const w of [3, 6, 10, 27]) {
    const plan = cutLayout(block, paper, block.mmPerPixel, w)
    assert.deepEqual(plan.problems, [])
    assert.ok(plan.gapMm >= 2 && plan.borderMm > 2 && plan.clearanceMm >= w)
    assert.ok(plan.pieces.every((p) => p.minimumMm < w + 0.03))
  }
  assert.deepEqual(paper, copy)
  assert.throws(() => outlines({ ...block, seams: block.seams.slice(1) }, paper))
})
test('both replays match the complete registered default and reject a changed input or mismatched support', async () => {
  const make = await createTemplate(new Uint8Array(file('garment.bin')).buffer)
  const p = pattern(await make(defaults))
  const info = JSON.parse(file('examples/sewn/index.json').toString())
  assert.equal(await trialKey(p, block), info.key)
  const body = p.body.slice()
  body[2] += 0.001
  assert.notEqual(await trialKey({ ...p, body }, block), info.key)
  const altered = block.balanced.slice()
  altered[0] += 0.01
  assert.notEqual(await trialKey(p, { ...block, balanced: altered }), info.key)
  for (const [k, s] of [
    ['supported', 1.5],
    ['contact', 0],
  ] as const) {
    const bytes = new Uint8Array(file('examples/sewn/' + info[k] + '.zfr'))
    assert.equal(await digest(bytes), info[k])
    const r = decodeTrial(bytes, block, s)
    assert.throws(() => decodeTrial(bytes, block, 1.5 - s))
    assert.equal(r.report.productionReady, false)
    assert.equal(r.report.digitalPass, true)
    assert.deepEqual(r.paper, Float64Array.from(block.balanced))
    const archive = trialFile(p, r)
    assert.equal(archive.closed.xyz.length, 3 * block.sewnNodes)
    assert.equal(archive.open.xyz.length, 3 * block.paperNodes)
    assert.ok(atClosure(r, 0.75))
    for (let i = 0; i < block.seams.length; i++) assert.ok(probe(r, i, 0.4))
  }
})
