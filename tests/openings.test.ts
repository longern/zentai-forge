import { strict as assert } from 'node:assert'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { buildTemplate, type V3 } from '../src/engine/mesh.ts'
import { digest } from '../src/engine/digest.ts'
import { clearance, crowded, openings } from '../src/engine/openings.ts'
import { pattern } from '../src/simulation/pattern.ts'
import { prepare } from '../src/simulation/sewn/fit.ts'
import { decodeBlock } from '../src/simulation/sewn/template.ts'

test('an opening tracks the facing wall between vertices and detects a side swap', () => {
  // The lower face points up. Only the first corner projects into the
  // interior of the facing triangle. No opposite vertex coincides with it.
  const points: V3[] = [
    [0, 0, 0],
    [4, 0, 0],
    [0, 4, 0],
    [-1, -1, 1],
    [0, 2, 1],
    [1, -1, 1],
  ]
  const index = new Uint16Array([0, 1, 2, 3, 4, 5])
  const gaps = openings(points, index)
  const probe = gaps.find((t) => t.vertex === 0)!
  assert(probe)
  assert.equal(probe.rest, 1)
  assert(probe.weights.every((v) => v > 0))
  assert.deepEqual(crowded(gaps, points), [])
  const moved = points.map(([x, y, z]) => [x + 9, y - 1, z + 3] as V3)
  assert(Math.abs(clearance(probe, moved) - probe.rest) < 1e-9)
  moved[0][0] += 0.1
  moved[0][2] += 0.8
  assert(Math.abs(clearance(probe, moved) - 0.2) < 1e-9)
  assert(crowded(gaps, moved).includes(probe))
  moved[0][2] += 0.4
  assert(clearance(probe, moved) < 0)
  assert.deepEqual(openings(points, new Uint16Array([0, 1, 2, 3, 5, 4])), [])
  assert.deepEqual(
    openings(
      points.map(([x, y, z]) => [x, y, z * 5]),
      index,
    ),
    [],
  )
})

test('crowded folds keep explicit tapes and start with disjoint body and garment surfaces', async () => {
  const read = (name: string) =>
    new Uint8Array(readFileSync(new URL('../public/' + name, import.meta.url)))
  const bytes = read('garment.bin')
  // The unbundled path is also used by the offline sewing audit. A stale
  // build must re-sample the current template before it can be used.
  const scan = await buildTemplate(bytes.buffer, { template: 'stale', probes: [] })
  assert(scan.probes.length > 0)
  const map = { template: await digest(bytes), probes: structuredClone(scan.probes) }
  const { makeSuit: make, probes } = await buildTemplate(bytes.buffer, map)
  assert.equal(probes, map.probes)
  const block = decodeBlock(read('cuts/ZF-Atlas-6.zfsew'))
  const regular = { height: 176, chest: 97, waist: 80, hip: 98 }
  const first = await make(regular)
  assert.equal(first.bodyRevision, undefined)
  for (const values of [
    { height: 178, chest: 114, waist: 103, hip: 112 },
    { height: 185, chest: 120, waist: 105, hip: 115 },
  ]) {
    const mesh = await make(values)
    assert(mesh.bodyRevision)
    assert.deepEqual(mesh.positions, (await scan.makeSuit(values)).positions)
    assert.equal(mesh.index, first.index)
    assert.equal(mesh.uv, first.uv)
    assert.equal(mesh.weld, first.weld)
    for (const key of Object.keys(values) as (keyof typeof values)[])
      assert(Math.abs(values[key] - mesh.values[key]) < 0.08, key)
    const { body, reference } = prepare(block, pattern(mesh), 'balanced', Float64Array.from(block.balanced))
    assert.equal(body.intersections().length, 0)
    assert.equal(reference.intersections(body).length, 0)
    assert.equal(reference.intersections().length, 0)
  }
  const again = await make(regular)
  assert.deepEqual(again.positions, first.positions)
  assert.deepEqual(again.values, first.values)
  assert.equal(again.bodyRevision, undefined)
})
