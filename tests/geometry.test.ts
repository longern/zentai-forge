import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { defaults, keys, invalid, groups, common } from '../src/engine/measurements.ts'
import { createTemplate } from '../src/engine/mesh.ts'
import { matchFaces } from '../src/engine/correspondence.ts'
import { readGLB, readGarment, writeGLB } from '../src/engine/glb.ts'

const { validateBytes } = createRequire(import.meta.url)('gltf-validator')
const template = readFileSync(new URL('../public/garment.bin', import.meta.url))
const makeSuit = await createTemplate(
  template.buffer.slice(
    template.byteOffset,
    template.byteOffset + template.byteLength,
  ) as ArrayBuffer,
)
const mesh = await makeSuit(defaults)
const ink = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+yR0cAAAAASUVORK5CYII=',
  'base64',
)
const glb = writeGLB(mesh, ink)

test('garment remains closed across split texture seams', async () => {
  const { positions, index, normals } = mesh
  assert.equal(index.length, 56962 * 3)
  const coords = new Map<string, number>(),
    edges = new Map<number, number>()
  const ids = Array.from({ length: positions.length / 3 }, (_, i) => {
    assert.ok(Math.abs(1 - Math.hypot(...normals.subarray(i * 3, i * 3 + 3))) < 1e-6)
    const key = positions.subarray(i * 3, i * 3 + 3).join()
    if (!coords.has(key)) coords.set(key, coords.size)
    return coords.get(key)!
  })
  for (let j = 0; j < index.length; j++) {
    const a = ids[index[j]],
      b = ids[index[j % 3 === 2 ? j - 2 : j + 1]]
    assert.notEqual(a, b)
    const id = Math.min(a, b) * 65536 + Math.max(a, b)
    edges.set(id, (edges.get(id) || 0) + 1)
  }
  assert.ok([...edges.values()].every((x) => x === 2))
  assert.equal(coords.size - edges.size + index.length / 3, 2)
})
test('all UV triangles are non-degenerate and oriented consistently', async () => {
  const { uv, index } = mesh
  assert.ok(uv.every((c) => c >= 0 && c <= 1))
  for (let i = 0; i < index.length; i += 3) {
    const a = 2 * index[i],
      b = 2 * index[i + 1],
      c = 2 * index[i + 2]
    const det =
      (uv[b] - uv[a]) * (uv[c + 1] - uv[a + 1]) - (uv[b + 1] - uv[a + 1]) * (uv[c] - uv[a])
    assert.ok(det < 0, 'triangle ' + i / 3)
  }
})
test('standing fit preserves the published ZF-Atlas-6 UV, welds and face order', () => {
  const digest = createHash('sha256')
    .update(mesh.uv)
    .update(mesh.weld)
    .update(mesh.index)
    .digest('hex')
  assert.equal(digest, 'b48b9d9c683303d98c7aa5b35eee09384ef163d772e052437c02d8b891d27fd3')
})

test('default standing fit has a gentle lower-back curve and smooth lateral hips', () => {
  // Intersect upward triangle edges with horizontal planes, in mm. Exclude the arms.
  const { positions, index } = mesh
  function section(height: number) {
    let rear = Infinity,
      left = 0,
      right = 0
    for (let i = 0; i < index.length; i++) {
      const a = 3 * index[i],
        b = 3 * index[i % 3 === 2 ? i - 2 : i + 1]
      if (positions[a + 1] > height / 1000 || positions[b + 1] <= height / 1000) continue
      const t = (height / 1000 - positions[a + 1]) / (positions[b + 1] - positions[a + 1])
      const at = (axis: number) => 1000 * (positions[a + axis] * (1 - t) + positions[b + axis] * t)
      const x = at(0)
      if (Math.abs(x) > 240) continue
      left = Math.max(left, -x)
      right = Math.max(right, x)
      rear = Math.min(rear, at(2))
    }
    return { left, right, rear }
  }
  const depth = section(1100).rear - section(915).rear
  assert.ok(depth > 40 && depth < 50, 'waist to seat depth ' + depth)
  const top = section(895),
    mid = section(865),
    bottom = section(835)
  for (const side of ['left', 'right'] as const) {
    // The old reflected filter edge protruded >3 mm from this 60 mm chord.
    const ridge = mid[side] - (top[side] + bottom[side]) / 2
    assert.ok(mid[side] > 180 && mid[side] < 188 && Math.abs(ridge) < 1.5, side + ' ridge ' + ridge)
  }
})

test('all 28 controls move their measured section without changing UVs or face order', async () => {
  assert.equal(keys.length, 28)
  assert.deepEqual(groups.flatMap(([, items]) => items).sort(), keys.slice().sort())
  assert.ok(common.every((k) => keys.includes(k)))
  for (const key of keys) {
    const value = mesh.values[key] + 2
    const altered = await makeSuit({ [key]: value })
    assert.ok(Math.abs(altered.values[key] - value) < 0.1, key)
    const withDefaults = await makeSuit({ ...defaults, [key]: value })
    assert.ok(withDefaults.residual < 0.1, key)
    assert.ok(altered.positions.every(Number.isFinite))
    assert.notDeepEqual(mesh.positions, altered.positions)
    assert.deepEqual(altered.uv, mesh.uv)
    assert.deepEqual(altered.index, mesh.index)
  }
})
test('v1 dimensions reproduce the refined standing template', async () => {
  const larger = await makeSuit({ ...defaults, height: 185, chest: 103, waist: 90, hip: 107 })
  assert.equal(
    createHash('sha256').update(larger.positions).digest('hex'),
    'b2d30b2d6c71f1a1d8f192518f848e64ca39dc1ca41993b653d77a5ebd8bd421',
  )
})
test('one extremity measurement does not dominate estimated height or build', async () => {
  const hand = await makeSuit({ hand: 18 })
  assert.ok(Math.abs(hand.values.height - defaults.height) < 8)
  const foot = await makeSuit({ footWidth: 10 })
  assert.ok(Math.abs(foot.values.waist - defaults.waist) < 8)
})
test('measurement guides follow inputs for representative sizes', async () => {
  for (const m of [
    defaults,
    {
      ...defaults,
      height: 162,
      inseam: 74,
      chest: 88,
      arm: 55,
      thigh: 50,
      shoulder: 39,
      waist: 73,
      hip: 92,
      bicep: 27,
    },
    {
      ...defaults,
      height: 187,
      inseam: 85,
      head: 60,
      chest: 111,
      waist: 95,
      hip: 109,
      shoulder: 48,
      bicep: 37,
      arm: 65,
      foot: 29,
    },
  ]) {
    const { positions, guides } = await makeSuit(m)
    const y = positions.filter((_, i) => i % 3 === 1)
    assert.ok(Math.abs((Math.max(...y) - Math.min(...y)) * 100 - m.height) < 0.01)
    for (const k of Object.keys(m) as (keyof typeof defaults)[]) {
      const line = guides[k]!
      const length =
        line.reduce(
          (s, p, i) => s + Math.hypot(...p.map((x, c) => x - line[(i + 1) % line.length][c])),
          0,
        ) / (line.length === 2 ? 2 : 1)
      assert.ok(Math.abs(length - m[k]) < 0.35, k + ' ' + length + ' vs ' + m[k])
    }
  }
})
test('auto measurements follow the supplied subset and clearing returns to the starting fit', async () => {
  const taller = await makeSuit({ height: 185 })
  assert.ok(taller.values.inseam > mesh.values.inseam + 3)
  const pinned = await makeSuit({ height: 185, inseam: 81, kneeHeight: 49, forearm: 28 })
  assert.ok(pinned.residual < 0.1)
  const again = await makeSuit({ height: 185 })
  assert.deepEqual(again.positions, taller.positions)
  assert.deepEqual((await makeSuit({})).positions, mesh.positions)
})
test('fits all measurements together and reports distances on actual guide paths', async () => {
  const model = await makeSuit({
    height: 180,
    hip: 100,
    chest: 102,
    underbust: 90,
    arm: 62,
    knee: 38,
    footWidth: 10,
  })
  const complete = Object.fromEntries(keys.map((k) => [k, Math.round(model.values[k] * 10) / 10]))
  const fitted = await makeSuit(complete)
  assert.ok(fitted.residual < 0.2)
  for (const key of keys) {
    const loop = fitted.guides[key]
    const length = loop.reduce(
      (sum, p, i) => sum + Math.hypot(...p.map((v, j) => v - loop[(i + 1) % loop.length][j])),
      0,
    )
    assert.ok(Math.abs(length / (loop.length === 2 ? 2 : 1) - complete[key]) < 0.2, key)
  }
})
test('rejects invalid values and implausible limb lengths', async () => {
  assert.match(invalid({ ...defaults, waist: Infinity }), /腰围/)
  await assert.rejects(() => makeSuit({ ...defaults, inseam: 105 }), /内腿长/)
  await assert.rejects(() => makeSuit({ kneeHeight: 65, inseam: 63 }), /膝高/)
  await assert.rejects(() => makeSuit({ footWidth: NaN }), /脚宽/)
})
test('Khronos validates the GLB and the texture survives import byte for byte', async () => {
  const r = await validateBytes(new Uint8Array(glb))
  assert.equal(r.issues.numErrors, 0, JSON.stringify(r.issues.messages.slice(0, 4)))
  const output = await readGLB(glb, mesh).arrayBuffer()
  assert.deepEqual(Buffer.from(output), ink)
})
test('rejects truncation and incompatible measurements, preserves edited UV on the 3D surface', async () => {
  assert.throws(() => readGLB(glb.slice(0, 8), mesh))
  const other = await makeSuit({ ...defaults, hip: 106 })
  assert.throws(() => readGLB(glb, other), /尺寸/)
  const uv = mesh.uv.slice()
  uv[2] += 0.025
  const edited = writeGLB({ ...mesh, uv }, ink)
  assert.equal(readGarment(edited, mesh).paint.surface!.vertices[6 * mesh.index.indexOf(1)], uv[2])
  // Extracting the unmodified PNG would discard its new addresses.
  assert.throws(() => readGLB(edited, mesh), /UV/)
})
test('accepts reordered triangles', async () => {
  const index = mesh.index.slice()
  index.set(mesh.index.subarray(3, 6), 0)
  index.set(mesh.index.subarray(0, 3), 3)
  assert.equal(readGLB(writeGLB({ ...mesh, index }, ink), mesh).size, ink.length)
})

test('four linear children of each triangle recover the correct original face across UV seams', () => {
  const pos = [...mesh.positions],
    uv = [...mesh.uv],
    index: number[] = []
  function mid(a: number, b: number) {
    const id = pos.length / 3
    for (let j = 0; j < 3; j++) pos.push((pos[3 * a + j] + pos[3 * b + j]) / 2)
    for (let j = 0; j < 2; j++) uv.push((uv[2 * a + j] + uv[2 * b + j]) / 2)
    return id
  }
  for (let i = 0; i < mesh.index.length; i += 3) {
    const [a, b, c] = mesh.index.subarray(i, i + 3)
    const d = mid(a, b),
      e = mid(b, c),
      f = mid(c, a)
    index.push(a, d, f, b, e, d, c, f, e, d, e, f)
  }
  const refined = { positions: Float32Array.from(pos), uv: Float32Array.from(uv) }
  const { parentOf, covered } = matchFaces(mesh, refined, Uint32Array.from(index))
  assert.equal(parentOf.length, (mesh.index.length / 3) * 4)
  assert.ok(parentOf.every((face, i) => face === Math.floor(i / 4)))
  assert.ok(covered.every((v) => v === 1))
})
test('subdivision supports custom UV and rejects gaps, duplicate area and changed positions', async () => {
  const [a, b, c] = mesh.index
  const d = mesh.positions.length / 3
  function midpoint(buffer: Float32Array, dim: number) {
    return Float32Array.from([
      ...buffer,
      ...Array.from({ length: dim }, (_, i) => (buffer[dim * a + i] + buffer[dim * b + i]) / 2),
    ])
  }
  const positions = midpoint(mesh.positions, 3)
  const uv = midpoint(mesh.uv, 2)
  const normals = midpoint(mesh.normals, 3)
  const model = (split: number[]) =>
    writeGLB(
      {
        ...mesh,
        positions,
        uv,
        normals,
        index: Uint16Array.from([...split, ...mesh.index.subarray(3)]),
      },
      ink,
    )
  const valid = [a, d, c, c, b, d]
  assert.deepEqual(Buffer.from(await readGLB(model(valid), mesh).arrayBuffer()), ink)
  assert.throws(() => readGLB(model([a, d, c]), mesh), /网格/)
  assert.throws(() => readGLB(model([a, d, c, a, d, c]), mesh), /网格/)
  uv[2 * d] += 0.02
  assert.ok(readGarment(model(valid), mesh).paint.surface)
  assert.throws(() => readGLB(model(valid), mesh), /UV/)
  uv[2 * d] -= 0.02
  positions[3 * d] += 0.005
  assert.throws(() => readGLB(model(valid), mesh), /尺寸/)
})
test('an open suit retains a per-face preview mask and is excluded from full-sheet import', () => {
  const index = mesh.index.filter((_, i) => {
    const j = i - (i % 3)
    return mesh.positions[mesh.index[j] * 3 + 1] < 1.51
  })
  const open = writeGLB({ ...mesh, index }, ink)
  const { coverage } = readGarment(open, mesh)
  assert.ok(coverage)
  assert.equal(coverage.length, mesh.index.length / 3)
  assert.ok(
    coverage.every((v, i) => Boolean(v) === mesh.positions[mesh.index[i * 3] * 3 + 1] < 1.51),
  )
  assert.throws(() => readGLB(open, mesh), /缺片/)
})
