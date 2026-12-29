import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { defaults, keys, invalid } from '../src/engine/measurements.ts'
import { createTemplate } from '../src/engine/mesh.ts'
import { readGLB, writeGLB } from '../src/engine/glb.ts'

const { validateBytes } = createRequire(import.meta.url)('gltf-validator')
const template = readFileSync(new URL('../public/garment.bin', import.meta.url))
const makeSuit = await createTemplate(
  template.buffer.slice(template.byteOffset, template.byteOffset + template.byteLength) as ArrayBuffer,
)
const mesh = await makeSuit(defaults)
const ink = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+yR0cAAAAASUVORK5CYII=',
  'base64',
)
const glb = writeGLB(mesh, ink)

test('garment remains closed across split texture seams', async () => {
  const { positions, index, normals } = mesh
  assert.equal(index.length, 47000 * 3)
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
    const det = (uv[b] - uv[a]) * (uv[c + 1] - uv[a + 1]) - (uv[b + 1] - uv[a + 1]) * (uv[c] - uv[a])
    assert.ok(det < 0, 'triangle ' + i / 3)
  }
})
test('standing fit preserves the published ZF-Atlas-3 UV, welds and face order', () => {
  const digest = createHash('sha256').update(mesh.uv).update(mesh.weld).update(mesh.index).digest('hex')
  assert.equal(digest, '693a554da8637167b42981f12d694e56d6e3467ab54e7bc302ff97322b308104')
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

test('fifteen controls change geometry, never the UV or face order', async () => {
  for (const key of keys) {
    const altered = await makeSuit({ ...defaults, [key]: defaults[key] + 2 })
    assert.ok(altered.positions.every(Number.isFinite))
    assert.notDeepEqual(mesh.positions, altered.positions)
    assert.deepEqual(altered.uv, mesh.uv)
    assert.deepEqual(altered.index, mesh.index)
  }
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
    for (const k of keys) {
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
test('rejects invalid values and implausible limb lengths', async () => {
  assert.match(invalid({ ...defaults, waist: Infinity }), /腰围/)
  await assert.rejects(() => makeSuit({ ...defaults, inseam: 105 }), /内腿长/)
})
test('Khronos validates the GLB and the texture survives import byte for byte', async () => {
  const r = await validateBytes(new Uint8Array(glb))
  assert.equal(r.issues.numErrors, 0, JSON.stringify(r.issues.messages.slice(0, 4)))
  const output = await readGLB(glb, mesh).arrayBuffer()
  assert.deepEqual(Buffer.from(output), ink)
})
test('rejects truncation, incompatible measurements and UV changes', async () => {
  assert.throws(() => readGLB(glb.slice(0, 8), mesh))
  const other = await makeSuit({ ...defaults, hip: 106 })
  assert.throws(() => readGLB(glb, other), /尺寸/)
  const uv = mesh.uv.slice()
  uv[2] += 0.025
  assert.throws(() => readGLB(writeGLB({ ...mesh, uv }, ink), mesh), /UV/)
})
test('accepts reordered triangles', async () => {
  const index = mesh.index.slice()
  index.set(mesh.index.subarray(3, 6), 0)
  index.set(mesh.index.subarray(0, 3), 3)
  assert.equal(readGLB(writeGLB({ ...mesh, index }, ink), mesh).size, ink.length)
})
