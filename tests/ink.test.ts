import { createRequire } from 'node:module'
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createTemplate, type MeshData } from '../src/engine/mesh.ts'
import { readGarment, writeGLB } from '../src/engine/glb.ts'
import { facePanels } from '../src/simulation/pattern.ts'
import { surfaceAttributes } from '../src/engine/surface.ts'
import { conformSubdivision } from '../src/engine/subdivision.ts'
import regions from '../src/engine/regions.json' with { type: 'json' }

const fit = await createTemplate(
  new Uint8Array(readFileSync(new URL('../public/garment.bin', import.meta.url))).buffer,
)

// Ordinary two-material GLB with shared attributes and split index accessors.
// No name, generator, embedded image or application metadata.
function materialFile(mesh: MeshData, duplicate = false) {
  const bytes = Buffer.from(writeGLB(mesh, new Uint8Array(4)))
  const end = 20 + bytes.readUInt32LE(12)
  const doc = JSON.parse(bytes.toString('utf8', 20, end))
  doc.asset = { version: '2.0' }
  delete doc.images
  delete doc.textures
  delete doc.samplers
  const primitive = doc.meshes[0].primitives[0]
  const accessor = doc.accessors[primitive.indices]
  const split = 3 * Math.floor(accessor.count / 6)
  doc.accessors.push({
    ...accessor,
    count: accessor.count - split,
    byteOffset: duplicate ? 0 : 2 * split,
  })
  accessor.count = split
  doc.meshes[0].primitives.push({ ...primitive, indices: doc.accessors.length - 1, material: 1 })
  doc.materials = [
    [1, 0, 0, 1],
    [0, 0, 1, 1],
  ].map((baseColorFactor) => ({ pbrMetallicRoughness: { baseColorFactor } }))
  const text = Buffer.from(JSON.stringify(doc))
  const padding = Buffer.alloc((4 - (text.length % 4)) % 4, 32)
  const file = Buffer.concat([bytes.subarray(0, 20), text, padding, bytes.subarray(end)])
  file.writeUInt32LE(file.length, 8)
  file.writeUInt32LE(text.length + padding.length, 12)
  return new Uint8Array(file).buffer
}
const cross = (v: Float32Array, i: number) =>
  (v[i + 6] - v[i]) * (v[i + 13] - v[i + 1]) - (v[i + 7] - v[i + 1]) * (v[i + 12] - v[i])

// Use the actual Float32 pairs sent to WebGPU. Fuzzy matches could hide a
// one-pixel crack or a T-junction between a large triangle and a small one.
function assertSheets(vertices: Float32Array, panels: Uint8Array) {
  const sheets = Object.keys(regions).map(() => ({
    points: new Map<string, number>(),
    edges: new Set<number>(),
    faces: 0,
  }))
  const stride = 3 * panels.length + 1
  for (const [f, id] of panels.entries()) {
    const sheet = sheets[id - 1]
    sheet.faces++
    assert.ok(cross(vertices, 18 * f) < 0, 'triangle folded or degenerate')
    const tri = [0, 6, 12].map((k) => {
      const i = 18 * f + k
      const key = vertices[i] + ',' + vertices[i + 1]
      if (!sheet.points.has(key)) sheet.points.set(key, sheet.points.size)
      return sheet.points.get(key)!
    })
    for (let j = 0; j < 3; j++) {
      const a = tri[j],
        b = tri[(j + 1) % 3]
      if (!sheet.edges.delete(b * stride + a)) {
        assert.ok(!sheet.edges.has(a * stride + b), 'duplicated edge')
        sheet.edges.add(a * stride + b)
      }
    }
  }
  for (const { points, edges, faces } of sheets) {
    // Euler characteristic one and exactly one closed perimeter per piece.
    assert.equal(points.size - (3 * faces + edges.size) / 2 + faces, 1)
    const rim = new Map<number, number>()
    for (const e of edges) rim.set(Math.floor(e / stride), e % stride)
    assert.equal(rim.size, edges.size)
    const first = rim.keys().next().value!
    let a = first
    do {
      const b = rim.get(a)
      assert.ok(b !== undefined, 'open perimeter')
      rim.delete(a)
      a = b
    } while (a !== first)
    assert.equal(rim.size, 0, 'unpaired edges inside a panel')
  }
}

test('one-sided subdivision preserves area, colour gradients and transparent material boundaries', () => {
  // Unit square, diagonal A-B. Only the second face has the midpoint D.
  const A = [0, 0],
    B = [1, 1],
    C = [1, 0],
    D = [0.5, 0.5],
    E = [0, 1]
  const mesh = {
    weld: new Uint16Array([0, 1, 2, 3]),
    index: new Uint16Array([0, 1, 2, 1, 0, 3]),
    uv: new Float32Array([...A, ...B, ...C, ...E]),
  }
  const vertices = new Float32Array(
    [A, B, C, B, D, E, D, A, E].flatMap(([x, y], i) => [x, y, x, y, 0, i < 3 ? 1 : 0]),
  )
  const paint = conformSubdivision(
    mesh,
    {
      vertices,
      panels: new Uint8Array([1, 1, 1]),
      groups: [
        { start: 0, count: 3, texture: 0 },
        { start: 3, count: 6, texture: 1 },
      ],
    },
    new Uint32Array([0, 1, 1]),
    new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 0.5, 0, 0, 1, 0.5, 0, 1, 0, 0, 1]),
  )
  assert.deepEqual(paint.groups, [
    { start: 0, count: 12, texture: 0 },
    { start: 12, count: 6, texture: 1 },
  ])
  assert.deepEqual([...paint.panels], [1, 1, 1, 1, 1, 1])
  const v = paint.vertices
  for (const g of paint.groups) {
    let area = 0
    for (let j = g.start; j < g.start + g.count; j++) {
      const i = j * 6
      if (j % 3 === 0) area -= cross(v, i) / 2
      assert.equal(v[i + 2], v[i])
      assert.equal(v[i + 3], v[i + 1])
      assert.equal(v[i + 5], g.texture === 0 ? 1 : 0)
    }
    assert.equal(area, 0.5)
  }
})

test('material import preserves every original UV and triangle across body sizes', async () => {
  for (const dims of [
    { height: 161, chest: 84, waist: 67, hip: 90 },
    {},
    { height: 185, chest: 103, waist: 90, hip: 107 },
  ]) {
    const mesh = await fit(dims)
    const original = mesh.uv.slice()
    const { paint, coverage } = readGarment(materialFile(mesh), mesh)
    assert.ok(paint && !coverage)
    assert.deepEqual(mesh.uv, original)
    assert.deepEqual(paint.panels, facePanels(mesh))
    assert.equal(paint.groups.length, 2)
    const native = paint.vertices
    assert.equal(native.length, mesh.index.length * 6)
    for (let i = 0; i < mesh.index.length; i++) {
      assert.equal(native[6 * i], original[mesh.index[i] * 2])
      assert.equal(native[6 * i + 1], original[mesh.index[i] * 2 + 1])
    }
    assert.deepEqual([...native.slice(2, 6)], [1, 0, 0, 1])
    assert.deepEqual([...native.slice(-4)], [0, 0, 1, 1])
    assertSheets(native, paint.panels)
    assertSheets(paint.raster.vertices, paint.raster.panels)
  }
})
test('two primitives cannot paint the same faces twice', async () => {
  const mesh = await fit({})
  assert.throws(() => readGarment(materialFile(mesh, true), mesh))
})
test('the example is an ordinary validated subdivided GLB without a pre-baked texture', async () => {
  const { validateBytes } = createRequire(import.meta.url)('gltf-validator')
  const bytes = new Uint8Array(
    readFileSync(new URL('../public/examples/husky/Surface.glb', import.meta.url)),
  )
  const report = await validateBytes(bytes)
  assert.equal(report.issues.numErrors, 0)
  const mesh = await fit({})
  const { paint, coverage } = readGarment(bytes.buffer, mesh)
  assert.equal(coverage, undefined)
  assert.ok(paint)
  const native = paint.vertices
  assertSheets(native, paint.panels)
  assertSheets(paint.raster.vertices, paint.raster.panels)
  assert.equal(paint.images.length, 0)
  assert.ok(native.length > mesh.index.length * 6)
  assert.ok(native.some((v, i) => i % 6 === 5 && v === 0))
  assert.ok(native.some((v, i) => i % 6 === 5 && v === 1))
  assert.throws(() =>
    readGarment(bytes.buffer, { ...mesh, positions: new Float32Array(mesh.positions.length) }),
  )
})

test('the 3D material preview follows the current body without filtering across UV edges', async () => {
  const start = await fit({})
  const { binding } = readGarment(materialFile(start), start)
  assert.ok(binding)
  const body = await fit({ height: 187, chest: 103, waist: 90, hip: 109 })
  const skin = [0.75, 0.5, 0.25]
  const { positions, colors } = surfaceAttributes(body, binding, skin)
  for (let i = 0; i < body.index.length; i++) {
    const index = body.index[i] * 3
    for (let k = 0; k < 3; k++) assert.equal(positions[i * 3 + k], body.positions[index + k])
  }
  assert.deepEqual([...colors.slice(0, 3)], [1, 0, 0])
  assert.deepEqual([...colors.slice(-3)], [0, 0, 1])
  const child = {
    vertices: new Float32Array([0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0.5]),
    parentOf: new Uint32Array([1]),
    local: new Float32Array([0, 0, 0.5, 0, 0, 0.5]),
  }
  const view = surfaceAttributes(body, child, skin)
  const a = 3 * body.index[3],
    b = 3 * body.index[4]
  for (let i = 0; i < 3; i++)
    assert.equal(
      view.positions[3 + i],
      Math.fround((body.positions[a + i] + body.positions[b + i]) / 2),
    )
  assert.deepEqual([...view.colors], [...skin, 0, 0, 1, 0.875, 0.25, 0.125])
  assert.equal(child.vertices[5], 0)
})
