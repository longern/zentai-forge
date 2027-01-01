import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createTemplate } from '../src/engine/mesh.ts'
import { auditSphere, intersectCharts, type Chart } from '../src/print/transfer/common.ts'
import { refine, transport } from '../src/print/transfer/motion.ts'
import { couple } from '../src/print/transfer/tangent.ts'
import { bridge } from '../src/print/transfer/template.ts'
import { project } from '../src/print/transfer/project.ts'
import { printLayout } from '../src/print/transfer/layout.ts'
import { partitionDraws } from '../src/print/transfer/pages.ts'
import { footprints, resolvePixels, referencePixels } from '../src/print/transfer/footprint.ts'
import { stitchSamples, compareStitches } from '../src/print/transfer/stitches.ts'
import { checkMaterial } from '../src/print/sewn.ts'
import { encode } from '../src/print/png.ts'
import { probes, printedFingers, compare, verifyFile } from '../src/print/proof.ts'
import { gzipSync } from 'fflate'
import fingers from '../src/engine/fingertips.json' with { type: 'json' }
import { manifest, checkPack, type InkMesh, type Source } from '../src/print/plan.ts'
import { cutLayout } from '../src/simulation/sewn/allowance.ts'
import { decodeBlock } from '../src/simulation/sewn/template.ts'
import { decodeTrial } from '../src/simulation/sewn/snapshot.ts'
import { Vector3 } from 'three'
import { distortion } from '../src/print/transfer/distortion.ts'
import info from '../public/examples/sewn/index.json' with { type: 'json' }

const read = (p: string) => new Uint8Array(readFileSync(new URL('../public/' + p, import.meta.url)))
const make = await createTemplate(read('garment.bin').buffer)
const mesh = await make({})
const block = decodeBlock(read('cuts/ZF-Atlas-6.zfsew'))
const data = read('cuts/ZF-Atlas-6.zfmap')
const trial = decodeTrial(read('examples/sewn/' + info.contact + '.zfr'), block, 0)
const plan = cutLayout(block, trial.paper, trial.report.mmPerPixel, 6)
const { blank, cm, lines } = printLayout(trial, plan)

test('a chart cannot follow different body placements on an identical topology', () => {
  for (const field of ['attachment', 'offset'] as const) {
    const edited = block[field].slice()
    edited[2] += 0.01
    assert.throws(() => bridge(data, mesh, { ...block, [field]: edited }), /不匹配/)
  }
})

function octahedron(): Chart {
  return {
    nodes: Float64Array.of(1, 0, 0, 0, 1, 0, -1, 0, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1),
    index: Uint16Array.of(4, 0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 5, 1, 0, 5, 2, 1, 5, 3, 2, 5, 0, 3),
  }
}

test('tangent matching respects each local frame and is independent of rigid translation', () => {
  const src = octahedron(),
    dst = octahedron()
  // Same face, different edge defining the tangent basis on each side.
  for (let i = 0; i < src.index.length; i++) dst.index[i] = src.index[i % 3 === 2 ? i - 2 : i + 1]
  const xyz = Array.from({ length: 6 }, (_, i) =>
    new Vector3().fromArray(src.nodes, 3 * i).multiply(new Vector3(10, 14, 21)),
  )
  function residual(scale: number) {
    const points = xyz.concat(
      xyz.map((v) =>
        v
          .clone()
          .multiplyScalar(scale)
          .add(new Vector3(2, 7, -4)),
      ),
    )
    let energy = 0,
      rows = 0
    couple(src, dst, points, new Float64Array(12).fill(1), (ids, coefficients, weight) => {
      assert.ok(weight > 0 && Number.isFinite(weight))
      const delta = new Vector3()
      ids.forEach((id, i) => delta.addScaledVector(points[id], coefficients[i]))
      energy += weight * delta.lengthSq()
      rows++
    })
    assert.equal(rows, 16)
    return energy
  }
  assert.ok(residual(1) < 1e-20)
  assert.ok(residual(1.2) > 0.01)
})

test('coincident triangles, shared edges, and a new vertex inside an old edge are covered once', () => {
  const src = octahedron()
  const same = intersectCharts(src, src, (a, b, q, n) => {
    assert.equal(a, b)
    assert.equal(n, 3)
    for (let i = 0; i < 12; i += 4) {
      assert.ok(q[i] === q[i + 2])
      assert.ok(q[i + 1] === q[i + 3])
    }
  })
  assert.equal(same.faces, 8)
  const split: Chart = {
    nodes: Float64Array.of(...src.nodes, Math.SQRT1_2, Math.SQRT1_2, 0),
    index: Uint16Array.of(
      4,
      0,
      6,
      4,
      6,
      1,
      4,
      1,
      2,
      4,
      2,
      3,
      4,
      3,
      0,
      5,
      1,
      6,
      5,
      6,
      0,
      5,
      2,
      1,
      5,
      3,
      2,
      5,
      0,
      3,
    ),
  }
  for (const [a, b] of [
    [src, split],
    [split, src],
  ]) {
    const overlay = intersectCharts(a, b, () => {})
    assert.equal(overlay.faces, 10)
    assert.ok(overlay.residual < 1e-14)
  }
  const bad = { ...src, index: src.index.slice() }
  bad.index[0] = bad.index[1]
  assert.throws(() => auditSphere(bad), /翻转/)
})

test('registration refuses a different body or sewing topology before using the spherical coordinates', () => {
  assert.throws(() => bridge(gzipSync(new Uint8Array(2)), mesh, block), /不完整/)
  const index = mesh.index.slice()
  ;[index[0], index[2]] = [index[2], index[0]]
  assert.throws(() => bridge(data, { ...mesh, index }, block), /模板不匹配/)
  const sewn = block.sewn.slice()
  sewn[0] = sewn[1]
  assert.throws(() => bridge(data, mesh, { ...block, sewn }), /模板不匹配/)
  assert.throws(
    () => printLayout({ ...trial, report: { ...trial.report, digitalPass: false } }, plan),
    /先调整/,
  )
  assert.throws(() => printLayout(trial, { ...plan, problems: ['overlap'] }), /缝份/)
})

test('physical sizes survive packing, and the exported panel pack cannot become a new input atlas', () => {
  const size = { width: 12000, height: 16000 }
  const meta = manifest({
    size,
    cm,
    blank,
    format: 'zip',
    source: { ...size, layers: [] },
    outlines: lines.cut,
  })
  assert.equal(meta.coordinates, 'sewn-material-v1')
  assert.equal(meta.allowanceMm, 6)
  assert.equal(meta.productionReady, false)
  assert.equal(Object.keys(checkPack(meta, lines.cut)).length, block.panels.length)
  assert.throws(() => checkPack(meta), /重复转印/)
  const uv = checkMaterial(trial, blank.net, cm)
  for (let i = 0; i < block.triangles.length; i++) {
    const a = 2 * block.triangles[i],
      b = 2 * block.triangles[i % 3 === 2 ? i - 2 : i + 1]
    const physical = Math.hypot(
      (uv[a] - uv[b]) * plan.sheetMm[0],
      (uv[a + 1] - uv[b + 1]) * plan.sheetMm[1],
    )
    const fitted = Math.hypot(
      trial.paper[a] - trial.paper[b],
      trial.paper[a + 1] - trial.paper[b + 1],
    )
    assert.ok(Math.abs(physical - fitted) < 0.0003)
  }
})

test('each pair of sewn lips intersects the same 3-D design curve, including soles and finger webs', async (context) => {
  const seed = bridge(data, mesh, block)
  const moved = transport(seed.cloth, blank.initial, blank.settled)
  const { body, cloth } = refine(seed.body, moved, blank.settled, mesh)
  // Compare both physical sides independently at interior points of each
  // stitch segment. No PNG, colour, panel UV, or nearest point is involved.
  const stations = [0.17, 0.5, 0.83]
  const n = block.sewnNodes
  const edge = (a: number, b: number) => Math.min(a, b) * n + Math.max(a, b)
  const seams = new Map<number, Map<number, Vector3[]>>()
  let steps = 0
  for (const { points } of block.seams)
    for (let j = 2; j < points.length; j += 2) {
      seams.set(edge(block.weld[points[j - 2]], block.weld[points[j]]), new Map())
      steps++
    }
  assert.equal(seams.size, steps)
  const t = mesh.index
  const cov = intersectCharts(body, cloth, (f, g, c, count) => {
    for (let k = 0; k < 3; k++) {
      const i = cloth.index[3 * g + k],
        j = cloth.index[3 * g + ((k + 1) % 3)]
      const curves = seams.get(edge(i, j))
      if (!curves) continue
      const w = (m: number, s: number) => (s ? c[4 * m + 1 + s] : 1 - c[4 * m + 2] - c[4 * m + 3])
      const along = i < j ? (k + 1) % 3 : k
      const other = (k + 2) % 3
      for (let a = 0; a < count; a++) {
        const b = (a + 1) % count
        if (Math.abs(w(a, other)) + Math.abs(w(b, other)) > 1e-13) continue
        const l = w(a, along),
          r = w(b, along)
        if (Math.abs(r - l) < 1e-14) continue
        for (let h = 0; h < stations.length; h++) {
          const u = (stations[h] - l) / (r - l)
          if (u < 0 || u > 1) continue
          const m = c[4 * a] * (1 - u) + c[4 * b] * u
          const p = c[4 * a + 1] * (1 - u) + c[4 * b + 1] * u
          const q = new Vector3()
          for (let v = 0; v < 3; v++)
            q.addScaledVector(
              new Vector3().fromArray(mesh.positions, 3 * t[3 * f + v]),
              [1 - m - p, m, p][v],
            )
          if (!curves.has(g)) curves.set(g, [])
          curves.get(g)![h] = q
        }
      }
    }
  })
  assert.ok(cov.residual < 1e-11 && cov.faces > mesh.index.length / 3)
  for (const curves of seams.values()) {
    assert.equal(curves.size, 2)
    const [a, b] = curves.values()
    for (let j = 0; j < stations.length; j++) assert.ok(a[j].distanceTo(b[j]) < 1e-9)
  }
  const size = { width: 12000, height: 16000 }
  const output = project(mesh, block, blank, { ...size, layers: [] }, undefined, body, cloth, cm)
  assert.equal(output.registration.faces, cov.faces)
  assert.ok(output.registration.addedVertices > 0)
  const { areaMm2, meanRmsScaleError, axisRatioAboveTwoAreaFraction } = output.registration.worn
  assert.ok(areaMm2 > 1e6 && areaMm2 < 3e6)
  assert.ok(meanRmsScaleError < 0.05 && axisRatioAboveTwoAreaFraction < 0.01)
  // Deliberately split the material down the middle of a welded surface.
  // No colour, gradient or alpha can move a point on the sewn surface.
  const paint = new Float32Array(6 * t.length)
  for (let i = 0; i < t.length; i++)
    paint.set([1, 0, Math.sin(i) ** 2, 0, 1, Number(mesh.positions[t[i] * 3] > 0)], 6 * i)
  const model = {
    vertices: paint,
    panels: new Uint8Array(t.length / 3),
    groups: [{ start: 0, count: t.length }],
    textures: [],
  }
  const switched = project(
    mesh,
    block,
    blank,
    { ...size, layers: [], model },
    { vertices: paint },
    body,
    cloth,
    cm,
  )
  assert.deepEqual(switched.registration, output.registration)
  assert.deepEqual(switched.probes, output.probes)
  assert.deepEqual(switched.model.transfer!.parents, output.model.transfer!.parents)
  assert.deepEqual(switched.model.vertices, output.model.vertices)
  assert.deepEqual(switched.stitches, output.stitches)
  assert.ok(
    output.registration.median < 2 && output.registration.p95 < 4 && output.registration.max < 17,
  )
  assert.ok(output.probes.every((q) => q > 0 && q < 1))
  const at = output.panelAt
  assert.ok(
    at.length === (4 * mesh.index.length) / 3 &&
      at.every((id) => id > 0 && id <= block.panels.length),
  )
  assert.deepEqual(printedFingers(output), Array(10).fill(true))
  const swapped = at.slice()
  const id = 4 * fingers[0].faces[0]
  swapped[id] = swapped[id] === 1 ? 2 : 1
  assert.equal(printedFingers({ ...output, panelAt: swapped })[0], false)
  const white = new Uint8Array(at.length * 4).fill(255)
  assert.equal(output.stitches.groups.length, block.seams.length)
  assert.ok(output.stitches.uv.every((v) => v > 0 && v < 1))
  const thread = new Uint8Array(output.stitches.uv.length * 2).fill(255)
  const stitches = compareStitches(output.stitches, thread, thread)
  assert.ok(!compare(mesh, white, white, output).ok)
  assert.ok(!compare(mesh, white, white, output, undefined, { ...stitches, ok: false }).ok)
  const report = compare(mesh, white, white, output, undefined, stitches)
  assert.ok(report.ok)
  for (let i = 0; i < report.pieces.length; i++) {
    const piece = report.pieces[i]
    assert.equal(piece.total, at.filter((x) => x === i + 1).length)
    assert.ok(piece.stretched >= 0 && piece.stretched <= 1)
  }
  assert.equal(
    compare(mesh, white, white, { ...output, panelAt: swapped }, undefined, stitches).ok,
    false,
  )
  await context.test(
    'only the actual encoded PNG can pass the sewn surface and seam checks',
    async () => {
      const size = { width: 1200, height: 1600 }
      const source = { ...size, layers: [] }
      const count = mesh.index.length / 3
      const binding = { vertices: new Float32Array(18 * count).fill(1) }
      async function check(value: number) {
        async function* bands() {
          yield new Uint8Array(size.width * size.height * 4).fill(value)
        }
        const chunks: BlobPart[] = []
        for await (const part of encode(size.width, size.height, 100, bands())) chunks.push(part)
        return verifyFile(
          new Blob(chunks),
          false,
          size,
          source,
          mesh,
          binding,
          () => {},
          undefined,
          { projection: output, outlines: lines.cut },
        )
      }
      assert.ok((await check(255)).ok)
      const empty = await check(0)
      assert.equal(empty.overall.lost, count * 4)
      assert.equal(empty.stitches?.ok, false)
      assert.equal(empty.ok, false)
    },
  )

  const check = footprints(mesh, output, size, probes(mesh))
  const coords = check.uv.slice()
  // Corrupt the shader's colour addresses. The CPU reference must still
  // find the original texels from the independent design coordinates.
  const v = output.model.vertices
  for (let i = 0; i < v.length; i += 6) v[i + 4] = v[i + 5] = 0.99
  const after = footprints(mesh, output, size, probes(mesh))
  assert.deepEqual(after.uv, coords)
})

test('page eviction preserves the order of all triangles and never splits a primitive', () => {
  const draws = [
    { first: 12, count: 15 },
    { first: 72, count: 6 },
  ]
  const required = (draws: { first: number; count: number }[]) =>
    new Set(
      draws.flatMap(({ first, count }) =>
        Array.from({ length: count / 3 }, (_, i) => first + 3 * i),
      ),
    )
  const pages = partitionDraws(draws, 2, required)
  assert.ok(pages.every((batch) => batch.needs.size <= 2))
  assert.deepEqual(
    pages.flatMap((p) => Array.from(required(p.draws))),
    Array.from(required(draws)),
  )
  const large = partitionDraws([{ first: 3, count: 3 }], 1, () => new Set([1, 2]))
  assert.deepEqual(
    large.map((b) => Array.from(b.needs)),
    [[1], [2]],
  )
  assert.deepEqual(
    large.map((b) => b.span),
    [
      [0, 2],
      [2, 0xffffffff],
    ],
  )
  assert.ok(large.every((b) => b.draws.length === 1 && b.draws[0].count === 3))
  const { pixels, points } = resolvePixels(
    Uint8Array.of(
      ...Array(4).fill([255, 0, 0, 255, 0, 255, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0]).flat(),
      10,
      20,
      30,
      255,
    ),
    1,
  )
  assert.deepEqual([...pixels], [128, 0, 128, 128])
  assert.deepEqual([...points], [10, 20, 30, 255])
})

test('overlapping allowances select the closest seam per sample in either draw order', () => {
  const size = { width: 96, height: 128 }
  const point = Float64Array.of(30.5 / size.width, 0.25)
  const triangle = [0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0]
  function sample(faces: number[], interior = false) {
    // Two competing vertical offsets have a bisector at 30.5 pixels.
    const border = faces.flatMap((f) => {
      const x = (f === 1 ? 24 : 37) / size.width
      return [x, 0, x, 0.5]
    })
    const list = interior ? [3, ...faces] : faces
    const model = {
      vertices: Float32Array.from(list.flatMap(() => triangle)),
      groups: [
        { start: interior ? 3 : 0, count: 6 },
        { start: 0, count: interior ? 3 : 0 },
      ],
      panels: new Uint8Array(list.length).fill(1),
      textures: [],
      transfer: {
        parents: Uint32Array.from(list),
        borders: Float32Array.from(border),
        bitmaps: [],
        offsets: new Uint32Array(1),
        pigments: new Float32Array(1),
      },
    }
    return [...footprints(mesh, { model, probes: point }, size, point).parent]
  }
  for (const order of [
    [1, 2],
    [2, 1],
  ]) {
    assert.deepEqual(
      sample(order),
      [1, 2, 1, 2].flatMap((id) => Array(4).fill(id)),
    )
    assert.deepEqual(sample(order, true), Array(16).fill(3))
  }
})

test('seam checks follow the same sewn fractions, allow intentional colour changes, and check each lip separately', () => {
  const block = {
    weld: Uint16Array.of(0, 1, 0, 1, 2, 2),
    seams: [
      { key: 'short', points: Uint16Array.of(0, 2, 1, 3) },
      { key: 'long', points: Uint16Array.of(1, 3, 4, 5) },
    ],
  }
  const fabric = {
    settled: Float32Array.of(0, 0, 0, 1, 0, 25, 0, 1, 0, 100, 0, 1),
    net: Float32Array.of(0, 0, 1, 0, 0, 1, 0.5, 1, 1, 0.5, 0.5, 0.5),
  }
  const seams = stitchSamples(block, fabric)
  assert.deepEqual(seams.groups, [
    { key: 'short', start: 0, total: 100 },
    { key: 'long', start: 100, total: 300 },
  ])
  assert.deepEqual([...seams.uv.slice(0, 4)], [0.01, 0, 0.005, 1])
  const ink = new Uint8Array(seams.uv.length * 2).fill(255)
  for (let i = 0; i < ink.length; i += 8) ink[i] = 0
  const printed = ink.slice()
  const check = () => compareStitches(seams, ink, printed)
  assert.ok(check().ok)
  printed[0] = 8
  assert.equal(check().failed, 0)
  printed[0] = 9
  assert.ok(check().ok)
  printed[8] = 255
  assert.deepEqual(check().lines[0].rates, [0.96, 1])
  assert.equal(check().ok, false)
  printed.set(ink)
  printed[7] = 0
  assert.equal(check().lines[0].lost, 1)
  assert.equal(check().ok, false)
  assert.throws(() => compareStitches(seams, ink, printed.slice(4)), /取样数量/)
  assert.throws(
    () => stitchSamples(block, { ...fabric, settled: new Float32Array(12) }),
    /缝线位置/,
  )
})

test('a single pixel spans two UV islands, different image sizes and a translucent edge', async () => {
  const points = [
    [0, 0],
    [0.5, 0],
    [0, 1],
    [0.5, 1],
    [1, 0],
    [1, 1],
  ]
  const ids = [0, 1, 2, 2, 1, 3, 1, 4, 3, 3, 4, 5]
  const vertices = Float32Array.from(
    ids.flatMap((id, k) => [...points[id], Number(k % 3 === 1), Number(k % 3 === 2), 99, 99]),
  )
  const model: InkMesh = {
    vertices,
    panels: new Uint8Array(4).fill(1),
    textures: [],
    groups: [{ start: 0, count: 12 }],
    transfer: {
      parents: Uint32Array.of(0, 1, 2, 3),
      borders: new Float32Array(),
      offsets: new Uint32Array(1),
      pigments: new Float32Array(),
      bitmaps: [],
    },
  }
  const blank = new Blob()
  const material: Source = {
    width: 20,
    height: 30,
    layers: [],
    model: {
      vertices,
      groups: [],
      panels: model.panels,
      textures: [
        { x: 0, y: 0, width: 7, height: 59, blob: blank },
        { x: 0, y: 0, width: 301, height: 10, blob: blank },
      ],
      surface: {
        vertices: Float32Array.from(
          ids.flatMap((_, k) => (k < 6 ? [1.125, -0.125, 1, 1, 1, 1] : [-0.25, 1.75, 1, 1, 1, 1])),
        ),
        groups: [
          { start: 0, count: 6, texture: 0, wrap: 5 },
          { start: 6, count: 6, texture: 1, wrap: 10 },
        ],
      },
    },
  }
  const addresses = Float64Array.of(0.5, 0.5)
  const visited: number[] = []
  const { pixels } = await referencePixels(
    mesh,
    material,
    { model, probes: addresses },
    { width: 3, height: 3 },
    new Float64Array(),
    [],
    async (s, coords) => {
      const a = s.width === 7
      assert.equal(coords.length, 16)
      visited.push(s.height)
      for (let i = 0; i < coords.length; i++)
        assert.equal(coords[i], a ? (i % 2 ? 0.875 : 0.125) : 0.25)
      return Uint8Array.from(
        Array(8)
          .fill(a ? [255, 0, 0, 255] : [0, 0, 255, 128])
          .flat(),
      )
    },
    () => {},
  )
  assert.deepEqual(visited, [59, 10])
  assert.deepEqual([...pixels], [170, 0, 85, 192])
  assert.throws(() => resolvePixels(new Uint8Array(15 * 4), 1), /不足/)
})

test('batched colour proof keeps subdivided parent order across chunks and samples centres once', async () => {
  // Two children in reverse spatial order. The common edge is owned by
  // the first one when sampled exactly at a design centre.
  const binding = {
    parentOf: Uint32Array.of(0, 0),
    local: Float32Array.of(0.5, 0, 1, 0, 0, 1, 0, 0, 0.5, 0, 0, 1),
    vertices: Float32Array.from([0, 0, 0, 1, 1, 1].flatMap((r) => [0, 0, r, 0, 1 - r, 1])),
  }
  const source: Source = { width: 256, height: 256, layers: [] }
  const model: InkMesh = {
    vertices: Float32Array.of(0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0),
    groups: [{ start: 0, count: 3 }],
    panels: Uint8Array.of(1),
    textures: [],
    transfer: {
      parents: Uint32Array.of(0),
      offsets: new Uint32Array(),
      pigments: new Float32Array(),
      bitmaps: [],
      borders: new Float32Array(),
    },
  }
  const stations = 32771
  const probes = Float64Array.from({ length: 2 * stations }, (_, i) => (i % 4 === 2 ? 0.625 : 0.1))
  const updates: number[] = []
  const proof = await referencePixels(
    mesh,
    source,
    { model, probes },
    source,
    Float64Array.of(0.25, 0.5),
    [[0.25, 0.5]],
    async () => {
      throw Error('Unexpected bitmap access')
    },
    (u) => updates.push(u),
    binding,
  )
  assert.ok(updates.length > 1 && updates.at(-1) === 1)
  assert.deepEqual([...proof.points], [0, 0, 255, 255])
  for (let i = 0; i < stations; i++) assert.equal(proof.pixels[i * 4], i % 2 ? 0 : 255)
})

test('pixel coverage follows an open oblique stroke with no closed contours', () => {
  const faces = [
    [0, 0],
    [1, 0],
    [0, 1],
    [1, 1],
    [0, 1],
    [1, 0],
  ]
  const model: InkMesh = {
    vertices: Float32Array.from(faces.flatMap(([x, y]) => [x, y, x, y, 0, 0])),
    panels: Uint8Array.of(1, 1),
    textures: [],
    groups: [{ start: 0, count: 6 }],
    transfer: {
      parents: Uint32Array.of(0, 1),
      borders: new Float32Array(),
      offsets: new Uint32Array(1),
      pigments: new Float32Array(),
      bitmaps: [],
    },
  }
  const grid = footprints(
    mesh,
    { model, probes: Float64Array.of(0.5, 0.5) },
    { width: 1, height: 1 },
    new Float64Array(),
  )
  const sample = Array.from({ length: grid.parent.length }, (_, i) => [
    grid.local[2 * i],
    grid.local[2 * i + 1],
  ])
  assert.equal(new Set(sample.map((q) => q.join(','))).size, 16)
  // Exact coverage of a stripe by the CDF of a*U + V on a unit square.
  const positive = (x: number) => Math.max(x, 0) ** 2
  let n = 0,
    squares = 0
  for (const slope of [0.27, 0.52, 0.83, 1.17, 1.65]) {
    const below = (h: number) =>
      (positive(h) - positive(h - slope) - positive(h - 1) + positive(h - slope - 1)) / (2 * slope)
    for (let t = 0; t < 200; t++) {
      const start = (t / 200) * (1 + slope)
      const coverage = below(start + 0.45) - below(start)
      const included = sample.filter(
        ([x, y]) => slope * x + y >= start && slope * x + y < start + 0.45,
      ).length
      squares += (included / sample.length - coverage) ** 2
      n++
    }
  }
  assert.ok(Math.sqrt(squares / n) < 0.05, 'oblique coverage RMSE ' + Math.sqrt(squares / n))
})

test('geometric audit measures both directions on the whole worn area, independently of colour', () => {
  const index = Uint16Array.of(0, 1, 2)
  const xyz = [new Vector3(0, 0, 0), new Vector3(2, 0, 0), new Vector3(0, 3, 0)]
  for (const scale of [1, 1.5, 3]) {
    const moved = xyz.map((v) =>
      v
        .clone()
        .multiply(new Vector3(scale, 1, 1))
        .applyAxisAngle(new Vector3(0, 1, 0), 0.81)
        .add(new Vector3(4, 8, 2)),
    )
    const test = distortion(
      {
        index,
        points: Float64Array.from(xyz.flatMap((v) => v.toArray().map((x) => x / 1000))),
        stride: 3,
        mmPerUnit: 1000,
      },
      {
        index,
        points: Float64Array.from(moved.flatMap((v) => [...v.toArray(), -1])),
        stride: 4,
        mmPerUnit: 1,
      },
    )
    test.visit(0, 0, Float64Array.of(0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1), 3)
    const report = test.result()
    assert.equal(report.areaMm2, 3)
    assert.equal(report.axisRatioAboveTwoAreaFraction, Number(scale > 2))
    assert.ok(Math.abs(report.meanRmsScaleError - (scale - 1) / Math.SQRT2) < 1e-7)
  }
})
