import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createTemplate } from '../src/engine/mesh.ts'
import { defaults } from '../src/engine/measurements.ts'
import { pattern } from '../src/simulation/pattern.ts'
import { grade } from '../src/simulation/grade.ts'
import { assembleCloth, inspectCloth } from '../src/simulation/stitch.ts'
import { packLinks } from '../src/simulation/stitchGPU.ts'
import { nextCorner } from '../src/cut/mapping.ts'

const fit = await createTemplate(
  new Uint8Array(readFileSync(new URL('../public/garment.bin', import.meta.url))).buffer,
)
const mesh = await fit({})
const p = pattern(mesh)
const g = grade(p)
test('GPU adjacency keeps integer indices and fractional spring constants in distinct slots', () => {
  const rows = new Uint32Array(3 * 12)
  rows.set([0, 2, 6], 8)
  rows.set([6, 7, 7], 20)
  rows.set([7, 7, 9], 32)
  const links = packLinks(rows, [0x1000001, 7, 1, 0.33, 2, 55.125, 5, 0, 0.02])
  const weights = new Float32Array(links.buffer)
  assert.deepEqual(
    [0, 1, 2, 4, 6, 7].map((j) => links[j]),
    [0x1000001, 7, 1, 2, 5, 0],
  )
  assert.deepEqual(
    [3, 5, 8].map((j) => weights[j]),
    [0.33, 55.125, 0.02].map(Math.fround),
  )
})

test('paired sleeve caps and thumb webs reach their body endpoints on both sides', () => {
  for (const side of ['-L', '-R']) {
    const pairs = g.seams.filter(
      ({ a, b }) =>
        (a === 'M' && b === 'A' + side) ||
        (a === 'A' + side && ['D' + side, 'E' + side].includes(b)) ||
        (a === 'C' + side && b === 'D' + side),
    )
    assert.equal(pairs.length, 6)
    for (const seam of pairs) {
      assert.ok(seam.mismatch < 0.1)
      assert.ok(1.5 * Math.min(seam.left, seam.right) >= seam.chord)
    }
  }
})
test('both sole rings align toe and heel and distribute the residual feed on each interval', () => {
  const { index, positions } = mesh
  const loops = g.runs.filter((r) => r.closed)
  assert.equal(loops.length, 2)
  for (const run of loops) {
    const rows = run.edges
      .filter((_, i) => i % 2 === 0)
      .map((edge, j) => [edge, nextCorner(run.edges[j * 2 + 1])])
    const z = rows.map(([i]) => positions[3 * index[i] + 2])
    const toe = z.indexOf(Math.max(...z)),
      heel = z.indexOf(Math.min(...z))
    const endpoints = [0, ...[toe, heel].sort((a, b) => a - b), rows.length]
    rows.push([nextCorner(run.edges.at(-2)!), run.edges.at(-1)!])
    const y = (row: number, j: number) => g.flat[2 * index[rows[row][j]] + 1] / g.mmPerPixel
    assert.ok(y(toe, 1) < 210 && y(toe, 0) > 1410)
    assert.ok(y(heel, 1) > 390 && y(heel, 0) < 1380)
    for (let i = 0; i < 3; i++) {
      const arc = [0, 1].map((j) => {
        let length = 0
        for (let k = endpoints[i]; k < endpoints[i + 1]; k++) {
          const a = 2 * index[rows[k][j]],
            b = 2 * index[rows[(k + 1) % rows.length][j]]
          length += Math.hypot(g.flat[a] - g.flat[b], g.flat[a + 1] - g.flat[b + 1])
        }
        return length
      })
      assert.ok(Math.abs(arc[0] / arc[1] - run.lengthA / run.lengthB) < 0.02, arc.join('/'))
    }
  }
})
test('grade preserves the base and artwork and follows isolated torso inputs in millimetres', async () => {
  assert.deepEqual(g.rest, g.flat)
  assert.throws(() => grade(p, 0))
  for (const key of ['chest', 'waist', 'hip'] as const) {
    const larger = await fit({ ...defaults, [key]: defaults[key] + 8 })
    const next = grade(pattern(larger))
    const r = next.rings.find((z) => z.key === key)!
    assert.ok(Math.abs(r.actual - r.start - 73.6) < 1)
    for (const z of next.rings) assert.ok(Math.abs(z.actual - z.start - z.increment) < 2)
    assert.deepEqual(larger.uv, mesh.uv)
    assert.deepEqual(larger.index, mesh.index)
  }
})
test('arm length changes both sleeves without resizing the whole sheet', async () => {
  const longer = grade(pattern(await fit({ ...defaults, arm: 63 })))
  const sleeves = g.seams
    .map((s, i) => (s.a === s.b && s.a.startsWith('A-') ? i : -1))
    .filter((i) => i >= 0)
  assert.equal(sleeves.length, 2)
  for (const i of sleeves) assert.ok(longer.seams[i].left > g.seams[i].left + 15)
  const chest = longer.rings[0]
  assert.ok(Math.abs(chest.actual - chest.start) < 1)
  const wrist = grade(pattern(await fit({ ...defaults, wrist: 19 })))
  assert.ok(wrist.flat.every(Number.isFinite))
})
test('whole-garment assembly leaves seams open, weights both lips, and recovers the paper area', () => {
  const c = assembleCloth(p, g, 'CL02')
  assert.ok(c.start.length / 4 > p.body.length / 3)
  assert.equal(new Set(c.springs.map((s) => s.run)).size, 30)
  assert.equal(c.triangles.length, mesh.index.length)
  for (const { a, b, mm } of c.springs) {
    assert.notEqual(a, b)
    assert.ok(mm > 0)
    for (let j = 0; j < 3; j++) assert.equal(c.nodes[12 * a + j], c.nodes[12 * b + j])
  }
  const { report: r } = inspectCloth(p, g, c, c.start, c.start)
  assert.ok(r.gapBefore95 > 4)
  assert.equal(r.gapBefore95, r.gap95)
  assert.equal(r.movement99, 0)
  const m2 = r.regions.reduce((sum, z) => sum + z.mm2, 0) / 1e6
  assert.ok(
    Math.abs(m2 - p.pieces.reduce((s, v) => s + v.pixels * g.mmPerPixel ** 2, 0) / 1e6) < 0.004,
  )
  assert.ok(r.failures.length > 0)
})

test('trace fit is an independent positive-area net without editing UVs or forcing seam agreement', async () => {
  const { traces } = await import('../src/cut/traces.ts')
  const { samples } = await import('../src/simulation/traceNet.ts')
  const uv = mesh.uv.slice(),
    net = grade(p, 1.25, 8, 'trace')
  assert.deepEqual(mesh.uv, uv)
  assert.deepEqual(net.runs, g.runs)
  assert.deepEqual(net.flat, net.rest)
  assert.ok(net.seams.some((s, i) => Math.abs(s.left - g.seams[i].left) > 10))
  const cloth = assembleCloth(p, net, 'CL02')
  const paperPoint = new Map<number, number[]>()
  cloth.triangles.forEach((id, i) => {
    const v = mesh.index[i] * 2,
      coords = [net.flat[v], net.flat[v + 1]]
    if (paperPoint.has(id)) assert.deepEqual(paperPoint.get(id), coords)
    else paperPoint.set(id, coords)
  })
  assert.ok(cloth.cells.every((n, i) => i % 8 !== 3 || n > 0))
  // Sample the visible paths against the actual half-edges used by WebGPU,
  // not the smoother ideal outline. Registration marks are not long seams.
  const names = Object.keys(traces)
  const xy = (i: number) => [0, 1].map((d) => net.flat[mesh.index[i] * 2 + d] / net.mmPerPixel)
  const errors: number[] = []
  for (const [name, lines] of Object.entries(traces)) {
    if (!lines.visible) continue
    const edges = net.runs
      .flatMap((r) => r.edges.filter((_, i) => names[i % 2 ? r.b : r.a] === name))
      .map((i) => [xy(i), xy(nextCorner(i))])
    for (const [x, y] of samples(lines.visible)) {
      let best = Infinity
      for (const [[a, b], [c, d]] of edges) {
        const u = c - a,
          v = d - b,
          t = Math.min(1, Math.max(0, ((x - a) * u + (y - b) * v) / (u * u + v * v)))
        best = Math.min(best, (x - a - t * u) ** 2 + (y - b - t * v) ** 2)
      }
      errors.push(Math.sqrt(best))
    }
  }
  errors.sort((a, b) => a - b)
  assert.ok(errors.length > 8000)
  assert.ok(errors[Math.floor(0.95 * errors.length)] < 4)
  assert.ok(errors.at(-1)! < 8)
  const larger = grade(pattern(await fit({ ...defaults, chest: 104 })), 1.25, 8, 'trace')
  const chest = larger.rings.find((r) => r.key === 'chest')!
  assert.ok(Math.abs(chest.actual - chest.start - chest.increment) < 1)
})

test('a projected rim must reject a crossing while allowing endpoint contact', async () => {
  const { verifyRims } = await import('../src/simulation/traceNet.ts')
  const coords = new Float64Array([0, 0, 10, 10, 0, 10, 10, 0])
  const run = { a: 0, b: 0, edges: [0, 3], closed: false, lengthA: 0, lengthB: 0 }
  assert.throws(() => verifyRims(coords, new Uint16Array([0, 1, 2, 2, 3, 1]), [run]), /交叉边/)
  verifyRims(coords, new Uint16Array([0, 1, 2, 1, 3, 2]), [run])
})
