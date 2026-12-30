import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createTemplate } from '../src/engine/mesh.ts'
import { pattern } from '../src/simulation/pattern.ts'
import { decodeCut, encodeCut } from '../src/cut/file.ts'
import {
  nextCorner,
  edgePoint,
  fromSheet,
  onBody,
  onSheet,
  sharedEdges,
  uncovered,
  type Anchor,
} from '../src/cut/mapping.ts'
import { boundaryRuns, bodyPath, along } from '../src/cut/seams.ts'
import regions from '../src/engine/regions.json' with { type: 'json' }

const data = (path: string) =>
  new Blob([readFileSync(new URL('../public/' + path, import.meta.url))])
const make = await createTemplate(await data('garment.bin').arrayBuffer())
const mesh = await make({})
const file = data('cuts/ZF-Atlas-6.zfcut')
const cut = await decodeCut(file, mesh)
const sleeve = await decodeCut(data('cuts/ZF-Sleeve.zfcut'), mesh)
function equalPoint(a: number[], b: number[], epsilon = 1e-6) {
  assert.ok(Math.hypot(...a.map((v, i) => v - b[i])) < epsilon, a.join() + ' != ' + b.join())
}

test('the binary cut reproduces the reference outlines, all face panels and UV corners', async () => {
  const model = pattern(mesh)
  assert.deepEqual(
    cut.panels.map((p) => [p.id, p.outline]),
    Object.entries(regions),
  )
  assert.equal(cut.points.length, 37)
  assert.equal(cut.piece.length, 56962)
  assert.ok(cut.piece.every((id, f) => cut.panels[id].id === model.pieces[model.island[f]].name))
  assert.ok(cut.uv.every((v, k) => v === mesh.uv[2 * mesh.index[k >> 1] + (k % 2)]))
  assert.equal(cut.pairs.length, 2 * model.joins.reduce((total, j) => total + j.edges, 0))
  assert.equal(cut.pairs.length, 6826)
  assert.deepEqual(await decodeCut(new Blob([await encodeCut(cut, mesh)]), mesh), cut)
})

test('anatomical points follow the fitted mesh and resolve back through every sheet hit', async () => {
  for (const params of [
    { height: 162, waist: 70, chest: 86 },
    { height: 188, waist: 86, chest: 106 },
    {},
  ]) {
    const fit = await make(params)
    const resized = await decodeCut(file, fit)
    for (const anchor of resized.points) {
      const point = onBody(fit, anchor)
      const hits = onSheet(resized, anchor)
      assert.deepEqual(hits, onSheet(cut, anchor))
      if (anchor.id.startsWith('join.')) assert.equal(hits.length, 2)
      for (const { panel, x, y } of hits) {
        const inverse = fromSheet(resized, x, y, panel)
        assert.ok(inverse.length > 0, anchor.label)
        const match = inverse.find((v) =>
          onBody(fit, v).every((n, k) => Math.abs(n - point[k]) < 1e-5),
        )
        assert.ok(match, anchor.id)
        equalPoint(onBody(fit, match), point)
      }
      if (anchor.id === 'chest') {
        const ring = fit.guides.chest
        assert.ok(ring.some((p) => p.every((v, k) => Math.abs(v - point[k]) < 0.0001)))
        if (params.height) assert.ok(Math.abs(point[1] - onBody(mesh, anchor)[1]) > 1)
      }
    }
  }
})

test('both sides of every paired edge and multi-panel junctions preserve their body address', () => {
  const adjacent = new Map<number, Set<number>>()
  for (let i = 0; i < cut.pairs.length; i += 2) {
    const a = edgePoint(cut.pairs[i]),
      b = edgePoint(cut.pairs[i + 1])
    assert.notEqual(cut.piece[a.face], cut.piece[b.face])
    equalPoint(onBody(mesh, a), onBody(mesh, b))
    const k = cut.body[cut.pairs[i]]
    if (!adjacent.has(k)) adjacent.set(k, new Set())
    adjacent.get(k)!.add(cut.piece[a.face]).add(cut.piece[b.face])
  }
  const [vertex, panels] = [...adjacent.entries()].find(([, ids]) => ids.size >= 3)!
  const i = cut.body.indexOf(vertex)
  const origin: Anchor = { face: Math.floor(i / 3), bary: [0, 0, 0] }
  origin.bary[i % 3] = 1
  const hits = onSheet(cut, origin)
  for (const panel of panels) assert.ok(hits.some((h) => h.panel === panel))
})

test('a cropped three-panel sleeve changes the sheet and leaves uncovered faces unassigned', async () => {
  assert.equal(sleeve.panels.length, 3)
  assert.equal(sleeve.width, 460)
  assert.equal(sleeve.height, 900)
  assert.equal(onSheet(sleeve, cut.points[0]).length, 0)
  assert.deepEqual(fromSheet(sleeve, 0, 0), [])
  const saved = fromSheet(sleeve, 181, 345)[0]
  assert.ok(saved)
  const body = onBody(mesh, saved)
  const original = fromSheet(cut, 181, 345)[0]
  equalPoint(body, onBody(mesh, original), 0.0001)
  assert.notEqual(sleeve.piece[saved.face], cut.piece[original.face])
  assert.ok(sleeve.pairs.every((c) => sleeve.piece[Math.floor(c / 3)] !== uncovered))
  const updated = {
    ...sleeve,
    points: [...sleeve.points, { ...saved, id: 'custom', label: '袖口标记' }],
  }
  const parsed = await decodeCut(new Blob([await encodeCut(updated, mesh)]), mesh)
  equalPoint(onBody(mesh, parsed.points.at(-1)!), body)
  assert.deepEqual(onSheet(parsed, parsed.points.at(-1)!), onSheet(sleeve, saved))
})

test('reject incompatible topology, corrupt data, bad addresses and broken pairings', async () => {
  const wrong = { ...mesh, index: mesh.index.slice() }
  wrong.index[0] = wrong.index[1]
  await assert.rejects(decodeCut(file, wrong), /拓扑/)
  await assert.rejects(decodeCut(file.slice(0, -5), mesh), /损坏/)
  const bytes = new Uint8Array(await file.arrayBuffer())
  bytes[5] = 42
  await assert.rejects(decodeCut(new Blob([bytes]), mesh), /版本/)
  bytes[5] = 1
  new DataView(bytes.buffer).setUint32(8, 9000000, true)
  await assert.rejects(decodeCut(new Blob([bytes]), mesh), /长度/)
  await assert.rejects(encodeCut({ ...cut, pairs: cut.pairs.slice(2) }, mesh), /配对/)
  await assert.rejects(
    encodeCut({ ...cut, points: [{ ...cut.points[0], bary: [-1, 2, 0] }] }, mesh),
    /权重/,
  )
  await assert.rejects(encodeCut({ ...sleeve, points: [cut.points[0]] }, mesh), /关键点/)
  await assert.rejects(encodeCut({ ...cut, uv: cut.uv.slice().fill(0, 0, 6) }, mesh), /退化/)
  await assert.rejects(encodeCut({ ...cut, uv: cut.uv.slice().fill(NaN, 0, 1) }, mesh), /坐标/)
})

test('the fifteen seam examples collectively highlight every cross-panel edge exactly once', () => {
  const links = cut.points
    .filter((p) => p.id.startsWith('join.'))
    .map((p) => sharedEdges(cut, onSheet(cut, p)))
  assert.equal(links.length, 15)
  const seen = new Set<number>()
  for (const edges of links) {
    assert.ok(edges)
    for (const corner of edges) {
      assert.ok(!seen.has(corner))
      seen.add(corner)
    }
  }
  assert.deepEqual(seen, new Set(cut.pairs))
  assert.equal(sharedEdges(cut, onSheet(cut, cut.points[0])), undefined)
})

test('runs cover both sides once, including same-panel cuts, and split at discontinuities', () => {
  const runs = boundaryRuns(cut)
  const used = new Set<number>()
  const model = pattern(mesh)
  const p = (corner: number) => [cut.body[corner], cut.uv[corner * 2], cut.uv[corner * 2 + 1]]
  assert.equal(runs.filter((r) => r.a === r.b).length, 7)
  assert.equal(runs.filter((r) => r.a !== r.b).length, 23)
  assert.equal(
    runs.reduce((a, r) => a + r.edges.length / 2, 0),
    cut.pairs.length / 2 + model.internalCuts,
  )
  for (const r of runs) {
    const path = bodyPath(mesh, r)
    assert.ok(path.pathCm + 1e-6 >= path.chordCm && Math.min(r.lengthA, r.lengthB) > 0)
    for (let i = 0; i < r.edges.length; i += 2) {
      const a = r.edges[i],
        b = r.edges[i + 1]
      assert.equal(cut.body[a], cut.body[nextCorner(b)])
      assert.equal(cut.body[b], cut.body[nextCorner(a)])
      assert.equal(cut.piece[Math.floor(a / 3)], r.a)
      assert.equal(cut.piece[Math.floor(b / 3)], r.b)
      if (i) {
        assert.deepEqual(p(a), p(nextCorner(r.edges[i - 2])))
        assert.deepEqual(p(nextCorner(b)), p(r.edges[i - 1]))
      }
      used.add(a)
      used.add(b)
    }
    for (const f of [0, 0.25, 0.5, 0.75, 1]) {
      const point = along(r, path, f)
      assert.ok(point.bary.every((x) => x >= 0 && x <= 1))
      if (f === 0.5) assert.ok(onSheet(cut, point).length >= 2)
    }
  }
  assert.equal(used.size, cut.pairs.length + model.internalCuts * 2)
  assert.ok(cut.pairs.every((i) => used.has(i)))
  for (const r of boundaryRuns(sleeve))
    assert.ok(r.a < sleeve.panels.length && r.b < sleeve.panels.length)
})

test('the traced reference is optional, validated and travels with its own panels', async () => {
  const { traces } = await import('../src/cut/traces.ts')
  for (const p of [...cut.panels, ...sleeve.panels])
    assert.deepEqual(p.traces, traces[p.id as keyof typeof traces])
  const old = { ...sleeve, panels: sleeve.panels.map(({ traces, ...p }) => p) }
  assert.deepEqual(await decodeCut(new Blob([await encodeCut(old, mesh)]), mesh), old)
  const corrupt = structuredClone(sleeve)
  corrupt.panels[0].traces = { visible: 'M1 1<script>' }
  await assert.rejects(encodeCut(corrupt, mesh), /参考细线/)
})
