import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { materialSupport } from '../src/simulation/sewn/criteria.ts'
import { decodeBlock } from '../src/simulation/sewn/template.ts'
import { atClosure } from '../src/simulation/sewn/frames.ts'
import { decodeTrial, digest } from '../src/simulation/sewn/snapshot.ts'
import {
  checkPrintScale,
  materialUV,
  sewnField,
  sewnMesh,
  sewnPrintGLB,
} from '../src/print/sewn.ts'
import { decode } from '../src/print/png.ts'
import {
  locateStretch,
  paperLocator,
  stitchLengths,
  stretchDetail,
  strainAngle,
  tightestStep,
} from '../src/print/stretch.ts'
import info from '../public/examples/sewn/index.json' with { type: 'json' }

const read = (path: string) =>
  new Uint8Array(readFileSync(new URL('../public/' + path, import.meta.url)))
const b = decodeBlock(read('cuts/ZF-Atlas-6.zfsew'))
const get = (key: string) => read('examples/sewn/' + key + '.zfr')
const raw = info.printed['150']
const direct = decodeTrial(get(raw.supported), b, materialSupport.backing, 150)
const graded = decodeTrial(get(info.supported), b, materialSupport.backing)

test('the local length comparison follows both paper lips and the actual closed edge', () => {
  const t = graded
  let count = 0
  for (const [seam, line] of b.seams.entries()) {
    const q = line.points
    let highest = -Infinity
    for (let i = 0; i + 3 < q.length; i += 2) {
      const cell = stitchLengths(t, { seam, step: i / 2 })
      const distance = (a: number, c: number) =>
        Math.hypot(t.paper[2 * a] - t.paper[2 * c], t.paper[2 * a + 1] - t.paper[2 * c + 1])
      assert.equal(cell.x, distance(q[i], q[i + 2]))
      assert.equal(cell.y, distance(q[i + 1], q[i + 3]))
      const u = 4 * b.weld[q[i + 1]],
        v = 4 * b.weld[q[i + 3]]
      assert.ok(
        Math.abs(
          cell.worn - Math.hypot(...[0, 1, 2].map((j) => t.points[u + j] - t.points[v + j])),
        ) < 1e-9,
      )
      highest = Math.max(highest, cell.worn / cell.x, cell.worn / cell.y)
      count++
    }
    const row = stitchLengths(t, tightestStep(t, seam))
    assert.equal(row.worn / Math.min(row.x, row.y), highest)
    assert.throws(() => stitchLengths(t, { seam, step: row.count }), /没有这段/)
  }
  assert.equal(
    count,
    b.seams.reduce((n, q) => n + q.points.length / 2 - 1, 0),
  )
})

test('peak identification requires a shared material edge and preserves the heat map', () => {
  const original = sewnField(graded, 'stretch', false)
  const edges = new Set<string>()
  const pair = (x: number, y: number) => [Math.min(x, y), Math.max(x, y)].join('/')
  for (const { points: q } of b.seams)
    for (let i = 0; i + 2 < q.length; i++) edges.add(pair(q[i], q[i + 2]))
  const strain = new Float32Array(b.faces)
  const kinds = new Set<number>()
  for (let f = 0; f < b.faces && kinds.size < 2; f++) {
    const ids = b.triangles.subarray(3 * f, 3 * f + 3)
    const n = ids.filter((v, j) => edges.has(pair(v, ids[(j + 1) % 3]))).length
    if (n > 1 || kinds.has(n)) continue
    kinds.add(n)
    strain.fill(0)
    strain[f] = 0.6
    const t = { ...graded, strain }
    const detail = stretchDetail(t, 'peak')
    assert.equal(detail.peak!.face, f)
    assert.equal(!!detail.row, n === 1)
    const shown = locateStretch(t, original, detail)
    assert.equal(shown.focus!.segments.length, 18)
    assert.ok(Number.isFinite(shown.focus!.yaw + shown.focus!.pitch))
    assert.equal(shown.colors, original.colors)
    assert.equal(shown.positions, original.positions)
    assert.equal(original.focus, undefined)
    assert.equal(original.locator, undefined)
    assert.equal(shown.locator!.marks.length, n + 1)
    if (!n) {
      assert.deepEqual(
        shown.locator!.marks[0],
        [0, 1].map(
          (axis) => detail.peak!.ids.reduce((sum, i) => sum + t.paper[2 * i + axis], 0) / 3,
        ),
      )
    }
    if (detail.row) {
      const next = stretchDetail(t, detail.row)
      assert.equal(locateStretch(t, original, next).focus!.segments.length, 6)
    }
  }
  assert.equal(kinds.size, 2)
})

test('the paper locator keeps both lips in the active grade, even near a shared tip', () => {
  for (const t of [direct, graded, decodeTrial(get(info.contact), b, 0)]) {
    const paper = t.paper.slice()
    const points = t.points.slice()
    for (const [seam, { points: q }] of b.seams.entries()) {
      for (const step of [0, q.length / 2 - 2]) {
        const map = paperLocator(t, stretchDetail(t, { seam, step }))
        const [x, y, w, h] = map.box.split(' ').map(Number)
        assert.equal(map.path.split('M').length - 1, b.panels.length)
        assert.equal(map.marks.length, 2)
        for (const [l, mark] of map.marks.entries()) {
          const a = q[step * 2 + l],
            b = q[step * 2 + 2 + l]
          assert.deepEqual(
            mark,
            [0, 1].map((j) => (paper[2 * a + j] + paper[2 * b + j]) * 0.5),
          )
          assert.ok(mark[0] > x && mark[0] < x + w && mark[1] > y && mark[1] < y + h)
        }
      }
    }
    assert.deepEqual(t.paper, paper)
    assert.deepEqual(t.points, points)
  }
})

test('strain direction is measured in the relaxed material frame, not a camera projection', () => {
  const ids = Array.from(b.triangles.slice(0, 3))
  const paper = graded.paper.slice(),
    points = graded.points.slice()
  const t = { ...graded, paper, points }
  const [a, c, e] = ids
  paper.set([5, 4], 2 * a)
  paper.set([8, 8], 2 * c)
  paper.set([0.2, 7.6], 2 * e)
  points.set([0, 0, 0], 4 * b.weld[a])
  for (const [x, y, expected] of [
    [1.5, 1, 0],
    [1, 1.5, 90],
    [1.2, 1.2, undefined],
  ] as const) {
    points.set([0, 0, 5 * x], 4 * b.weld[c])
    points.set([6 * y, 0, 0], 4 * b.weld[e])
    const angle = strainAngle(t, ids, a, c)
    if (expected === undefined) assert.equal(angle, undefined)
    else assert.ok(Math.abs(angle! - expected) < 1e-7)
  }
})

test('exact-width paper stays at the requested scale, including failed trials', async () => {
  for (const [hash, backing] of [
    [raw.supported, materialSupport.backing],
    [raw.contact, 0],
  ] as const) {
    const data = get(hash)
    assert.equal(await digest(data), hash)
    const r = decodeTrial(data, b, backing, 150)
    assert.equal(r.report.digitalPass, false)
    assert.ok(r.report.failures.length > 0)
    assert.equal(checkPrintScale(r, 150), 'printed')
    assert.ok(r.paper.every((v, i) => v === b.raw[i] * 1.25))
    assert.throws(() => decodeTrial(data, b, backing, 151))
    assert.throws(() => decodeTrial(data, b, backing))
    assert.throws(() => checkPrintScale(r, 151))
    assert.throws(() => checkPrintScale({ ...r, paper: graded.paper }, 150))
    assert.equal(atClosure(r, 1), undefined)
  }
  assert.equal(checkPrintScale(graded, 150), 'graded')
  assert.throws(() => checkPrintScale(graded, NaN))
})
test('print chart rejects mismatched, displaced and reflected material', () => {
  const uv = materialUV(b)
  assert.ok(uv.every((v, i) => v === Math.fround(b.raw[i] / (i % 2 ? 1600 : 1200))))
  assert.throws(() => materialUV({ ...b, id: 'incompatible' }))
  assert.throws(() => materialUV({ ...b, panels: b.panels.slice().reverse() }))
  assert.throws(() => materialUV({ ...b, raw: b.raw.map((v, i) => (i % 2 ? v : v + 1200)) }))
  assert.throws(() => materialUV({ ...b, raw: b.raw.map((v, i) => (i % 2 ? v : 1200 - v)) }))
})
test('closed seams share precise solved positions and smooth normals, retaining independent print coordinates', () => {
  const mesh = sewnMesh(direct)
  const field = sewnField(direct, 'art', false)
  assert.equal(field.lines, undefined)
  assert.equal(mesh.index.length, b.faces * 3)
  assert.ok(field.print)
  const print = field.print
  for (let c = 0; c < b.triangles.length; c++) {
    const i = b.triangles[c],
      j = b.sewn[c]
    assert.equal(j, b.weld[i])
    for (let k = 0; k < 3; k++) {
      assert.equal(mesh.positions[3 * i + k], Math.fround(direct.points[4 * j + k] * 0.001))
      assert.equal(field.positions[3 * c + k], mesh.positions[3 * i + k])
      assert.equal(print.normals[3 * c + k], mesh.normals[3 * i + k])
    }
    for (let k = 0; k < 2; k++) assert.equal(print.uv[2 * c + k], mesh.uv[2 * i + k])
  }
  for (const seam of b.seams) {
    const q = seam.points
    let split = 0
    for (let i = 0; i < q.length; i += 2) {
      const a = q[i],
        v = q[i + 1]
      assert.equal(b.weld[a], b.weld[v])
      if (mesh.uv[2 * a] !== mesh.uv[2 * v] || mesh.uv[2 * a + 1] !== mesh.uv[2 * v + 1]) split++
    }
    assert.ok(split > 0, seam.key)
  }
  const open = atClosure(graded, 0.4)
  assert.ok(open?.separate)
  const frame = sewnField(graded, 'art', true, 0, open)
  assert.ok(frame.lines?.length)
  assert.ok(frame.focus?.paired)
  assert.deepEqual(frame.print!.uv, print.uv)
  assert.notDeepEqual(frame.positions, field.positions)
  assert.deepEqual(sewnField(graded, 'art', false).print!.uv, print.uv)
  for (const layer of ['pieces', 'stretch', 'load'] as const) {
    const view = sewnField(direct, layer, true)
    assert.equal(view.print, undefined)
    assert.ok(view.lines?.length)
    assert.deepEqual(view.positions, field.positions)
  }
})
test('review GLB carries actual decoded ink and trial metadata, with no production or standard-body claim', async () => {
  const tex = {
    width: 2,
    height: 2,
    rgba: new Uint8Array([31, 14, 3, 255, 0, 0, 0, 0, 100, 50, 10, 128, 7, 81, 93, 255]),
  }
  const abort = new AbortController()
  for (const r of [direct, graded]) {
    const file = await sewnPrintGLB(r, tex, 150, abort.signal)
    const dv = new DataView(file)
    const end = 20 + dv.getUint32(12, true)
    const meta = JSON.parse(new TextDecoder().decode(file.slice(20, end)))
    assert.equal(meta.asset.extras.profile, undefined)
    assert.equal(meta.extras.productionReady, false)
    assert.equal(meta.extras.digitalPass, r.report.digitalPass)
    assert.equal(meta.extras.grading, r === graded ? 'graded' : 'printed')
    assert.deepEqual(meta.extras.paperToSewn, Array.from(b.weld))
    assert.deepEqual(meta.extras.panelPerFace, Array.from(b.panel))
    assert.deepEqual(meta.extras.textureSize, [2, 2])
    const v = meta.bufferViews[meta.images[0].bufferView],
      start = end + 8 + v.byteOffset
    const png = new Blob([file.slice(start, start + v.byteLength)])
    const px: number[] = []
    for await (const row of decode(png, 2, 2, 4)) px.push(...row)
    assert.deepEqual(px, [31, 14, 3, 255, 0, 0, 0, 0, 199, 100, 20, 128, 7, 81, 93, 255])
  }
  assert.equal(tex.rgba[8], 100)
  abort.abort()
  await assert.rejects(sewnPrintGLB(direct, tex, 150, abort.signal), { name: 'AbortError' })
})
