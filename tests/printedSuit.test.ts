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
import info from '../public/examples/sewn/index.json' with { type: 'json' }

const read = (path: string) =>
  new Uint8Array(readFileSync(new URL('../public/' + path, import.meta.url)))
const b = decodeBlock(read('cuts/ZF-Atlas-6.zfsew'))
const get = (key: string) => read('examples/sewn/' + key + '.zfr')
const raw = info.printed['150']
const direct = decodeTrial(get(raw.supported), b, materialSupport.backing, 150)
const graded = decodeTrial(get(info.supported), b, materialSupport.backing)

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
