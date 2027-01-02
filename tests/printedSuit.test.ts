import { printLayout } from '../src/print/transfer/layout.ts'
import { cutLayout } from '../src/simulation/sewn/allowance.ts'
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { materialSupport } from '../src/simulation/sewn/criteria.ts'
import { decodeBlock } from '../src/simulation/sewn/template.ts'
import { seamOverlay } from '../src/simulation/field.ts'
import { atClosure } from '../src/simulation/sewn/frames.ts'
import { decodeTrial, digest } from '../src/simulation/sewn/snapshot.ts'
import {
  checkPrintScale,
  checkMaterial,
  sewnField,
  sewnMesh,
  sewnPrintGLB,
} from '../src/print/sewn.ts'
import { decode } from '../src/print/png.ts'
import {
  locateLoad,
  locateStretch,
  paperLocator,
  seamSummary,
  seamTension,
  stitchLengths,
  stretchCaption,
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
    let x = 0,
      y = 0,
      worn = 0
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
      x += cell.x
      y += cell.y
      worn += cell.worn
      for (const j of [i, i + 1]) {
        const f = seamTension(t, q[j], q[j + 2])
        const r = seamTension(t, q[j + 2], q[j])
        assert.ok(Math.abs(f.axial - r.axial) < 1e-8)
        assert.ok(Math.abs(f.opening - r.opening) < 1e-8)
      }
      count++
    }
    assert.deepEqual(seamSummary(t, seam), { x, y, worn })
    const row = stitchLengths(t, tightestStep(t, seam))
    assert.equal(row.worn / Math.min(row.x, row.y), highest)
    assert.throws(() => stitchLengths(t, { seam, step: row.count }), /没有这段/)
  }
  assert.equal(
    count,
    b.seams.reduce((n, q) => n + q.points.length / 2 - 1, 0),
  )
})

test('membrane tensions are directional energy derivatives in the original grain', () => {
  const q = b.seams[0].points
  const a = q[0],
    c = q[2]
  const ids = Array.from({ length: b.faces }, (_, j) =>
    Array.from(b.triangles.subarray(3 * j, 3 * j + 3)),
  ).find((v) => v.includes(a) && v.includes(c))!
  const e = ids.find((v) => v !== a && v !== c)!
  const t = { ...graded, paper: graded.paper.slice(), points: graded.points.slice() }
  const [kx, ky] = t.report.materialNPerM
  // An oblique edge and in-plane shear. The displacement of a reference
  // vector (u, v) is (u, 0, 0) along and (0, v, 0) across for each test.
  const u = 0.6,
    v = 0.8
  t.paper.set([0, 0], 2 * a)
  t.paper.set([3, 4], 2 * c)
  t.paper.set([-4, 3], 2 * e)
  const set = (effort: number, cross: number, shear: number) => {
    t.points.set([0, 0, 0], 4 * b.weld[a])
    t.points.set([5 * effort, 0, 0], 4 * b.weld[c])
    t.points.set([5 * shear, 5 * cross, 0], 4 * b.weld[e])
  }
  function energy(x: number, y: number, s: number) {
    const a = [u * x - v * s, -v * y],
      c = [v * x + u * s, u * y]
    const fibre = (p: number[]) => 0.5 * Math.max(0, Math.hypot(...p) - 1) ** 2
    const bias = (sign: number) => fibre(a.map((z, i) => (z + sign * c[i]) / Math.SQRT2))
    return (
      kx * fibre(a) +
      ky * fibre(c) +
      0.08 * Math.min(kx, ky) * (bias(1) + bias(-1)) +
      0.5 * ((25 * ky) / 290) * (a[0] * c[0] + a[1] * c[1]) ** 2
    )
  }
  const h = 1e-6
  for (const [x, y, s] of [
    [1.5, 1.25, 0.25],
    [0.75, 0.75, 0],
    [1, 1.5, -0.125],
    [1.5, 1, 0],
  ]) {
    set(x, y, s)
    const { axial, opening } = seamTension(t, a, c)
    assert.ok(Math.abs(axial - (energy(x + h, y, s) - energy(x - h, y, s)) / (2 * h)) < 1e-6)
    assert.ok(Math.abs(opening - (energy(x, y + h, s) - energy(x, y - h, s)) / (2 * h)) < 1e-6)
  }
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
const layout = printLayout(graded, cutLayout(b, graded.paper, graded.report.mmPerPixel, 6))
const { net } = layout.blank
test('a print chart must match the graded net, scale and accepted simulation', () => {
  assert.equal(checkMaterial(graded, net), net)
  assert.throws(() => sewnField(graded, 'art', false), /印花位置/)
  assert.throws(() => checkMaterial(direct, net))
  assert.throws(() => checkMaterial(graded, net, 150))
  assert.throws(() =>
    checkMaterial(
      graded,
      net.map((q, i) => (i % 2 ? q : 1 - q)),
    ),
  )
  assert.throws(() =>
    checkMaterial(
      graded,
      net.map((q, i) => (i ? q : q + 0.001)),
    ),
  )
  assert.throws(() => checkMaterial(graded, net.subarray(2)))
  assert.throws(() =>
    checkMaterial(
      graded,
      Float32Array.from(b.raw, (q, i) => q / (i % 2 ? 1600 : 1200)),
    ),
  )
  assert.throws(() => checkMaterial({ ...graded, block: { ...b, id: 'incompatible' } }, net))
})
test('closed seams share precise solved positions and smooth normals, retaining independent print coordinates', () => {
  const mesh = sewnMesh(graded, net)
  const field = sewnField(graded, 'art', false, -1, undefined, net)
  assert.equal(field.lines, undefined)
  assert.equal(mesh.index.length, b.faces * 3)
  assert.ok(field.print)
  const print = field.print
  for (let c = 0; c < b.triangles.length; c++) {
    const i = b.triangles[c],
      j = b.sewn[c]
    assert.equal(j, b.weld[i])
    for (let k = 0; k < 3; k++) {
      assert.equal(mesh.positions[3 * i + k], Math.fround(graded.points[4 * j + k] * 0.001))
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
  const outer = b.seams.findIndex(({ key }) => key.startsWith('footOuter-'))
  assert.ok(outer >= 0)
  const selected = sewnField(graded, 'art', true, outer, undefined, net)
  const original = seamOverlay(graded, outer)
  assert.equal(original.focus?.seam, outer)
  assert.deepEqual(original.focus, selected.focus)
  assert.deepEqual(original.lines, selected.lines)
  const open = atClosure(graded, 0.4)
  assert.ok(open?.separate)
  const frame = sewnField(graded, 'art', true, 0, open, net)
  assert.ok(frame.lines?.length)
  assert.ok(frame.focus?.paired)
  assert.deepEqual(frame.print!.uv, print.uv)
  assert.notDeepEqual(frame.positions, field.positions)
  assert.deepEqual(sewnField(graded, 'art', false, -1, undefined, net).print!.uv, print.uv)
  for (const layer of ['pieces', 'stretch', 'load'] as const) {
    const view = sewnField(graded, layer, true)
    assert.equal(view.print, undefined)
    assert.ok(view.lines?.length)
    assert.deepEqual(view.positions, field.positions)
  }
})
test('review GLB carries actual decoded ink and trial metadata, with no production or standard-body claim', async () => {
  const tex = {
    width: 2,
    height: 2,
    net,
    print: { width: 18000, height: 24000, cm: layout.cm, allowanceMm: 6, checked: true },
    rgba: new Uint8Array([31, 14, 3, 255, 0, 0, 0, 0, 100, 50, 10, 128, 7, 81, 93, 255]),
  }
  const abort = new AbortController()
  await assert.rejects(sewnPrintGLB(direct, tex, 150, abort.signal, net))
  await assert.rejects(sewnPrintGLB(graded, tex, layout.cm, abort.signal, net.slice()), /裁片位置/)
  await assert.rejects(
    sewnPrintGLB(
      graded,
      { ...tex, print: { ...tex.print, checked: false } },
      layout.cm,
      abort.signal,
      net,
    ),
    /未通过/,
  )
  await assert.rejects(
    sewnPrintGLB(
      graded,
      { ...tex, print: { ...tex.print, height: 23999 } },
      layout.cm,
      abort.signal,
      net,
    ),
    /印花尺寸/,
  )
  const contact = decodeTrial(get(info.contact), b, 0)
  for (const r of [graded, contact]) {
    const file = await sewnPrintGLB(r, tex, layout.cm, abort.signal, net)
    const dv = new DataView(file)
    const end = 20 + dv.getUint32(12, true)
    const meta = JSON.parse(new TextDecoder().decode(file.slice(20, end)))
    assert.equal(meta.asset.extras.profile, undefined)
    assert.equal(meta.extras.productionReady, false)
    assert.equal(meta.extras.digitalPass, r.report.digitalPass)
    assert.equal(meta.extras.grading, 'graded')
    assert.equal(meta.extras.coordinates, 'sewn-material-v1')
    assert.equal(meta.extras.printWidthCm, layout.cm)
    assert.equal(meta.extras.printHeightCm, (layout.cm * 1600) / 1200)
    assert.deepEqual(meta.extras.printSize, [18000, 24000])
    assert.equal(meta.extras.seamAllowanceMm, 6)
    assert.equal(meta.extras.transferBackingKPaPerMm, 0)
    assert.equal(meta.extras.backingKPaPerMm, r.report.backingKPaPerMm)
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
  // Hiding the independently fitted skin must remove the node, not close
  // the fabric hole and not tint the verified texture in either download.
  const fabric = Uint8Array.from(b.panel, (p) => Number(p !== b.panel[0]))
  const view = { ...tex, fabric }
  const mannequin = {
    positions: new Float32Array([0, 0, 0, 0.1, 0, 0, 0, 0.1, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    index: new Uint16Array([0, 1, 2]),
  }
  const shirt = await sewnPrintGLB(graded, view, layout.cm, abort.signal, net)
  const worn = await sewnPrintGLB(graded, view, layout.cm, abort.signal, net, mannequin)
  function details(file: ArrayBuffer) {
    const end = 20 + new DataView(file).getUint32(12, true)
    const doc = JSON.parse(new TextDecoder().decode(file.slice(20, end)))
    function chunk(i: number) {
      const v = doc.bufferViews[i],
        start = end + 8 + v.byteOffset
      return file.slice(start, start + v.byteLength)
    }
    return { doc, chunk }
  }
  const plain = details(shirt),
    full = details(worn)
  assert.deepEqual(plain.doc.scenes[0].nodes, [0])
  assert.deepEqual(full.doc.scenes[0].nodes, [0, 1])
  assert.equal(plain.doc.materials[0].alphaMode, 'MASK')
  assert.equal(full.doc.materials[0].alphaMode, 'MASK')
  assert.equal(full.doc.meshes[1].primitives[0].attributes.TEXCOORD_0, undefined)
  assert.deepEqual(new Float32Array(full.chunk(5)), mannequin.positions)
  const kept = b.triangles.filter((_, i) => !!fabric[Math.floor(i / 3)])
  const vertices = full.doc.extras.originalPaperVertex
  const indices = new Uint16Array(full.chunk(3))
  assert.deepEqual(
    indices.map((i) => vertices[i]),
    kept,
  )
  assert.equal(vertices.length, new Set(indices).size)
  assert.equal(vertices.length, full.doc.accessors[0].count)
  assert.ok(vertices.length < b.paperNodes)
  const uv = new Float32Array(full.chunk(2))
  for (let i = 0; i < uv.length; i++) assert.equal(uv[i], net[2 * vertices[i >> 1] + (i & 1)])
  assert.deepEqual(full.doc.extras.panelPerFace, Array.from(b.panel.filter((_, i) => fabric[i])))
  assert.deepEqual(
    full.doc.extras.originalFace,
    Array.from(fabric.keys()).filter((i) => fabric[i]),
  )
  assert.deepEqual(full.doc.extras.paperToSewn, Array.from(b.weld))
  for (const invalid of [new Uint8Array(fabric.length), fabric.slice(1)])
    await assert.rejects(
      sewnPrintGLB(graded, { ...view, fabric: invalid }, layout.cm, abort.signal, net),
      /布面/,
    )
  for (let i = 0; i < 5; i++) assert.deepEqual(plain.chunk(i), full.chunk(i))
  assert.deepEqual(
    full.chunk(4),
    details(await sewnPrintGLB(graded, tex, layout.cm, abort.signal, net)).chunk(4),
  )
  assert.equal(fabric[0], 0)
  abort.abort()
  await assert.rejects(sewnPrintGLB(direct, tex, 150, abort.signal, net), { name: 'AbortError' })
})

test('the load marker encloses its reported welded node on both sides of a seam', () => {
  const field = sewnField(graded, 'load', false)
  const { load } = graded.report
  assert.ok(Math.abs(load.peak - graded.load[load.hotspot.node]) < 1e-4)
  assert.deepEqual(
    load.hotspot.patches.map((p) => p.radiusMm),
    [5, 10],
  )
  for (const node of [load.hotspot.node, b.weld[b.seams[0].points[0]]]) {
    const state = {
      ...graded,
      report: { ...graded.report, load: { ...load, hotspot: { ...load.hotspot, node } } },
    }
    const result = locateLoad(state, field)
    assert.equal(result.colors, field.colors)
    assert.equal(result.positions, field.positions)
    assert.equal(result.focus!.segments, result.lines)
    assert.ok(Number.isFinite(result.focus!.pitch + result.focus!.yaw))
    const path = result.lines!
    assert.equal(path.length, 6 * b.sewn.filter((id) => id === node).length)
    const hits = new Map<string, number>()
    for (let i = 0; i < path.length; i += 3) {
      const key = path.slice(i, i + 3).join(',')
      hits.set(key, (hits.get(key) ?? 0) + 1)
      assert.ok(
        Math.hypot(...[0, 1, 2].map((k) => 1000 * path[i + k] - state.points[4 * node + k])) <
          3.851,
      )
    }
    assert.ok(hits.size >= 3)
    for (const count of hits.values()) assert.equal(count, 2)
  }
})

test('brief seam readings compare each paper edge at the displayed precision', () => {
  const caption = (x: number, y: number) => stretchCaption({ x, y, worn: 10, step: 0, count: 12 })
  assert.equal(caption(8, 8.001), '第 1 / 12 段，两侧缝边都拉长 25.0%。')
  assert.equal(caption(8, 9), '第 1 / 12 段，两侧缝边分别拉长 25.0% 和 11.1%。')
  assert.equal(caption(8, 12), '第 1 / 12 段，一边拉长 25.0%，另一边缩短 16.7%。')
  assert.match(caption(10, 10.001), /长度不变/)
})
