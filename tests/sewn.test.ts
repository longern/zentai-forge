import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { gzipSync, gunzipSync } from 'fflate'
import { Triangle, Vector3 } from 'three'
import { createTemplate } from '../src/engine/mesh.ts'
import { defaults } from '../src/engine/measurements.ts'
import { pattern, principalRatio } from '../src/simulation/pattern.ts'
import { attach, auditTopology, decodeBlock } from '../src/simulation/sewn/template.ts'
import { prepare, liftRegistration } from '../src/simulation/sewn/fit.ts'
import { Surface, crosses } from '../src/simulation/sewn/surface.ts'
import { basis, gradingEase, metric } from '../src/simulation/sewn/metric.ts'
import { inspectRims, stageFailures, type StageMetrics } from '../src/simulation/sewn/inspect.ts'
import {
  localRange,
  sections,
  sectionGauge,
  extremitySections,
} from '../src/simulation/sewn/rings.ts'
import { fitPlane, localFrame } from '../src/simulation/sewn/planes.ts'
import {
  pack,
  assemble,
  merge,
  length,
  liftOpening,
  packPlanes,
  supportRecords,
} from '../src/simulation/sewn/assemble.ts'
import { seamView } from '../src/simulation/sewn/view.ts'
import { sew } from '../src/simulation/sewn/trial.ts'
import { trialGLB } from '../src/simulation/sewn/glb.ts'
import {
  addSupports,
  examine,
  orientationPlanes,
  separatingPlane,
  weldContacts,
  type Contacts,
} from '../src/simulation/sewn/contact.ts'
import { unsettledSites } from '../src/simulation/sewn/lips.ts'
import { seamName, seamPlacement } from '../src/simulation/sewn/labels.ts'
import { misplacedEnds } from '../src/simulation/sewn/junctions.ts'
import { inspectRoutes } from '../src/simulation/sewn/routes.ts'
import { probe } from '../src/simulation/sewn/probe.ts'
import { mandrelProbe } from '../src/simulation/sewn/mandrel.ts'
import {
  bendingRigidityMicroNm,
  bandStatus,
  scaleConflict,
  screens,
  widthBounds,
} from '../src/simulation/sewn/criteria.ts'
import { tangent, paperCorrection, dartCorrection } from '../src/simulation/sewn/adjoint.ts'
import { revise } from '../src/simulation/sewn/revise.ts'
import { fabrics, type Fabric } from '../src/simulation/stitch.ts'

const make = await createTemplate(
  new Uint8Array(readFileSync(new URL('../public/garment.bin', import.meta.url))).buffer,
)
const p = pattern(await make(defaults))
const source = readFileSync(new URL('../public/cuts/ZF-Atlas-6.zfsew', import.meta.url))
const b = decodeBlock(source)
const fit = prepare(b, p, 'balanced')

test('all routes are measured on the shell, without changing a single position', () => {
  const { body, reference } = fit
  const positions = pack(reference.points)
  const report = inspectRoutes(b, body.points, reference.points)
  assert.deepEqual(pack(reference.points), positions)
  assert.equal(report.passed, true)
  assert.equal(report.runs.length, 52)
  assert.deepEqual(
    report.runs.map((r) => r.key),
    b.seams.map((s) => s.key),
  )
  assert.equal(report.profiles.length, 4)
  for (const profile of report.profiles) {
    const index = b.seams.findIndex((s) => s.key === profile.key)
    const placement = seamPlacement(report, index)
    assert.match(placement, /脚掌侧面量了 65 处/)
    const lowest = Math.min(...profile.sections.map((point) => point.riseMm))
    assert.ok(placement.includes(lowest.toFixed(1) + ' mm'))
    assert.equal(profile.sections.length, 65)
    assert.equal(profile.sections[0].station, 20)
    assert.equal(profile.sections.at(-1)?.station, 84)
    for (const { widthMm, insetMm, riseMm } of profile.sections) {
      assert.ok(widthMm > 0 && insetMm >= -1e-5 && insetMm < widthMm * 0.2)
      assert.ok(riseMm >= widthMm * 0.05)
    }
  }
})

test('a side seam dipping under one foot fails even with the correct endpoints', () => {
  const { body, reference } = fit
  const positions = reference.points.map((v) => v.clone())
  const seam = b.seams.find((s) => s.key === 'footOuter-R')!
  const vertices = seam.points.filter((_, j) => j % 2 === 0).map((id) => b.weld[id])
  const centre = vertices[Math.floor(vertices.length / 2)]
  // Same panels, same welded joins, toe and heel. Move just one point
  // below the adjacent sole so the cross-section finds it at the floor.
  const sole = Math.min(...positions.map((v) => v.y))
  positions[centre].y = sole - 1
  const report = inspectRoutes(b, body.points, positions)
  assert.deepEqual(misplacedEnds(b), new Set())
  assert.equal(report.passed, false)
  const outer = report.profiles.find((a) => a.key === seam.key)!
  assert.ok(outer.sections.some((v) => !v.passed && v.riseMm < v.widthMm * 0.05))
  assert.ok(outer.sections.some((v) => v.passed))
  assert.ok(report.profiles.filter((a) => a.key.endsWith('-L')).every((v) => v.passed))
})

test('route checks reject crossed lips, a return over the palm and incomplete templates', () => {
  const { body, reference } = fit
  const swap = (a: string, z: string) => {
    const seams = b.seams.map((s) => ({
      ...s,
      key: s.key === a ? z : s.key === z ? a : s.key,
    }))
    const report = inspectRoutes({ ...b, seams }, body.points, reference.points)
    assert.equal(report.passed, false)
    for (const key of [a, z]) assert.equal(report.runs.find((s) => s.key === key)?.passed, false)
  }
  swap('footInner-L', 'footOuter-L')
  swap('frontArm-R', 'backArm-R')
  swap('hoodDart-L', 'crown-L')
  swap('side-R', 'waistDart-R')
  swap('thumbVolar-R', 'thumbDorsal-R')
  swap('finger0-L', 'finger2-L')
  swap('cuff-R', 'thumb-R')
  swap('sleeve-L', 'inseam-L')
  assert.throws(
    () => inspectRoutes({ ...b, seams: b.seams.slice(1) }, body.points, reference.points),
    /缺少对应的缝线/,
  )
})

test('joining two paths takes a shared weld, even at identical xyz', () => {
  const foot = b.seams.find(({ key }) => key === 'footInner-L')!
  const atToe = b.weld[foot.points[0]]
  assert.deepEqual(misplacedEnds(b), new Set())
  const split = b.seams.map((s) => {
    if (s !== foot) return s
    const points = s.points.slice()
    // Move just the toe end of one seam to a new sewn id.
    points[0] = b.weld.length
    points[1] = b.weld.length + 1
    return { ...s, points }
  })
  const weld = Uint16Array.from([...b.weld, b.sewnNodes, b.sewnNodes])
  assert.deepEqual(misplacedEnds({ seams: split, weld }), new Set(['footInner-L', 'footOuter-L']))
  weld.fill(atToe, b.weld.length)
  assert.deepEqual(misplacedEnds({ seams: split, weld }), new Set())
})

test('only the upper circumferential target permits a tight ankle', () => {
  assert.equal(bandStatus('ankle', 0.18), 'normal')
  assert.equal(bandStatus('ankle', 0.23), 'tightAnkle')
  assert.equal(bandStatus('calf', 0.23), 'fail')
  assert.equal(bandStatus('wrist', 0.23), 'fail')
  for (const value of [-0.01, 0.0299, 0.50001, NaN, Infinity])
    assert.equal(bandStatus('ankle', value), 'fail')
})

test('modal crease constraints keep measurements, the body and both glove placements valid', async () => {
  const inputs = { ...defaults, wrist: 18.5, forearm: 28.5 }
  const wrist = await make(inputs)
  assert.ok(wrist.residual < 0.08)
  const placement = prepare(b, pattern(wrist), 'balanced', fit.paper)
  assert.equal(placement.body.intersections().length, 0)
  assert.equal(placement.reference.intersections().length, 0)
  assert.equal(placement.reference.intersections(placement.body).length, 0)
})

test('guided oblique sections isolate each arm and leg and recover independent tape positions', () => {
  const tilted = [
    [-4, -4],
    [4, -4],
    [4, 4],
    [0, 2],
    [-4, 4],
  ].map(([x, z]) => new Vector3(x + 30, 0.4 * x + 0.9 * z - 50, z + 200))
  const plane = fitPlane(tilted)
  assert.ok(tilted.map(localFrame(plane)).every((p) => Math.abs(p.y) < 1e-8))
  assert.throws(() => fitPlane([new Vector3(), new Vector3(1, 0, 0), new Vector3(2, 0, 0)]))
  const a = extremitySections(b, fit.body, fit.reference.points, fit.paper)
  assert.equal(a.length, 19)
  assert.equal(new Set(a.map((r) => r.key + r.side)).size, a.length)
  for (const row of a) {
    if (row.side) assert.equal(row.plane.origin[0] < 0, row.side === 'L')
    assert.ok(row.worn > 140 && row.worn < 650 && Math.abs(row.worn - row.body) < 28)
    assert.ok(
      Math.abs(row.skin.reduce((l, [x, y, u, v]) => l + Math.hypot(x - u, y - v), 0) - row.body) <
        1e-6,
    )
    for (const width of [30, 60]) {
      const g = sectionGauge(b, fit.reference.points, fit.paper, 0, width, row.plane)
      const r = width === 30 ? row.local.mm30 : row.local.mm60
      assert.ok(Math.abs(g.total - row.worn) < 1e-7)
      assert.ok(Math.abs(g.sample(g.high).extension - r.max) < 1e-7)
      assert.ok(Math.abs(g.sample(g.low).extension - r.min) < 1e-7)
    }
  }
})

test('each paper half-edge is consumed once in a single genus-zero shell', () => {
  const audit = auditTopology(b)
  assert.equal(b.panels.length, 11)
  assert.equal(new Set(b.seams.map((s) => seamName(s.key))).size, 52)
  assert.equal(audit.paperEdges, 2 * audit.joinedEdges)
  assert.equal(
    audit.joinedEdges,
    b.seams.reduce((sum, q) => sum + q.points.length / 2 - 1, 0),
  )
  assert.equal(b.sewnNodes * 2 - 4, b.faces)
  assert.equal(audit.euler, 2)
})

test('missing, repeated, reversed, misbound and truncated seam records must fail', () => {
  assert.throws(() => auditTopology({ ...b, seams: b.seams.slice(1) }), /未接合/)
  assert.throws(() => auditTopology({ ...b, seams: [...b.seams, b.seams[0]] }), /重复使用/)
  const wrong = structuredClone(b)
  const q = wrong.seams[0].points
  ;[q[1], q[3]] = [q[3], q[1]]
  assert.throws(() => auditTopology(wrong), /没有对应/)
  assert.throws(() => attach({ ...b, topology: b.topology ^ 1 }, p), /拓扑/)
  assert.throws(() => decodeBlock(source.slice(0, source.length / 2)))
})

test('grading uses the parent ease for each interval in each direction', () => {
  const paper = Float64Array.from([0, 0, 10, 0, 20, 0, 0, 2, 10, 2, 20.6, 2, 12, 4, 0, 4])
  const seams = [
    { key: 's1', points: Uint16Array.of(0, 3, 1, 4, 2, 5) },
    { key: 's2', points: Uint16Array.of(6, 1, 7, 0) },
  ]
  const limits = gradingEase({ seams }, paper)
  assert.equal(limits[0], 1.04)
  assert.ok(Math.abs(limits[1] - 1.06) < 1e-12)
  assert.equal(limits[2], 1.095)
  const flipped = seams.map(({ key, points }) => ({
    key,
    points: points.map((_, i) => points[i ^ 1]),
  }))
  assert.deepEqual(gradingEase({ seams: flipped }, paper), limits)
})

test('raw, minimal and balanced net shapes are injective and stored separately', () => {
  assert.notDeepEqual(b.graded, b.balanced)
  for (const paper of [fit.raw, Float64Array.from(b.graded), fit.paper]) {
    assert.doesNotThrow(() => basis(paper, b.triangles))
    assert.deepEqual(inspectRims(b, paper), { self: 0, between: 0 })
  }
  const measure = (xy: Float64Array) => {
    let worst = 0
    for (const { points: q } of b.seams)
      for (let i = 2; i < q.length; i += 2) {
        const x = length(xy, q[i], q[i - 2]),
          y = length(xy, q[i + 1], q[i - 1])
        worst = Math.max(worst, Math.max(x, y) / Math.min(x, y) - 1)
      }
    return worst
  }
  assert.ok(measure(fit.raw) > 0.15)
  assert.ok(measure(fit.paper) < 0.05)
  const reversed = fit.paper.slice()
  const [a, c] = b.triangles
  for (const j of [0, 1])
    [reversed[2 * a + j], reversed[2 * c + j]] = [reversed[2 * c + j], reversed[2 * a + j]]
  assert.throws(() => basis(reversed, b.triangles), /翻面/)
})

test('registered garment surrounds the entire default mandrel and the ten tips are distinct', () => {
  const { reference: s, body } = fit
  assert.equal(s.intersections().length, 0)
  assert.equal(body.intersections().length, 0)
  assert.equal(s.intersections(body).length, 0)
  assert.ok(Math.abs(s.winding(body.points[0]) - 1) < 1e-8)
  assert.ok(Math.abs(body.winding(s.points[0])) < 1e-8)
  const tips = JSON.parse(
    readFileSync(new URL('../src/engine/fingertips.json', import.meta.url), 'utf-8'),
  ) as { side: string; finger: number; vertex: number }[]
  const anchors = tips.map(({ finger, side }) => {
    const key = (finger === 0 ? 'thumb' : 'finger' + 2 * (4 - finger)) + '-' + side
    const row = b.seams.find((s) => s.key === key)!
    return b.weld[row.points.at(-2)!]
  })
  assert.equal(new Set(anchors).size, 10)
  tips.forEach(({ vertex }, i) => {
    const tip = body.points[vertex]
    const d = anchors.map((v) => tip.distanceTo(s.points[v]))
    assert.equal(d.indexOf(Math.min(...d)), i)
    // A thumb fold is allowed to end away from the very tip.
    const q = s.nearest(tip)
    assert.ok(q.distance < 3)
    const panel = b.panels[b.panel[q.face]]
    assert.ok(
      tips[i].finger === 0
        ? panel === 'D-' + tips[i].side
        : ['A-' + tips[i].side, 'C-' + tips[i].side].includes(panel),
    )
  })
})

test('the six actual horizontal sections, not fixed atlas rows, control grading', async () => {
  const baseline = sections(b, p, fit.reference.points, fit.standard, fit.paper, fit.raw)
  assert.equal(baseline.length, 6)
  for (const r of baseline) {
    assert.ok(r.extension > 0.05 && r.extension < 0.18)
    assert.ok(Math.abs(r.relaxed - r.target) < 0.001)
  }
  const q = pattern(await make({ ...defaults, chest: 104 }))
  const g = prepare(b, q, 'balanced')
  assert.ok(g.adjusted)
  const updated = sections(b, q, g.reference.points, g.standard, g.paper, g.raw)
  for (const r of updated) assert.ok(Math.abs(r.relaxed - r.target) < 1, r.key)
  const x = updated.find((r) => r.key === 'chest')!
  assert.ok(x.relaxed - x.base > 70 && x.relaxed - x.base < 78)
  assert.deepEqual(inspectRims(b, g.paper), { self: 0, between: 0 })
  assert.equal(g.reference.intersections(g.body).length, 0)
  assert.equal(g.reference.intersections().length, 0)
  assert.deepEqual(fit.paper, Float64Array.from(b.balanced))
})

test('singular stretch is independent of in-plane orientation and world pose', () => {
  const p = new Float64Array([0, 0, 20, 0, 0, -20])
  const t = new Uint16Array([0, 1, 2])
  const m = metric(basis(p, t), t, [
    new Vector3(2, 0, 1),
    new Vector3(2, 25, 1),
    new Vector3(2, 0, 17),
  ])
  assert.ok(Math.abs(principalRatio(m[0], m[1], m[2]) - 1.25) < 1e-10)
})

test('contact detects piercing and coplanar overlaps but allows proper shared edges', () => {
  const a = new Vector3(),
    b = new Vector3(1, 0, 0),
    c = new Vector3(0, 1, 0)
  const t = new Triangle(a, b, c)
  const samePlane = new Triangle(a, b, new Vector3(0.5, 0.5, 0))
  const beside = new Triangle(b, a, new Vector3(0.5, -1, 0))
  const transverse = new Triangle(
    new Vector3(0.2, 0.2, -1),
    new Vector3(0.2, 0.2, 1),
    new Vector3(0.8, 0.8, 1),
  )
  const separate = new Triangle(
    ...([a, b, c].map((p) => p.clone().add(new Vector3(0, 0, 0.7))) as [Vector3, Vector3, Vector3]),
  )
  assert.equal(crosses(t, beside, true), false)
  assert.equal(crosses(t, samePlane, true), true)
  assert.equal(crosses(t, transverse), true)
  assert.equal(crosses(t, separate), false)
  const plane = separatingPlane(separate, t)!
  assert.ok(plane.n.dot(separate.a) > plane.d && plane.n.dot(t.a) < plane.d)
  const surface = new Surface([a, b, c], new Uint16Array([0, 1, 2]))
  assert.ok(Math.abs(surface.nearest(new Vector3(0.25, 0.25, 2)).distance - 2) < 1e-8)
})

test('contact can slide across adjacent facets without a tangential pin', () => {
  const base = new Triangle(new Vector3(), new Vector3(1, 0, 0), new Vector3(0, 1, 0))
  for (const z of [0.6, -0.1]) {
    const offset = new Vector3(7, 0, z)
    const cloth = new Triangle(
      ...([base.a, base.b, base.c].map((p) => p.clone().add(offset)) as [
        Vector3,
        Vector3,
        Vector3,
      ]),
    )
    const support = separatingPlane(cloth, base)!
    assert.ok(support.n.z > 0.99)
    assert.ok([cloth.a, cloth.b, cloth.c].every((p) => p.dot(support.n) > support.d))
    assert.ok([base.a, base.b, base.c].every((p) => p.dot(support.n) < support.d))
  }
})

test('seam springs have distinct degrees of freedom before welding', () => {
  const { reference, normals, paper } = fit
  const loose = assemble(b, paper, reference.points, normals, 'CL02')
  assert.equal(loose.initial.length, b.paperNodes)
  const separation = loose.stitches.map(({ a, b }) => loose.initial[a].distanceTo(loose.initial[b]))
  assert.ok(Math.max(...separation) > 4)
  const welded = merge(b, loose.initial)
  const cl = assemble(b, paper, reference.points, normals, 'CL02', welded)
  assert.equal(cl.initial.length, b.sewnNodes)
  assert.ok(cl.stepper.links.length < loose.stepper.links.length)
})

test('extra face normals stay separate from the nodal contact planes', () => {
  const { reference, normals, paper } = fit
  const { stepper, initial } = assemble(b, paper, reference.points, normals, 'CL02')
  const up = new Vector3(0, 1, 0)
  const supports = initial.map((_, k) => (k === 0 ? [{ n: up, d: -0.125 }] : []))
  const idx = new Uint32Array(stepper.nodes.buffer)
  const samples = new Map([
    [2, up],
    [b.faces - 1, new Vector3(1, 0, 0)],
  ])
  packPlanes(stepper, supports, samples)
  assert.equal(stepper.dualNormals, true)
  assert.deepEqual(Array.from(stepper.support!.slice(8, 12)), [0, 1, 0, 1])
  assert.deepEqual(Array.from(stepper.support!.slice(-8)), [1, 0, 0, 1, 0, 1, 0, -0.125])
  assert.equal(idx[11], b.faces)
  assert.equal(idx[23], b.faces + 1)
  assert.deepEqual(supportRecords(stepper), {
    halfspaces: [0, 0, 1, 0, -0.125],
    areaNormals: [2, 0, 1, 0, b.faces - 1, 1, 0, 0],
  })
  packPlanes(stepper, supports)
  assert.equal(stepper.dualNormals, false)
  assert.equal(idx[11], 1)
  assert.equal(idx[23], 2)
  assert.deepEqual(supportRecords(stepper), {
    halfspaces: [0, 0, 1, 0, -0.125],
    areaNormals: [],
  })
  supports.at(-1)!.push({ n: up, d: 0 }, { n: up, d: -2 })
  packPlanes(stepper, supports, samples)
  const idLast = initial.length - 1
  assert.deepEqual(supportRecords(stepper).halfspaces.slice(5), [
    idLast,
    0,
    1,
    0,
    0,
    idLast,
    0,
    1,
    0,
    -2,
  ])
  assert.throws(() => packPlanes(stepper, supports, new Map([[b.faces, up]])))
  assert.throws(() => packPlanes(stepper, supports, new Map([[1, new Vector3(NaN, 0, 0)]])))
  assert.throws(() => packPlanes(stepper, []))
})

test('a refined sewing block preserves sub-ulp midpoints on a full-width sheet', () => {
  assert.ok(b.balanced instanceof Float32Array)
  const z = Buffer.from(gunzipSync(source))
  const head = 12 + z.readUInt32LE(8)
  const meta = JSON.parse(z.toString('utf8', 12, head))
  const start = head + 16 * b.paperNodes
  const end = start + b.balanced.byteLength
  const doubles = Float64Array.from(b.balanced)
  const mid = 2048 + 2 ** -13
  assert.notEqual(mid, Math.fround(mid))
  doubles[0] = mid
  const encode = (balancedBits: number) => {
    const json = Buffer.from(JSON.stringify({ ...meta, balancedBits }))
    const header = Buffer.alloc(12 + Math.ceil(json.length / 4) * 4, 32)
    z.copy(header, 0, 0, 8)
    header.writeUInt32LE(header.length - 12, 8)
    json.copy(header, 12)
    return gzipSync(
      Buffer.concat([
        header,
        z.subarray(head, start),
        Buffer.from(doubles.buffer),
        z.subarray(end),
      ]),
      { level: 0 },
    )
  }
  const finer = decodeBlock(encode(64))
  assert.equal(finer.balanced[0], mid)
  assert.deepEqual(finer.balanced, doubles)
  assert.deepEqual(finer.offset, b.offset)
  assert.deepEqual(finer.triangles, b.triangles)
  assert.throws(() => decodeBlock(encode(16)))
  doubles[1] = NaN
  assert.throws(() => decodeBlock(encode(64)))
})

test('subdivision of a graded registration keeps old vertices and both lips on the same surface', () => {
  const points = [new Vector3(1, 2, 3), new Vector3(5, 10, 15)]
  const coarse = { ...b, paperNodes: 4, sewnNodes: 2, weld: Uint16Array.of(0, 1, 1, 0) }
  const edges = Uint16Array.of(0, 1, 2, 3, 0, 4, 5, 3)
  const refined = {
    ...b,
    paperNodes: 8,
    sewnNodes: 4,
    weld: Uint16Array.of(0, 1, 1, 0, 2, 2, 3, 3),
    refinement: { coarse, paperEdges: edges },
  }
  const lifted = liftRegistration(refined, points)
  assert.deepEqual(lifted.slice(0, 2), points)
  assert.deepEqual(lifted[2].toArray(), [3, 6, 9])
  assert.deepEqual(lifted[3].toArray(), [2, 4, 6])
  assert.throws(() => liftRegistration(coarse, points), /缺少/)
  assert.throws(() => liftRegistration({ ...refined, sewnNodes: 5 }, points), /不完整/)
  edges[7] = 2
  assert.throws(() => liftRegistration(refined, points), /位置不一致/)
})

test('edge refinement carries separate opening positions through all levels', () => {
  const points = [
    new Vector3(1, 3, -2),
    new Vector3(7, 5, 6),
    new Vector3(1, -3, -2),
    new Vector3(7, -5, 6),
  ]
  const refined = liftOpening(points, Uint16Array.of(0, 1, 2, 3, 0, 4, 2, 5), 8)
  assert.deepEqual(refined[4].toArray(), [4, 4, 2])
  assert.deepEqual(refined[6].toArray(), [2.5, 3.5, 0])
  assert.equal(refined[6].distanceTo(refined[7]), 7)
  assert.deepEqual(points[0].toArray(), [1, 3, -2])
  assert.throws(() => liftOpening(points, Uint16Array.of(2, 2), 5), /父边/)
  assert.throws(() => liftOpening(points, Uint16Array.of(0, 5), 5), /父边/)
  assert.throws(() => liftOpening(points, Uint16Array.of(0, 1), 6), /边数/)
})

test('welding retains body support on both sides and releases opposing lip separators', () => {
  const x = new Vector3(1, 0, 0),
    y = new Vector3(0, 1, 0)
  const contacts = [
    [
      { n: x, d: -0.8 },
      { n: y, d: 0.02, lip: true },
    ],
    [
      { n: y, d: -0.4 },
      { n: x, d: -0.7 },
      { n: y.clone().negate(), d: 0.02, lip: true },
    ],
    [],
  ]
  const closed = weldContacts(contacts, Uint16Array.of(0, 0, 1), 2)
  assert.deepEqual(closed, [
    [
      { n: x, d: -0.7 },
      { n: y, d: -0.4 },
    ],
    [],
  ])
  assert.equal(contacts[0][0].d, -0.8)
})

test('lip planes wait for a moving body contact on either side of the same stitch', () => {
  const weld = new Uint16Array([0, 1, 0, 1])
  const n = new Vector3(1, 0, 0)
  const rest = [new Vector3(2, 0, 0), new Vector3(1, 0, 0)]
  const open = Array.from(weld, (i) => rest[i].clone())
  const planes = [[], [{ n, d: 1, lip: true }], [{ n, d: -0.4 }], []]
  open[2].x -= 0.9
  assert.deepEqual([...unsettledSites(weld, rest, open, planes)], [0])
  open[2].x += 0.5
  assert.equal(unsettledSites(weld, rest, open, planes).size, 0)
})

test('sliding on one surface triggers no medial pins, opposing body features do', () => {
  const plane = (z: number) =>
    new Surface(
      [new Vector3(-5, -5, z), new Vector3(10, -5, z), new Vector3(-5, 10, z)],
      new Uint16Array([0, 1, 2]),
    )
  const body = plane(0),
    rest = plane(0.25)
  const contacts: Contacts = [[], [], []]
  const extra = new Map<number, Vector3>()
  const audit = examine(rest, body)
  // A nearby projection with a changed normal on the same side.
  const n = new Vector3(0.6, 0, 0.8)
  audit.close = [{ face: 0, here: new Vector3(2, 0, 0), normal: n }]
  assert.equal(addSupports(contacts, rest, rest, body, audit, extra), 0)
  assert.equal(contacts.flat().length, 0)
  audit.reversed = [{ face: 0, normal: n }]
  assert.equal(addSupports(contacts, rest, rest, body, audit, extra), 1)
  assert.deepEqual(extra.get(0), n)
  assert.equal(contacts.flat().length, 0)
  // An opposing surface across a 4 mm cleft still constrains the face.
  audit.reversed = []
  audit.close = [{ face: 0, here: new Vector3(0, 0, 4), normal: new Vector3(0, 0, -1) }]
  assert.equal(addSupports(contacts, rest, rest, body, audit, extra), 3)
  for (const [p] of contacts) {
    assert.ok(p.n.z < -0.999)
    assert.ok(p.d < 0 && p.d > -1.75)
  }
})

test('a stale wrinkle guard tracks the new nearest site when the cloth has slid before welding', () => {
  const point = (x: number, y: number) => new Vector3(x, y, 0.5)
  const body = new Surface(
    [new Vector3(-12, -12, 0), new Vector3(24, -12, 0), new Vector3(-12, 24, 0)],
    Uint16Array.of(0, 1, 2),
  )
  const rest = new Surface([point(-1, -1), point(1, -1), point(0, 2)], Uint16Array.of(0, 1, 2))
  const start = rest.points.map((v) => v.clone().add(new Vector3(4, 0, 0)))
  const before = pack(start)
  const audit = examine(rest, body)
  audit.close = [{ face: 0, here: new Vector3(4, 0, 2), normal: new Vector3(0, 0, -1) }]
  // A 4 mm slide along a planar sheet. Bisecting the new contact
  // with the *original* site would pull the patch backwards.
  const stale: Contacts = start.map(() => [])
  assert.equal(addSupports(stale, rest, rest, body, audit, new Map()), 3)
  assert.ok(stale[0][0].n.x < -0.8)
  const planes: Contacts = start.map(() => [])
  assert.equal(addSupports(planes, rest, rest, body, audit, new Map(), undefined, start), 3)
  assert.deepEqual(pack(start), before)
  for (const [guard] of planes) {
    assert.ok(guard.n.distanceTo(new Vector3(0, 0, -1)) < 1e-12)
    assert.ok(Math.abs(guard.d + 0.3) < 1e-12)
  }
  // No slide, exactly the same opposing-feature constraint as before.
  const same: Contacts = start.map(() => [])
  addSupports(same, rest, rest, body, audit, new Map(), undefined, rest.points)
  assert.deepEqual(same, stale)
})

test('a contact update postpones a fold at its seam but never at an unrelated seam', () => {
  const normal = new Vector3(0, 0, 1)
  const point = (x: number, y: number) => new Vector3(x, y, 0.25)
  const body = new Surface(
    [new Vector3(-2, -2, 0), new Vector3(24, -2, 0), new Vector3(-2, 24, 0)],
    Uint16Array.of(0, 1, 2),
  )
  // Faces 0 and 1 have duplicate positions on an open seam. They share
  // indices on the sewn reference only. Face 2 is a different patch.
  const rest = new Surface(
    [point(0, 0), point(1, 0), point(0, 1), point(1, 1), point(7, 7), point(8, 7), point(7, 8)],
    Uint16Array.of(0, 1, 2, 2, 1, 3, 4, 5, 6),
  )
  const open = new Surface(
    Array.from(rest.indices, (id) => rest.points[id].clone()),
    Uint16Array.from({ length: 9 }, (_, i) => i),
  )
  const audit = examine(open, body)
  audit.close = [
    {
      face: 0,
      here: new Vector3(1 / 3, 1 / 3, 4),
      normal: normal.clone().negate(),
    },
  ]
  audit.reversed = [
    { face: 1, normal },
    { face: 2, normal },
  ]
  const supports: Contacts = open.points.map(() => [])
  const extra = new Map<number, Vector3>()
  assert.equal(addSupports(supports, rest, open, body, audit, extra), 4)
  assert.equal(supports.flat().length, 3)
  assert.deepEqual([...extra.keys()], [2])
  // The same body planes are already present on the next pass. Resume
  // the deferred orientation correction without pinning the other lip.
  audit.reversed = [{ face: 1, normal }]
  assert.equal(addSupports(supports, rest, open, body, audit, extra), 1)
  assert.deepEqual([...extra.keys()], [2, 1])
  assert.equal(supports.flat().length, 3)
})

test('concave registration can turn inside the contact cone before it is remeasured', () => {
  const n = new Vector3(0, 0, 1)
  const a = new Triangle(new Vector3(), new Vector3(1, 0, 0), new Vector3(0.5, -0.085, 0.72))
  const before = a.clone()
  const contacts = [[n], [n], [new Vector3(0, -1, 0)]]
  const planes = orientationPlanes(a, a, n, contacts)
  assert.ok(planes.length > 0)
  const x = [a.a, a.b, a.c].map((v) => v.clone())
  for (const q of planes) {
    assert.ok(q.n.dot(contacts[q.corner][0]) >= -1e-6)
    x[q.corner].addScaledVector(q.n, q.d)
  }
  assert.ok(new Triangle(x[0], x[1], x[2]).getNormal(new Vector3()).dot(n) > 0)
  assert.deepEqual(a, before)
})

test('edge-on faces can recover a positive projected area without pinning valid faces', () => {
  const n = new Vector3(0, 0, 1)
  const rest = new Triangle(new Vector3(), new Vector3(2, 0, 0), new Vector3(0, 1, 0))
  const turn = new Triangle(new Vector3(), new Vector3(2, 0, 0), new Vector3(0, -0.01, 1))
  const before = turn.clone()
  assert.deepEqual(orientationPlanes(rest, rest, n), [])
  const planes = orientationPlanes(turn, rest, n)
  assert.ok(planes.length)
  assert.deepEqual(turn, before)
  const start = [rest.a, rest.b, rest.c]
  const points = [turn.a, turn.b, turn.c]
  for (const { n, d, corner: k } of planes) {
    assert.ok(d <= 0)
    const correction = d - n.dot(points[k].clone().sub(start[k]))
    assert.ok(correction > 0)
    points[k].addScaledVector(n, correction)
  }
  assert.ok(turn.getNormal(new Vector3()).dot(n) > before.getNormal(new Vector3()).dot(n))
})

test('screen flags invalid values, excess strain, unconverged motion and contact independently', () => {
  const clean = {
    peak: 0.38,
    movement99: 0.01,
    movementMax: 0.04,
    planeError: 0,
    travelMax: 4,
    overCount: 0,
    self: 0,
    body: 0,
    reversed: 0,
    referenceFlips: 0,
  } as StageMetrics
  assert.deepEqual(stageFailures(clean), [])
  for (const patch of [
    { overCount: 1 },
    { peak: 0.501 },
    { nodeFlips: 1 },
    { centreFlips: 1 },
    { peak: NaN },
    { movement99: 0.101 },
    { movementMax: 0.101 },
    { planeError: 0.00101 },
    { travelMax: 15 },
    { self: 1 },
    { body: 1 },
    { referenceFlips: 1 },
    { reversed: 1 },
  ])
    assert.ok(stageFailures({ ...clean, ...patch }).length)
})

test('can abort a trial before submitting GPU work', async () => {
  const signal = AbortSignal.abort()
  await assert.rejects(sew(b, p, 'balanced', 'CL02', signal), {
    name: 'AbortError',
  })
})

test('a wholly nested piece is rejected even without crossing any boundary', () => {
  const nested = structuredClone(b)
  const paper = fit.paper.slice()
  const small = b.panels.indexOf('D-L'),
    main = b.panels.indexOf('M')
  assert.ok(small >= 0 && main >= 0)
  const f = b.panel.indexOf(main)
  const centre = [0, 1].map((k) =>
    [0, 1, 2].reduce((s, j) => s + paper[2 * b.triangles[f * 3 + j] + k] / 3, 0),
  )
  const ids = new Set(b.triangles.filter((_, j) => b.panel[Math.floor(j / 3)] === small))
  for (const v of ids)
    for (const k of [0, 1]) paper[2 * v + k] = centre[k] + paper[2 * v + k] * 1e-6
  assert.deepEqual(inspectRims(nested, paper), { self: 0, between: 1 })
})

test('pin interpolation follows sewn arclength and addresses the two correct material intervals', () => {
  const open = assemble(b, fit.paper, fit.reference.points, fit.normals, 'CL02')
  const loose = pack(open.initial)
  const result = {
    points: pack(fit.reference.points),
    loose,
    block: b,
    paper: fit.paper,
  }
  for (const [i, { points: q }] of b.seams.entries()) {
    let cumulative = 0
    const at = (j: number) => new Vector3().fromArray(result.points, b.weld[q[j]] * 4)
    const total = probe(result, i, 1)!.at
    for (let j = 2; j < q.length; j += 2) {
      const a = at(j - 2),
        c = at(j),
        len = a.distanceTo(c)
      const check = probe(result, i, (cumulative + len * 0.3) / total)!
      assert.equal(check.interval, j / 2)
      assert.ok(Math.abs(check.t - 0.3) < 1e-7)
      assert.ok(
        a.lerp(c, 0.3).multiplyScalar(0.1).distanceTo(new Vector3().fromArray(check.closedCm)) <
          1e-7,
      )
      for (const k of [0, 1])
        for (const h of [0, 1]) {
          const left = fit.paper[q[j - 2 + k] * 2 + h],
            right = fit.paper[q[j + k] * 2 + h]
          assert.ok(Math.abs(check.paper[k][h] - (0.7 * left + 0.3 * right)) < 1e-7)
        }
      cumulative += len
    }
    assert.ok(Math.abs(cumulative - total) < 1e-8)
  }
  assert.equal(probe(result, -1, 1), undefined)
  assert.equal(probe(result, 0, NaN), undefined)
})

test('local gauge finds exact extrema across a seam, regardless of origin or direction', () => {
  for (const [x, p] of [
    [
      [4, 60, 6],
      [2, 60, 3],
    ],
    [
      [6, 4, 60],
      [3, 2, 60],
    ],
    [
      [6, 60, 4],
      [3, 60, 2],
    ],
  ]) {
    assert.deepEqual(localRange(x, p, 10), { min: 0, max: 1 })
    assert.deepEqual(localRange(x, p, 60), { min: 0, max: 60 / 55 - 1 })
  }
  assert.throws(() => localRange([4, 60, 6], [2, 60, 3], 80))
  assert.throws(() => localRange([4, 60, 6], [2, 0, 3], 10))
  assert.throws(() => localRange([4, 60, 6], [2, 3], 10))
})

test('each initial mean lies between the moving gauge extrema', () => {
  const rings = sections(b, p, fit.reference.points, fit.standard, fit.paper, fit.raw)
  assert.equal(rings.length, 6)
  for (const ring of rings) {
    const { mm30, mm60 } = ring.gauges()
    assert.ok(mm30.min <= mm60.min + 1e-10 && mm60.min <= ring.extension + 1e-10)
    assert.ok(mm30.max >= mm60.max - 1e-10 && mm60.max >= ring.extension - 1e-10)
  }
})

test('the tape follows the solved contour and never cuts across a paper seam', () => {
  const rings = sections(b, p, fit.reference.points, fit.standard, fit.paper, fit.raw)
  for (const r of rings)
    for (const width of [30, 60] as const) {
      const tape = sectionGauge(b, fit.reference.points, fit.paper, r.level, width)
      const range = width === 30 ? r.gauges().mm30 : r.gauges().mm60
      assert.ok(Math.abs(tape.total - r.worn) < 1e-6)
      assert.ok(Math.abs(tape.sample(tape.low).extension - range.min) < 1e-8)
      assert.ok(Math.abs(tape.sample(tape.high).extension - range.max) < 1e-8)
      for (let i = -4; i <= 50; i++) {
        const d = (tape.total * i) / 48
        const mark = tape.sample(d)
        assert.ok(Math.abs(mark.xyz.y - r.level) < 1e-6)
        assert.ok(mark.extension >= range.min - 1e-8 && mark.extension <= range.max + 1e-8)
        assert.ok(mark.xyz.distanceTo(tape.point(d + tape.total).xyz) < 1e-7)
        const verts = Array.from(b.triangles.slice(3 * mark.face, 3 * mark.face + 3))
        const sites = verts.map((v) => fit.reference.points[b.weld[v]])
        const w = new Triangle(sites[0], sites[1], sites[2]).getBarycoord(mark.xyz, new Vector3())
        assert.ok(w && Math.min(...w.toArray()) > -1e-6)
        for (const j of [0, 1]) {
          const expected: number = verts.reduce(
            (sum, v, c) => sum + w.getComponent(c) * fit.paper[2 * v + j],
            0,
          )
          assert.ok(Math.abs(expected - mark.paper[j]) < 1e-6)
        }
      }
      assert.throws(() => tape.sample(NaN))
    }
})

test('section seam buttons recover the identical spatial crossing through both lips', () => {
  const points = pack(fit.reference.points)
  const y = fit.reference.points.map((x, i) => x.clone().fromArray(points, 4 * i))
  const loose = pack(Array.from(b.weld, (i) => y[i]))
  const result = { points, loose, block: b, paper: fit.paper }
  const rows = [
    ...sections(b, p, y, fit.standard, fit.paper, fit.raw),
    ...extremitySections(b, fit.body, y, fit.paper),
  ]
  assert.equal(rows.length, 25)
  for (const row of rows) {
    const plane = 'plane' in row ? row.plane : undefined
    const tape = sectionGauge(b, y, fit.paper, row.level, 30, plane)
    assert.ok(tape.crossings.length > 0, row.key)
    for (const cross of tape.crossings) {
      const pin = probe(result, cross.run, cross.fraction)!
      assert.ok(pin && pin.gap < 1e-9)
      assert.ok(Math.abs(pin.at - cross.mm) < 1e-6)
      const z = new Vector3().fromArray(pin.closedCm).multiplyScalar(10)
      const x = plane ? localFrame(plane)(z) : z
      assert.ok(Math.abs(x.y - row.level) < 1e-6)
      assert.ok(x.distanceTo(cross.xyz) < 1e-6)
      const ids = b.seams[cross.run].points
      for (const s of [0, 1]) {
        const a = ids[pin.interval * 2 - 2 + s],
          d = ids[pin.interval * 2 + s]
        assert.ok(y[b.weld[a]].clone().lerp(y[b.weld[d]], pin.t).distanceTo(z) < 1e-6)
      }
    }
  }
})

test('a common map cannot change the ratio of homothetic tracks', () => {
  const vectors = [
    [11, 1],
    [0, -2],
    [-3, 4],
  ] as const
  const check = scaleConflict([
    { key: 'first', worn: 118, vectors },
    { key: 'second', worn: 105, vectors: vectors.map(([x, y]) => [x * 2, y * 2] as const) },
  ])
  assert.ok(check)
  assert.equal(check.numerator, 'first')
  assert.equal(check.denominator, 'second')
  assert.equal(check.highestProjectionRatio, 0.5)
  assert.ok(Math.abs(check.errorLowerMm - 100 / 3) < 1e-7)
  assert.throws(() => scaleConflict([{ key: 'a', worn: 99, vectors: [[1, NaN]] }]))
})

test('directional bounds allow a known affine rescaling of every section', () => {
  const rings = sections(b, p, fit.reference.points, fit.standard, fit.paper, fit.raw)
  const projected = rings.map(({ key, rawVectors }) => {
    const vectors = rawVectors()
    const worn =
      1.09 *
      vectors.reduce((l, [x, y]) => l + Math.hypot(0.7 * x - 0.51 * y, 0.18 * x + 2.4 * y), 0)
    return { key, vectors, worn }
  })
  assert.equal(scaleConflict(projected), null)
  const original = rings.map(({ key, worn, rawVectors }) => ({ key, worn, vectors: rawVectors() }))
  const bound = scaleConflict(original)
  assert.ok(bound && bound.errorLowerMm > 1)
  for (let angle = 0; angle < Math.PI; angle += 0.01) {
    const along = (key: string): number =>
      original
        .find((a) => a.key === key)!
        .vectors.reduce((l, [x, y]) => l + Math.abs(x * Math.cos(angle) + y * Math.sin(angle)), 0)
    assert.ok(
      along(bound.numerator) <= bound.highestProjectionRatio * along(bound.denominator) + 1e-9,
    )
  }
})

test('fixed-track width ranges detect incompatible rings and are scale invariant', () => {
  const rings = sections(b, p, fit.reference.points, fit.standard, fit.paper, fit.raw)
  const bounds = widthBounds(120 * fit.scale, rings)
  assert.equal(bounds.overlap, false)
  assert.ok(bounds.lower.min - bounds.upper.max > 30)
  const twice = widthBounds(
    240 * fit.scale,
    rings.map((r) => ({ ...r, raw: r.raw * 2 })),
  )
  assert.deepEqual(twice, bounds)
  assert.equal(
    widthBounds(
      160,
      rings.map((r) => ({ ...r, raw: r.worn })),
    ).overlap,
    true,
  )
})

test('grading remeasures the full arc following simultaneous dimension changes', async () => {
  const custom = pattern(await make({ ...defaults, height: 165, chest: 88, waist: 70, hip: 92 }))
  const g = prepare(b, custom, 'balanced')
  const measured = sections(b, custom, g.reference.points, g.standard, g.paper, g.raw)
  for (const r of measured) {
    assert.ok(Math.abs(r.sample(g.paper) - r.target) < 1, r.key)
    assert.ok(Math.abs(r.sample(g.raw) - r.raw) < 1e-7, r.key)
    assert.ok(Math.abs(r.sample(g.standard) - r.base) < 1e-7, r.key)
  }
  assert.deepEqual(inspectRims(b, g.paper), { self: 0, between: 0 })
  const all = g.gradeRings(g.paper)
  assert.equal(all.length, 25)
  for (const row of all) {
    assert.ok(Math.abs(row.sample(g.paper) - row.target) < 1)
    assert.ok(Math.abs(row.sample(g.standard) - row.base) < 1e-7)
  }
  // Simulate a second fit correction. A repeat must preserve this exact
  // rest metric, even for a body that would normally trigger regrading.
  const frozen = g.paper.slice()
  frozen[0] += 0.001
  const repeat = prepare(b, custom, 'balanced', frozen)
  assert.ok(repeat.adjusted)
  assert.deepEqual(repeat.paper, frozen)
  assert.notEqual(repeat.paper, frozen)
  assert.deepEqual(repeat.reference.points, g.reference.points)
  const bands = repeat.gradeBands(frozen)
  assert.equal(bands.length, 19)
  assert.deepEqual(bands, g.gradeBands(frozen))
  for (const [i, x] of bands.entries()) {
    assert.equal(x.target, all[i].target)
    assert.equal(x.relaxed, all[i].sample(frozen))
    assert.equal(x.target, (x.original * x.worn) / x.originalWorn)
  }
  const wrong = Float64Array.from(frozen, (x) => x * 1.07)
  assert.ok(repeat.gradeBands(wrong).every((x) => Math.abs(x.relaxed - x.target) > 1))
})

test('large grade cannot let opposite dart rims pass through each other', async () => {
  const body = pattern(await make({ ...defaults, height: 188, chest: 110, waist: 96, hip: 109 }))
  const g = prepare(b, body, 'balanced')
  assert.deepEqual(inspectRims(b, g.paper), { self: 0, between: 0 })
  const base = extremitySections(b, fit.body, fit.reference.points, fit.standard)
  const graded = extremitySections(b, g.body, g.reference.points, g.paper)
  for (const [i, row] of graded.entries()) {
    assert.ok(Math.abs(row.extension - base[i].extension) < 0.005, row.key + row.side)
  }
})

test('contact-only repeats reject malformed paper and nonphysical stiffness', async () => {
  const bad = fit.paper.slice()
  bad[42] = NaN
  assert.throws(() => prepare(b, p, 'balanced', bad), /复核纸样无效/)
  assert.throws(() => prepare(b, p, 'balanced', fit.paper.slice(1)), /复核纸样无效/)
  for (const support of [
    { line: 0, backing: 1.5 },
    { line: 180, backing: -0.1 },
    { line: Infinity, backing: 0 },
  ]) {
    const trial = sew(
      b,
      p,
      'balanced',
      'CL02',
      new AbortController().signal,
      undefined,
      1024,
      support,
    )
    await assert.rejects(trial, /试缝参数无效/)
  }
})

test('a selected rear seam turns the view towards the visible side', () => {
  const xyz = new Float32Array([-1, -1, 0, 0, 1, -1, 0, 0, 0, 1, 0, 0])
  const line = new Float32Array([-0.1, 0, -0.001, 0.1, 0, -0.001])
  const camera = seamView(xyz, new Uint16Array([0, 1, 2]), line)
  assert.ok(Math.cos(camera.yaw) < 0 && camera.score > 0)
})

test('trial GLB shares its weld vertices across all panels and preserves seam ids', async () => {
  const { validateBytes } = createRequire(import.meta.url)('gltf-validator')
  const buffer = trialGLB({
    block: b,
    points: pack(fit.reference.points),
    report: {
      template: b.id,
      fabric: 'CL02',
      mode: 'balanced',
      backingKPaPerMm: 0,
      lineNPerMPerMm: 180,
      bendingRigidityMicroNm,
      fixedPaper: true,
      digitalPass: false,
      bandPass: false,
      routes: inspectRoutes(b, fit.body.points, fit.reference.points),
      tightAnkles: [],
      adjustment: undefined,
    },
  })
  const info = await validateBytes(new Uint8Array(buffer))
  assert.equal(info.issues.numErrors, 0)
  const n = new DataView(buffer).getUint32(12, true)
  const doc = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 20, n)))
  assert.equal(doc.extras.productionReady, false)
  assert.equal(doc.extras.format, 'ZF-SEWN-4')
  assert.equal(doc.extras.routePass, true)
  assert.ok(
    doc.extras.seams.every(
      (s: { key: string; route: { key: string; passed: boolean } }) =>
        s.route.passed && s.route.key === s.key,
    ),
  )
  assert.equal(doc.extras.bandPass, false)
  assert.deepEqual(doc.extras.tightAnkles, [])
  assert.equal(doc.extras.fixedPaper, true)
  assert.equal(doc.extras.backingKPaPerMm, 0)
  assert.equal(doc.extras.lineNPerMPerMm, 180)
  assert.equal(doc.extras.bendingRigidityMicroNm, bendingRigidityMicroNm)
  assert.equal(doc.meshes[0].primitives.length, 11)
  assert.equal(doc.accessors[0].count, b.sewnNodes)
  assert.equal(doc.extras.seams.length, b.seams.length)
  assert.equal(doc.accessors[0].max[1] < 2, true)
})

test('paper derivative matches membrane energy for tension, compression, shear and area barrier', () => {
  const normal = new Vector3(0.21, 0.023, 0.91).normalize()
  function energy(F: Float64Array, fabric: Fabric) {
    const u = new Vector3().fromArray(F),
      v = new Vector3().fromArray(F, 3)
    const [kx, ky] = fabrics[fabric]
    const fibre = (d: Vector3, k: number) => {
      const x = d.length() - 1
      return 0.5 * k * x * x * (x >= 0 ? 1 : 0.035)
    }
    const bias = (sign: number) =>
      fibre(
        u.clone().addScaledVector(v, sign).multiplyScalar(Math.SQRT1_2),
        0.08 * Math.min(kx, ky),
      )
    const det = v.clone().cross(u).dot(normal)
    return (
      fibre(u, kx) +
      fibre(v, ky) +
      bias(-1) +
      bias(1) +
      0.5 * ((25 * ky) / 290) * u.dot(v) ** 2 +
      375 * Math.min(0, det - 0.28) ** 2
    )
  }
  for (const fabric of ['CL02', 'CL03'] as const)
    for (const q of [
      [1.21, 0.08, 0.05, -0.03, -1.15, 0.1],
      [0.75, 0.36, 0.03, 0.08, -0.83, 0.12],
      [0.29, 0.09, -0.02, 0.02, -0.19, 0.03],
      [1.2, 0.2, -0.03, 0.35, 0.91, 0.08],
    ]) {
      const F = Float64Array.from(q),
        { P, H } = tangent(F, normal, fabric)
      for (let i = 0; i < 6; i++) {
        const h = 1e-6,
          a = F.slice(),
          b = F.slice()
        a[i] -= h
        b[i] += h
        assert.ok(Math.abs(P[i] - (energy(b, fabric) - energy(a, fabric)) / (2 * h)) < 1e-5)
        for (let j = 0; j < 6; j++) assert.ok(Math.abs(H[i * 6 + j] - H[j * 6 + i]) < 1e-9)
      }
      for (let i = 0; i < 12; i++) {
        const d = F.map((_, k) => Math.cos((k + 1) * (i + 0.25)))
        const curvature = H.reduce((s, h, k) => s + h * d[k % 6] * d[Math.floor(k / 6)], 0)
        assert.ok(curvature > 0)
      }
    }
})
test('zero displacement produces no dart load, but the inverse step also tests material strain', () => {
  const q = fit.reference.points
  // Holding the spatial positions fixed does not imply a stress-free
  // pattern. Put the same chart on both sides of the design threshold.
  const m = metric(basis(fit.paper, b.triangles), b.sewn, q)
  let largest = 0
  for (let i = 0; i < m.length; i += 3)
    largest = Math.max(largest, principalRatio(m[i], m[i + 1], m[i + 2]))
  const chart = (ratio: number) => fit.paper.map((x) => x * (largest / ratio))
  const enough = chart(1 + screens.planningMax - 0.01)
  const change = paperCorrection(b, enough, q, fit.normals, q, 'CL02', 0)
  assert.ok(change.every((v) => v === 0))
  dartCorrection(b, fit.standard, fit.paper, q, q)(fit.paper, change)
  assert.ok(change.every((v) => v === 0))
  const short = chart(1 + screens.planningMax + 0.01)
  const correction = paperCorrection(b, short, q, fit.normals, q, 'CL02', 0)
  assert.ok(correction.every(Number.isFinite))
  assert.ok(correction.some((v) => Math.abs(v) > 1e-6))
})
test('joint revision rejects absent or non-finite custom contacts before any GPU work', async () => {
  const signal = new AbortController().signal
  const call = (target: typeof p, closed: Float32Array) =>
    revise(b, target, 'CL02', { paper: fit.paper, closed }, signal, () => {})
  const xyz = pack(fit.reference.points)
  await assert.rejects(call(p, xyz), /缺少对应/)
  const alt = pattern(await make({ ...defaults, chest: 104 }))
  await assert.rejects(call(alt, xyz.slice(1)), /缺少对应/)
  xyz[9] = NaN
  await assert.rejects(call(alt, xyz), /缺少对应/)
})

test('selected seams project to the closest actual GNM face with recoverable barycentrics', () => {
  const project = mandrelProbe(p)
  for (const arc of b.seams) {
    const ids = arc.points
    for (let i = 0; i < ids.length - 2; i += 2) {
      const u = fit.reference.points[b.weld[ids[i]]],
        v = fit.reference.points[b.weld[ids[i + 2]]]
      const needle = u.clone().lerp(v, 0.387)
      const h = project(needle.toArray())
      const verify = fit.body.nearest(needle)
      assert.ok(Math.abs(verify.distance - h.distanceMm) < 1e-7)
      assert.equal(h.zone, p.zones[h.face])
      const x = new Vector3()
      for (let a = 0; a < 3; a++) {
        assert.ok(h.bary[a] >= -1e-8)
        x.addScaledVector(fit.body.points[p.triangles[3 * h.face + a]], h.bary[a])
      }
      assert.ok(x.distanceTo(new Vector3().fromArray(h.pointMm)) < 1e-7)
      assert.ok(Math.abs(x.distanceTo(needle) - h.distanceMm) < 1e-7)
    }
  }
})
