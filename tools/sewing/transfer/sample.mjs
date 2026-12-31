// Run the browser's coordinate transfer on a saved trial. check.py supplies
// the sample sites, an optional design and an independent distance check.
import assert from 'node:assert/strict'
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { createTemplate } from '../../../src/engine/mesh.ts'
import { readGarment } from '../../../src/engine/glb.ts'
import { materialSource } from '../../../src/print/ink.ts'
import { bridge } from '../../../src/print/transfer/template.ts'
import { transport, refine } from '../../../src/print/transfer/motion.ts'
import { intersectCharts } from '../../../src/print/transfer/common.ts'
import { closedMarks } from '../../../src/print/transfer/marks.ts'
import { xyz } from '../../../src/simulation/sewn/surface.ts'
import { auditMarks } from './contours.ts'
import { project } from '../../../src/print/transfer/project.ts'
import { printLayout } from '../../../src/print/transfer/layout.ts'
import { printedFingers } from '../../../src/print/proof.ts'
import { decodeBlock } from '../../../src/simulation/sewn/template.ts'
import { cutLayout } from '../../../src/simulation/sewn/allowance.ts'
import { trialFormat } from '../../../src/simulation/sewn/criteria.ts'

const [folder, blockPath, templatePath, path, artwork] = process.argv.slice(2)
const read = (filename) => new Uint8Array(readFileSync(filename))
const make = await createTemplate(
  read(new URL('../../../public/garment.bin', import.meta.url)).buffer,
)
const mesh = await make({})
const block = decodeBlock(read(blockPath))
const original = bridge(read(templatePath), mesh, block)
const trial = JSON.parse(readFileSync(path, 'utf8'))
const { paper, contact, closed, report } = trial
assert.equal(trial.format, trialFormat)
assert.equal(trial.units, 'mm')
assert.equal(report.digitalPass, true, 'Only transfer onto a successful trial')
for (const [actual, expected] of [
  [contact.bodyIndex, original.body.index],
  [closed.index, block.sewn],
  [paper.index, block.triangles],
  [paper.paperToSewn, block.weld],
  [paper.panelPerFace, block.panel],
  [paper.panels, block.panels],
])
  assert.deepEqual(actual, Array.from(expected))
assert.equal(contact.bodyXYZ.length, original.body.nodes.length)
mesh.weld.forEach((v, i) => {
  for (let k = 0; k < 3; k++) mesh.positions[3 * i + k] = contact.bodyXYZ[3 * v + k] / 1000
})
function positions(a) {
  assert.equal(a.length, 3 * block.sewnNodes)
  return Float32Array.from({ length: (4 * a.length) / 3 }, (_, i) =>
    i % 4 === 3 ? 0 : a[Math.floor(i / 4) * 3 + (i % 4)],
  )
}
const fitted = {
  block,
  paper: new Float64Array(paper.xy),
  points: positions(closed.xyz),
  before: positions(contact.placedXYZ),
  report,
}
const plan = cutLayout(block, fitted.paper, report.mmPerPixel, 6)
const { blank, cm } = printLayout(fitted, plan)
const base = transport(original.cloth, blank.initial, blank.settled)
const neutral = refine(original.body, base, blank.settled, mesh)
const design = artwork ? readGarment(read(artwork).buffer, mesh) : undefined
assert.ok(!design?.coverage, 'Incomplete designs are only available in the model preview')
// A single texture on the original UVs returns { image } with no paint.
// Bitmaps share the geometry-only map. Colour contours are fitted only
// for untextured material and vertex colours, as in the print worker.
const source =
  design?.paint && !design.paint.images.length
    ? await materialSource(design.paint)
    : { width: 2400, height: 3200, layers: [] }
const {
  registration,
  panelAt,
  probes,
  charts: { body, cloth },
} = project(mesh, block, blank, source, design?.binding, neutral.body, neutral.cloth, cm)
assert.deepEqual(printedFingers({ panelAt, probes }), Array(10).fill(true))

let contours
if (design?.binding && source.model && !source.model.textures.length) {
  const marks = closedMarks(mesh, design.binding)
  const world = xyz(blank.settled, 1, 4)
  contours = {
    fitted: auditMarks(marks, neutral.body, neutral.cloth, world),
    printed: auditMarks(marks, body, cloth, world),
  }
}

// Verify the *entire* piecewise affine correspondence along every stitch.
// Collect all intervals on each side. Comparing both endpoints of every
// interval suffices for an affine map, including inserted crossing points.
const seams = new Map()
function edge(a, b) {
  return Math.min(a, b) * block.sewnNodes + Math.max(a, b)
}
for (const { points } of block.seams)
  for (let j = 2; j < points.length; j += 2) {
    const key = edge(block.weld[points[j - 2]], block.weld[points[j]])
    assert.equal(key, edge(block.weld[points[j - 1]], block.weld[points[j + 1]]))
    assert.ok(!seams.has(key))
    seams.set(key, new Map())
  }
const samples = JSON.parse(readFileSync(join(folder, 'sites.json'), 'utf8'))
const data = new Float64Array(block.sewn.length * samples.length).fill(NaN)
const T = body.index
function at(f, u, v, k) {
  const j = f * 3
  return (
    (1 - u - v) * contact.bodyXYZ[3 * T[j] + k] +
    u * contact.bodyXYZ[3 * T[j + 1] + k] +
    v * contact.bodyXYZ[3 * T[j + 2] + k]
  )
}
const stats = intersectCharts(body, cloth, (f, g, c, n) => {
  for (let e = 0; e < 3; e++) {
    const i = cloth.index[3 * g + e],
      j = cloth.index[3 * g + ((e + 1) % 3)]
    const sides = seams.get(edge(i, j))
    if (!sides) continue
    const weight = (a, k) => (k ? c[a * 4 + 1 + k] : 1 - c[a * 4 + 2] - c[a * 4 + 3])
    const opp = (e + 2) % 3,
      along = i < j ? (e + 1) % 3 : e
    const xyz = (a) => [0, 1, 2].map((k) => at(f, c[4 * a], c[4 * a + 1], k))
    for (let a = 0; a < n; a++) {
      const b = (a + 1) % n
      if (Math.abs(weight(a, opp)) + Math.abs(weight(b, opp)) > 1e-13) continue
      let start = weight(a, along),
        end = weight(b, along)
      if (Math.abs(end - start) < 1e-14) continue
      if (!sides.has(g)) sides.set(g, [])
      sides.get(g).push(start < end ? [start, end, xyz(a), xyz(b)] : [end, start, xyz(b), xyz(a)])
    }
  }
  const x0 = c[2],
    y0 = c[3]
  for (let i = 8; i < 4 * n; i += 4) {
    const dx = c[i - 2] - x0,
      dy = c[i - 1] - y0,
      ex = c[i + 2] - x0,
      ey = c[i + 3] - y0,
      det = dx * ey - dy * ex
    for (let s = 0; s < samples.length; s++) {
      const x = samples[s][1] - x0,
        y = samples[s][2] - y0
      const u = (x * ey - y * ex) / det,
        v = (dx * y - dy * x) / det
      if (Math.min(u, v, 1 - u - v) < -1e-10) continue
      const p = c[0] * (1 - u - v) + c[i - 4] * u + c[i] * v,
        q = c[1] * (1 - u - v) + c[i - 3] * u + c[i + 1] * v
      for (let k = 0; k < 3; k++) data[3 * (g * samples.length + s) + k] = at(f, p, q, k)
    }
  }
})
assert.deepEqual(stats, {
  faces: registration.faces,
  regions: registration.regions,
  residual: registration.residual,
})
assert.ok(data.every(Number.isFinite), 'Unsampled cloth point')
let segments = 0,
  maxJumpMm = 0
const compare = (x, y) => {
  const length = Math.hypot(...x.map((a, i) => a - y[i]))
  maxJumpMm = Math.max(maxJumpMm, length)
  assert.ok(length < 1e-6, 'Inconsistent stitch addresses')
}
for (const sides of seams.values()) {
  assert.equal(sides.size, 2)
  const [a, b] = Array.from(sides.values(), (path) => path.sort((p, q) => p[0] - q[0]))
  assert.equal(a.length, b.length)
  for (const path of [a, b]) {
    assert.ok(Math.abs(path[0][0]) < 1e-12 && Math.abs(path.at(-1)[1] - 1) < 1e-12)
    for (let j = 1; j < path.length; j++) {
      assert.ok(Math.abs(path[j - 1][1] - path[j][0]) < 1e-12)
      compare(path[j - 1][3], path[j][2])
    }
  }
  for (let j = 0; j < a.length; j++) {
    segments++
    for (let k = 0; k < 2; k++) {
      assert.ok(Math.abs(a[j][k] - b[j][k]) < 1e-12)
      compare(a[j][k + 2], b[j][k + 2])
    }
  }
}
writeFileSync(join(folder, 'samples.bin'), data)
writeFileSync(
  join(folder, 'registration.json'),
  JSON.stringify({
    cm,
    registration,
    contours,
    stitches: seams.size,
    segments,
    maxJumpMm,
  }),
)
