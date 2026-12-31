// Package two independently verified standing exports as a lossless,
// content-addressed browser replay. Requires the same template and mandrel.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import assert from 'node:assert/strict'
import { gzipSync } from 'node:zlib'
import { createTemplate } from '../../src/engine/mesh.ts'
import { defaults } from '../../src/engine/measurements.ts'
import { pattern } from '../../src/simulation/pattern.ts'
import { trialFile } from '../../src/simulation/sewn/export.ts'
import { trialFormat, materialSupport } from '../../src/simulation/sewn/criteria.ts'
import { decodeBlock } from '../../src/simulation/sewn/template.ts'
import { decodeTrial, digest, trialKey } from '../../src/simulation/sewn/snapshot.ts'
import { trialGLB } from '../../src/simulation/sewn/glb.ts'

const root = fileURLToPath(new URL('../../public/', import.meta.url))
const [folder, output = join(root, 'examples/sewn'), ...printed] = process.argv.slice(2)
if (!folder) throw Error('Expected a directory with balanced and free trials')
const make = await createTemplate(new Uint8Array(readFileSync(join(root, 'garment.bin'))).buffer)
const p = pattern(await make(defaults))
const block = decodeBlock(readFileSync(join(root, 'cuts/ZF-Atlas-6.zfsew')))
const key = await trialKey(p, block)
function pack(source) {
  const { contact, open, closed, motion, report } = source
  const header = Buffer.from(
    JSON.stringify({
      report,
      constraints: { open: open.constraints, closed: closed.constraints },
      separated: !!open.partedXYZ,
      staged: !!motion,
    }),
  )
  const data = Buffer.alloc(Math.ceil((4 + header.length) / 8) * 8)
  data.writeUInt32LE(header.length)
  header.copy(data, 4)
  const arrays = [
    contact.placedXYZ,
    contact.tangentNormals,
    open.initialXYZ,
    open.xyz,
    open.previousXYZ,
    closed.xyz,
    closed.previousXYZ,
    closed.principalExtensionPerFace,
    closed.normalLoadKPaPerNode,
  ]
  return new Uint8Array(
    gzipSync(
      Buffer.concat([
        data,
        ...[open.partedXYZ, motion]
          .filter(Boolean)
          .map((a) => Buffer.from(Float64Array.from(a).buffer)),
        ...arrays.map((a) => Buffer.from(Float32Array.from(a).buffer)),
      ]),
      { level: 9 },
    ),
  )
}
async function record(prefix, backing, diagnostic = false) {
  const name = diagnostic ? prefix : join(folder, prefix)
  const source = JSON.parse(readFileSync(name + '.trial.json', 'utf8'))
  assert.equal(source.format, trialFormat)
  const mode = source.report.mode
  if (diagnostic) {
    assert.equal(typeof mode, 'number')
    const audit = JSON.parse(readFileSync(name + '.verify.json', 'utf8'))
    assert.ok(audit.blockMatched && audit.glbMaxDeltaMm < 0.001)
    assert.equal(audit.digitalPass, source.report.digitalPass)
    assert.ok(Math.abs(audit.maxGapMm - source.report.seams.gapMax) < 0.001)
  } else {
    assert.equal(mode, 'balanced')
    assert.equal(source.report.digitalPass, true)
  }
  assert.equal(source.report.productionReady, false)
  const bytes = pack(source)
  const clone = decodeTrial(bytes, block, backing, mode)
  const check = trialFile(p, clone)
  // Compare the entire JSON and GLB. No reconstructed samples or
  // measurements may be silently substituted.
  for (const field of Object.keys(source))
    assert.equal(
      JSON.stringify(check[field]) === JSON.stringify(source[field]),
      true,
      'Changed ' + name + '.' + field,
    )
  assert.equal(
    Buffer.from(trialGLB(clone)).equals(readFileSync(name + '.glb')),
    true,
    'Changed mesh',
  )
  const hash = await digest(bytes)
  return { name, bytes, hash, mode }
}
const a = await record('balanced', materialSupport.backing)
const b = await record('free', 0)
mkdirSync(output, { recursive: true })
const files = [a, b]
const widths = {}
assert.equal(printed.length % 2, 0, 'Expected pairs of raw-width prefixes, supported then contact')
for (let i = 0; i < printed.length; i += 2) {
  const c = await record(printed[i], materialSupport.backing, true)
  const d = await record(printed[i + 1], 0, true)
  assert.equal(c.mode, d.mode)
  assert.ok(!widths[c.mode])
  widths[c.mode] = { supported: c.hash, contact: d.hash }
  files.push(c, d)
}
for (const { name, bytes, hash } of files) {
  writeFileSync(join(output, hash + '.zfr'), bytes)
  console.log(name, bytes.length, hash)
}
writeFileSync(
  join(output, 'index.json'),
  JSON.stringify(
    { key, supported: a.hash, contact: b.hash, printed: printed.length ? widths : undefined },
    null,
    2,
  ) + '\n',
)
