import { strict as assert } from 'node:assert'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { accessiblePage, allowExport, type Page } from '../src/components/flow.ts'
import { loadMeasures, saveMeasures, resumeBody, storageKey } from '../src/engine/measurements.ts'
import { createTemplate } from '../src/engine/mesh.ts'
import { pattern } from '../src/simulation/pattern.ts'
import { decodeBlock } from '../src/simulation/sewn/template.ts'
import { decodeTrial } from '../src/simulation/sewn/snapshot.ts'
import { fitId, packFit, restoreFit } from '../src/simulation/sewn/savedFit.ts'

test('history cannot restore a lost upload, design or sewn preview', () => {
  const pages: Page[] = ['body', 'upload', 'pattern', 'review']
  const paths = (...flags: [boolean, boolean, boolean]) =>
    pages.map((p) => accessiblePage(p, ...flags))
  assert.deepEqual(paths(false, false, false), ['body', 'body', 'body', 'body'])
  assert.deepEqual(paths(true, false, false), ['body', 'upload', 'upload', 'upload'])
  assert.deepEqual(paths(true, true, false), ['body', 'upload', 'pattern', 'pattern'])
  assert.deepEqual(paths(true, true, true), pages)
  // The self-contained example may be inspected before confirming a size.
  assert.deepEqual(paths(false, true, true), ['body', 'body', 'pattern', 'review'])
})
test('review must display the verified final job, with no work left', () => {
  for (const page of ['body', 'upload', 'pattern', 'review'] as const)
    for (let mask = 0; mask < 16; mask++)
      assert.equal(
        allowExport(page, !!(mask & 1), !!(mask & 2), !!(mask & 4), !!(mask & 8)),
        page === 'review' && mask === 7,
      )
})
test('old measurements survive upgrade, only an unchanged confirmation resumes', async (t) => {
  const prev = Object.getOwnPropertyDescriptor(globalThis, 'localStorage')
  const values = new Map<string, string>()
  Object.defineProperty(globalThis, 'localStorage', {
    configurable: true,
    value: {
      getItem: (k: string) => values.get(k) ?? null,
      setItem: (k: string, v: string) => values.set(k, v),
      removeItem: (k: string) => values.delete(k),
    },
  })
  t.after(() => {
    if (prev) Object.defineProperty(globalThis, 'localStorage', prev)
    else Reflect.deleteProperty(globalThis, 'localStorage')
  })
  const body = { height: 182, chest: 94.5, hand: 19 }
  for (const key of ['zf-measures-v1', storageKey]) {
    values.clear()
    values.set(key, JSON.stringify({ ...body, other: 1 }))
    const old = loadMeasures()
    assert.deepEqual(old, body)
    assert(!resumeBody(old))
    saveMeasures(old, true)
    assert.deepEqual(loadMeasures(), body)
    assert(resumeBody(loadMeasures()))
    assert(!resumeBody({ ...old, hand: 18 }))
    saveMeasures({ ...old, hand: 18 }, false)
    assert(!resumeBody(loadMeasures()))
    saveMeasures({}, false)
    assert.deepEqual(loadMeasures(), {})
    assert(!values.has('zf-measures-v1'))
  }
  values.set(storageKey, '{')
  assert.deepEqual(loadMeasures(), {})
  assert(!resumeBody({}))
})
test('the local blank is bound to its body, material and both unmodified trial files', async () => {
  const file = (path: string) => readFileSync(new URL('../public/' + path, import.meta.url))
  const block = decodeBlock(file('cuts/ZF-Atlas-6.zfsew'))
  const make = await createTemplate(new Uint8Array(file('garment.bin')).buffer)
  const p = pattern(await make({}))
  const id = await fitId(p, block, 'CL02')
  const slot = { block, fabric: 'CL02' as const, epoch: 0, id }
  assert.notEqual(id, await fitId(p, block, 'CL03'))
  assert.notEqual(id, await fitId(pattern(await make({ height: 185 })), block, 'CL02'))
  const info = JSON.parse(file('examples/sewn/index.json').toString())
  const data = (key: string, support: number) =>
    decodeTrial(new Uint8Array(file('examples/sewn/' + info[key] + '.zfr')), block, support)
  const pair = { supported: data('supported', 1.5), contact: data('contact', 0) }
  const entry = structuredClone(await packFit(id, pair))
  assert(!('block' in entry.contact))
  const result = await restoreFit(entry, slot)
  assert.equal(result?.supported.block, block)
  assert.deepEqual(result?.contact.points, pair.contact.points)
  assert.equal(await restoreFit(entry, { ...slot, id: 'another model' }), undefined)
  assert.equal(await restoreFit(entry, { ...slot, fabric: 'CL03' }), undefined)
  entry.contact.points[0] += 1
  assert.equal(await restoreFit(entry, slot), undefined)
  pair.supported.report.digitalPass = false
  assert.equal(await restoreFit(await packFit(id, pair), slot), undefined)
})
