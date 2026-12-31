import { strict as assert } from 'node:assert'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { fitInterruption, fitIssue, placementIssue } from '../src/components/fitIssue.ts'
import { accessiblePage, allowExport, type Page } from '../src/components/flow.ts'
import {
  loadMeasures,
  saveMeasures,
  resumeBody,
  restoreMeasurements,
  storageKey,
  matchingSizes,
  groups,
} from '../src/engine/measurements.ts'
import { createTemplate } from '../src/engine/mesh.ts'
import { pattern } from '../src/simulation/pattern.ts'
import { decodeBlock } from '../src/simulation/sewn/template.ts'
import { decodeTrial } from '../src/simulation/sewn/snapshot.ts'
import { fitId, packFit, restoreFit } from '../src/simulation/sewn/savedFit.ts'

test('size search gives individual measurements priority over a group name', () => {
  const fields = (s: string) => matchingSizes(s).flatMap(([, rows]) => rows)
  assert.deepEqual(fields(' 腰 '), ['waist', 'waistHeight'])
  assert.deepEqual(fields('waistHEIGHT'), ['waistHeight'])
  assert.deepEqual(fields('脚部'), ['foot', 'footWidth', 'ball'])
  assert.deepEqual(fields('腰臀'), groups[1][1])
  assert.deepEqual(fields('不存在'), [])
  assert.deepEqual(matchingSizes('  '), groups)
})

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
    assert(!resumeBody(old, 'updated'))
    saveMeasures(old, true, 'updated')
    assert.deepEqual(loadMeasures(), body)
    assert(resumeBody(old, 'updated'))
    assert(!resumeBody(old))
    assert(!resumeBody(old, 'different'))
    saveMeasures({ ...old, hand: 18 }, false)
    assert(!resumeBody(loadMeasures()))
    saveMeasures({}, false)
    assert.deepEqual(loadMeasures(), {})
    assert(!values.has('zf-measures-v1'))
  }
  const old = { height: 141, inseam: 91, foot: 23 }
  values.set(storageKey, JSON.stringify({ ...old, confirmed: true }))
  assert.deepEqual(loadMeasures(), old)
  const fallback = await restoreMeasurements(loadMeasures(), async (sizes) => ({
    residual: 0,
    sizes,
  }))
  assert.deepEqual(fallback.mesh.sizes, {})
  assert.match(fallback.warning, /内腿长/)
  assert.deepEqual(loadMeasures(), old)
  values.set(storageKey, '{')
  assert.deepEqual(loadMeasures(), {})
  assert(!resumeBody({}))
})
test('a body generation error cannot silently turn saved measurements into an empty confirmed model', async () => {
  const sizes = { height: 180, arm: 59 }
  const working = await restoreMeasurements(sizes, async (m) => ({ sizes: m, residual: 0 }))
  assert.equal(working.warning, '')
  assert.deepEqual(working.mesh.sizes, sizes)
  for (const residual of [2, Infinity, NaN, null]) {
    const draft = await restoreMeasurements(sizes, async (m) => {
      if (m.height && residual === null) throw Error('invalid mesh')
      return { sizes: m, residual: m.height ? residual! : 0 }
    })
    assert(draft.warning)
    assert.deepEqual(draft.mesh.sizes, {})
  }
  assert.deepEqual(sizes, { height: 180, arm: 59 })
  await assert.rejects(
    restoreMeasurements({}, async () => {
      throw Error('broken template')
    }),
  )
})

test('trial interruptions distinguish device support, placement and a transient error', () => {
  const device = fitInterruption(Error('整件试缝需要支持 WebGPU 的设备。'))
  assert.equal(device.action, 'device')
  assert.match(device.message, /浏览器/)
  const conflict = fitInterruption(Error('局部接触约束不相容，无法完成试缝。'))
  assert.equal(conflict.action, 'check')
  assert.match(conflict.message, /无法判断松紧/)
  assert.doesNotMatch(conflict.message, /约束|偏松|偏紧/)
  const failure = fitInterruption(Error('截线方向不确定'))
  assert.equal(failure.action, 'retry')
  assert.doesNotMatch(failure.message, /截线/)
})

test('fit feedback names a size only for measured tightness or slack', () => {
  const file = (path: string) => readFileSync(new URL('../public/' + path, import.meta.url))
  const block = decodeBlock(file('cuts/ZF-Atlas-6.zfsew'))
  const index = JSON.parse(file('examples/sewn/index.json').toString())
  const { report } = decodeTrial(
    new Uint8Array(file('examples/sewn/' + index.contact + '.zfr')),
    block,
    0,
  )
  const waist = report.rings.find((row) => row.key === 'waist')!
  const ankle = report.bands.find((row) => row.key === 'ankle')!
  const wrist = report.bands.find((row) => row.key === 'wrist')!
  const seam = report.seams.runs.find((row) => row.key.startsWith('heel'))!
  const { thresholds } = report
  waist.extension = thresholds.coreMin - 0.01
  assert.deepEqual(fitIssue(report), { key: 'waist', message: '试穿时腰部偏松。' })
  waist.extension = thresholds.coreMin
  ankle.extension = thresholds.bandMax + 0.01
  wrist.extension = thresholds.bandMax + 0.01
  assert.deepEqual(fitIssue(report), { key: 'wrist', message: '试穿时腕部偏紧。' })
  wrist.extension = thresholds.bandMax
  seam.gapMax = thresholds.gapMaxMm + 1
  assert.equal(fitIssue(report).key, undefined)
  assert.match(fitIssue(report).message, /脚后跟.*合拢/)
  report.closed.travelMax = thresholds.travelMaxMm
  assert.match(fitIssue(report).message, /滑动/)
  report.closed.body = 1
  assert.match(fitIssue(report).message, /包住身体/)
  assert.equal(placementIssue(report), undefined)
  report.baseline.self = 1
  assert.match(fitIssue(report).message, /套在模型上/)
  report.bodyCross = 1
  assert.match(fitIssue(report).message, /人体模型/)
  assert.equal(fitIssue(report).key, undefined)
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
