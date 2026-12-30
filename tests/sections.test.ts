import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { decodeCut } from '../src/cut/file.ts'
import { defaults } from '../src/engine/measurements.ts'
import { createTemplate } from '../src/engine/mesh.ts'
import { printedSections, sectionWindow, torso } from '../src/simulation/sections.ts'

const load = (path: string) =>
  new Uint8Array(readFileSync(new URL('../public/' + path, import.meta.url)))
test('mapped torso paths stay on individual UV triangles and exclude gaps between panels', async () => {
  const fit = await createTemplate(load('garment.bin').buffer)
  const base = await fit(defaults)
  const larger = await fit({ ...defaults, chest: 104 })
  const file = new Blob([load('cuts/ZF-Atlas-4.zfcut')])
  const flat = printedSections(await decodeCut(file, base))
  assert.deepEqual(
    torso.map((k) => Math.round(flat[k]!.pixels)),
    [564, 525, 550, 585, 655, 724],
  )
  assert.deepEqual(flat.chest?.panels, ['E-L', 'E-R', 'M'])
  assert.deepEqual(flat.abdomen?.panels, ['M'])
  assert.deepEqual(printedSections(await decodeCut(file, larger)), flat)
  assert.ok(larger.values.chest - base.values.chest > 7.9)
  const single = await decodeCut(new Blob([load('cuts/ZF-Sleeve.zfcut')]), base)
  assert.ok(Object.values(printedSections(single)).every((n) => n === null))
})

const standing = { pose: 'standing', bodyCm: 104, minStrain: 0.04, maxStrain: 0.12 }
const breath = { pose: 'inhale', bodyCm: 108, minStrain: 0, maxStrain: 0.16 }
test('both poses bound the same relaxed sewing length', () => {
  const window = sectionWindow([standing, breath])
  assert.ok(window.feasible)
  assert.equal(window.lowCm, 108 / 1.16)
  assert.equal(window.highCm, 100)
  assert.equal(window.tightPose, 'inhale')
  assert.equal(window.loosePose, 'standing')
  assert.ok(96 * 0.92 < window.lowCm)
  assert.ok(104 * 0.92 > window.lowCm && 104 * 0.92 < window.highCm)
})
test('measurement and cutting errors tighten bounds and can rule out a nominal solution', () => {
  const exact = { ...breath, bodyCm: 116, maxStrain: 0.16 }
  assert.ok(sectionWindow([standing, exact]).feasible)
  const rest = { ...standing, bodyCm: 100, minStrain: 0 }
  const max = { ...exact, bodyCm: 125, maxStrain: 0.25 }
  assert.ok(sectionWindow([rest, max]).feasible)
  assert.equal(sectionWindow([rest, { ...max, errorCm: 0.5 }]).feasible, false)
  assert.equal(sectionWindow([rest, max], 0.1).feasible, false)
  assert.equal(sectionWindow([standing, { ...breath, bodyCm: 118 }]).feasible, false)
  const window = sectionWindow(
    [
      { ...standing, errorCm: 0.5 },
      { ...breath, errorCm: 0.5 },
    ],
    0.2,
  )
  assert.equal(window.lowCm, 108.5 / 1.16 + 0.2)
  assert.equal(window.highCm, 103.5 / 1.04 - 0.2)
})
test('an absent or invalid stretch envelope is not a fit result', () => {
  assert.throws(() => sectionWindow([]))
  assert.throws(() => sectionWindow([standing], -1))
  for (const bad of [
    { maxStrain: 0.01 },
    { bodyCm: NaN },
    { errorCm: 104 },
    { errorCm: -1 },
    { minStrain: -0.01 },
  ])
    assert.throws(() => sectionWindow([{ ...standing, ...bad }]))
})
