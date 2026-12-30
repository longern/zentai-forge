// Export exactly the same reference GNM mesh and inset curves as the app.
import { readFileSync, writeFileSync, copyFileSync } from 'node:fs'
import { createTemplate } from '../../src/engine/mesh.ts'
import { defaults } from '../../src/engine/measurements.ts'
import { pattern } from '../../src/simulation/pattern.ts'
import { grade } from '../../src/simulation/grade.ts'
import { traces } from '../../src/cut/traces.ts'
import { samples } from '../../src/simulation/traceNet.ts'

const file = (p) => new URL('../../' + p, import.meta.url)
const make = await createTemplate(new Uint8Array(readFileSync(file('public/garment.bin'))).buffer)
const model = await make(defaults)
const p = pattern(model)
const seed = grade(p, 1.25, 8, 'trace')
const arrays = {
  tri: p.triangles,
  index: model.index,
  flat: seed.flat,
  island: p.island,
  zones: p.zones,
}
for (const [key, data] of Object.entries(arrays)) writeFileSync(key + '.raw', data)
writeFileSync('default.body', p.body)
writeFileSync('default.n', p.normals)
writeFileSync('default.json', JSON.stringify({ values: model.values, guides: model.guides }))
copyFileSync(file('src/engine/fingertips.json'), 'fingertips.json')
const polylines = {}
for (const [key, value] of Object.entries(traces)) {
  if (key.endsWith('-R')) continue
  const part = (polylines[key[0]] = {})
  for (const [type, d] of Object.entries(value)) {
    part[type] = d.split(/ (?=M)/).map((curve) => {
      const path = curve.split(/ (?=[CL])/)
      const out = [samples(path.shift())[0]]
      for (const segment of path)
        out.push(...samples('M' + out.at(-1).join(' ') + ' ' + segment).slice(1))
      return out
    })
  }
}
writeFileSync('polylines.json', JSON.stringify(polylines))
