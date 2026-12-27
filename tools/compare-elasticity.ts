// Reproduce the experiment with the independent CPU implementation.
// Run under Node 24, or import the simulation modules from the browser
// after fitting the body to run the same calculations on WebGPU.
import { readFileSync } from 'node:fs'
import { defaults } from '../src/engine/measurements.ts'
import { createTemplate } from '../src/engine/mesh.ts'
import { pattern, settings, type Cut } from '../src/simulation/pattern.ts'
import { experiment, report } from '../src/simulation/report.ts'

const binary = readFileSync(new URL('../public/garment.bin', import.meta.url))
const fit = await createTemplate(new Uint8Array(binary).buffer)
const p = pattern(await fit(defaults))
async function run(cut: Cut, reduction: number, steps = 288) {
  return report(p, await experiment(p, reduction, cut, steps), settings)
}
const zoned = await run('zoned', 8)
const equalArea = 100 * (1 - Math.sqrt(zoned.restAreaM2 / p.total))
const results = [
  await run('panels', 5),
  await run('panels', 8),
  await run('panels', 12),
  await run('uniform', 8),
  zoned,
  await run('panels', 8, 576),
  await run('zoned', 8, 576),
  await run('uniform', equalArea),
]
console.log(JSON.stringify(results, null, 2))
