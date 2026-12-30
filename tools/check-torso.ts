// Diagnostic only. The illustrative strain bands below are not production
// recommendations. Run from the repository root with npm run check:torso.
import { readFileSync } from 'node:fs'
import { decodeCut } from '../src/cut/file.ts'
import { defaults, fields } from '../src/engine/measurements.ts'
import { createTemplate } from '../src/engine/mesh.ts'
import { torso, printedSections, sectionWindow } from '../src/simulation/sections.ts'

const fit = await createTemplate(new Uint8Array(readFileSync('public/garment.bin')).buffer)
const base = await fit(defaults)
const bigger = await fit({ ...defaults, chest: 104 })
const file = new Blob([new Uint8Array(readFileSync('public/cuts/ZF-Atlas-5.zfcut'))])
const cut = await decodeCut(file, base)
const flat = printedSections(cut)
if (torso.some((k) => !flat[k])) throw Error('躯干围度未全部覆盖')
const scale = (base.values.chest * 0.92) / flat.chest!.pixels
const row = (x: number) => +x.toFixed(2)
console.log('假设整张 UV 按默认胸围缩量 8% 定标，负伸长表示余量。长度单位 cm。')
console.table(
  torso.map((k) => {
    const pattern = flat[k]!.pixels * scale
    return {
      部位: fields[k][0],
      涉及裁片: flat[k]!.panels.join(' '),
      图上路径px: row(flat[k]!.pixels),
      假定净长: row(pattern),
      原体型: row(base.values[k]),
      原需伸长率百分比: row(100 * (base.values[k] / pattern - 1)),
      新体型: row(bigger.values[k]),
      新需伸长率百分比: row(100 * (bigger.values[k] / pattern - 1)),
    }
  }),
)
const hipScale = base.values.hip / flat.hip!.pixels
const belly = flat.abdomen!.pixels * hipScale
console.log(
  '按默认臀围无余量定标，腹部路径',
  row(belly),
  'cm，需伸长',
  row(100 * (base.values.abdomen / belly - 1)),
  '%',
)
console.log('假设静态允许伸长 4% 至 12%，吸气允许 0% 至 16%，忽略量体与制作误差。仅演示求交。')
for (const rise of [4, 14]) {
  const result = sectionWindow([
    { pose: '站立', bodyCm: 104, minStrain: 0.04, maxStrain: 0.12 },
    { pose: '吸气', bodyCm: 104 + rise, minStrain: 0, maxStrain: 0.16 },
  ])
  console.log('吸气增量', rise, 'cm', result)
}
