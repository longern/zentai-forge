// Dump only the reference mandrel. The map has no dependency on an
// illustration, body entered by a customer, or a solved cloth state.
import { readFileSync, writeFileSync } from 'node:fs'
import { createTemplate } from '../../../src/engine/mesh.ts'

const bin = readFileSync(new URL('../../../public/garment.bin', import.meta.url))
const make = await createTemplate(Uint8Array.from(bin).buffer)
const { positions, index, weld } = await make({})
for (const [name, data] of Object.entries({ positions, index, weld }))
  writeFileSync(name + '.bin', data)
