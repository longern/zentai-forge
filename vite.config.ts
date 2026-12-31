import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { defineConfig } from 'vite'
import preact from '@preact/preset-vite'
import { buildTemplate, type OpeningMap } from './src/engine/mesh.ts'

const server = { port: 23741, strictPort: true, host: '0.0.0.0' }
export default defineConfig(async () => {
  // Build the search tree for the fixed template here. Phones only need
  // the opposing points and weights, never a reference BVH on startup.
  const bytes = new Uint8Array(readFileSync(new URL('./public/garment.bin', import.meta.url)))
  const { probes } = await buildTemplate(bytes.buffer)
  const openings: OpeningMap = {
    template: createHash('sha256').update(bytes).digest('hex'),
    probes,
  }
  return {
    plugins: [preact()],
    define: { __ZF_OPENINGS__: JSON.stringify(openings) },
    server,
    preview: server,
    build: { target: 'es2022' },
  }
})
