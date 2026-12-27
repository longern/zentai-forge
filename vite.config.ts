import { defineConfig } from 'vite'
import preact from '@preact/preset-vite'
const server = { port: 23741, strictPort: true, host: '0.0.0.0' }
export default defineConfig({
  plugins: [preact()],
  server,
  preview: server,
  build: { target: 'es2022' },
})
