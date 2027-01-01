// A non-garment calibration target, independent of saved trials, UV
// templates and the CPU proof sampler. Measure the actual print shader.
import { pageBuilder } from '../../../src/print/transfer/cache.ts'
import { rasterize } from '../../../src/print/raster.ts'
import type { InkMesh } from '../../../src/print/plan.ts'

const width = 256,
  height = 128,
  scale = 12
const w = width * scale,
  h = height * scale
function target() {
  const context = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true })!
  context.scale(scale, scale)
  context.fillStyle = '#111'
  context.fillRect(0, 0, width, height)
  context.strokeStyle = '#fff'
  for (let i = -30; i < 85; i++) {
    context.beginPath()
    context.moveTo(i * 3, 0)
    context.lineTo(i * 3 + 53, 37)
    context.lineWidth = 0.4 + ((i % 4) + 4) * 0.18
    context.stroke()
  }
  context.fillStyle = '#fff'
  context.font = 'bold 15px sans-serif'
  context.fillText('STUDIO • 0123456789   ABCD', 4, 53)
  context.font = '10px sans-serif'
  context.fillText('VECTOR  /  SURFACE + 11.4mm   0123456789', 10, 65)
  for (let j = 0; j < 12; j++) {
    context.beginPath()
    for (let x = 0; x <= width; x += 0.1) context.lineTo(x, 75 + Math.sin(x * 0.14) * 6 + 1.5 * j)
    context.lineWidth = 0.88
    context.stroke()
  }
  const ramp = context.createLinearGradient(0, 0, 224, 0)
  ramp.addColorStop(0, '#000')
  ramp.addColorStop(0.69, '#f0f0f0')
  ramp.addColorStop(1, '#333')
  context.fillStyle = ramp
  context.fillRect(0, 99, width, 29)
  return new Uint8Array(context.getImageData(0, 0, w, h).data.buffer)
}

async function print(raw: Uint8Array<ArrayBuffer>) {
  const builder = pageBuilder({ width: w, height: h })
  builder.add(0, h, raw)
  const corners = [
    [0, 0],
    [1, 0],
    [0, 1],
    [1, 1],
  ]
  const vertices = Float32Array.from(
    [0, 1, 2, 2, 1, 3].flatMap((k) => {
      const [x, y] = corners[k]
      return [x, y, x, y, 0.013 + 0.896 * x + 0.076 * y, 0.009 + 0.022 * x + 0.961 * y]
    }),
  )
  const ink: InkMesh = {
    vertices,
    groups: [{ start: 0, count: 6 }],
    panels: new Uint8Array([1, 1]),
    textures: [],
    transfer: {
      bitmaps: [{ width: w, height: h, cache: builder.finish(), layers: [] }],
      offsets: new Uint32Array(1),
      parents: new Uint32Array([0, 1]),
      borders: new Float32Array(0),
      pigments: new Float32Array(1),
    },
  }
  const gpu = await rasterize(ink, { width, height })
  try {
    const mask = new Uint8Array(width * height).fill(255)
    const data = await gpu.run({ x: 0, y: 0, width, height }, mask, mask)
    const rect = { x: 19, y: 13, width: 209, height: 99 }
    const crop = await gpu.run(rect, mask, mask)
    for (let i = 0; i < rect.width * rect.height; i++) {
      const j = rect.x + (i % rect.width) + (rect.y + Math.floor(i / rect.width)) * width
      for (let c = 0; c < 4; c++) {
        if (crop[4 * i + c] !== data[4 * j + c]) throw Error('Crop and full-sheet pixels differ')
      }
    }
    return data
  } finally {
    gpu.close()
  }
}

async function measure() {
  const raw = target(),
    data = await print(raw)
  // Reconstruct a much denser, regular quadrature in the prescribed
  // affine UV field. Never use the shader sample locations as the target.
  const steps = 128,
    errors = new Float64Array(width * height)
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      let sum = 0
      for (let j = 0; j < steps; j++) {
        const v = (y + (j + 0.5) / steps) / height
        for (let i = 0; i < steps; i++) {
          const u = (x + (i + 0.5) / steps) / width
          const col = Math.floor(w * (0.013 + 0.896 * u + 0.076 * v))
          const row = Math.floor(h * (0.009 + 0.022 * u + 0.961 * v))
          sum += raw[4 * (row * w + col)]
        }
      }
      const k = y * width + x
      if (data[4 * k + 3] !== 255) throw Error('Coverage lost inside an opaque surface')
      errors[k] = Math.abs(data[4 * k] - sum / (steps * steps))
    }
  function region(first: number, stop: number) {
    const samples = errors.subarray(first * width, stop * width)
    return Math.sqrt(samples.reduce((sum, x) => sum + x * x, 0) / samples.length)
  }
  const rmse = {
    all: region(0, height),
    slanted: region(0, 34),
    text: region(38, 63),
    waves: region(69, 95),
    gradient: region(103, height),
  }
  // Regression limits for this target in 8-bit levels, not a customer
  // acceptance threshold. Check regions separately so that flat pixels
  // cannot hide the loss of a fine line.
  if (!(rmse.all < 8 && rmse.slanted < 12 && rmse.text < 7 && rmse.waves < 9 && rmse.gradient < 1))
    throw Error('Coverage regression ' + JSON.stringify(rmse))
  return { width, height, referenceSamples: steps * steps, rmse }
}

Object.assign(window, { measure })
