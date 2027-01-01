import { mask } from './coverage.ts'
export { mask } from './coverage.ts'
import { Unzip, UnzipInflate } from 'fflate'
import {
  checkPack,
  maxImage,
  validateSize,
  type Source,
  type Layer,
  type Layout,
  type Rect,
} from './plan.ts'
import { signature, decode, type Bytes } from './png.ts'
import regions from '../engine/regions.json' with { type: 'json' }

// Never inflate a whole pack synchronously. Only accept the known 11 files
// and fixed pixel placements from our own atlas.
async function unpack(input: Blob, layout?: Layout) {
  const files = new Map<string, Blob>(),
    names = new Set(['layout.json', ...Object.keys(regions).map((k) => k + '.png')])
  let total = 0
  const zip = new Unzip((entry) => {
    if (!names.delete(entry.name)) throw Error('分区包应只含 layout.json 和原名的 11 张 PNG。')
    const parts: Blob[] = []
    let size = 0
    entry.ondata = (e, data, done) => {
      if (e) throw e
      size += data.length
      total += data.length
      if (total > maxImage || (entry.name === 'layout.json' && size > 65536))
        throw Error('分区包内容过大。')
      if (data.length) parts.push(new Blob([data as Bytes]))
      if (done) files.set(entry.name, new Blob(parts, { type: 'image/png' }))
    }
    entry.start()
  })
  zip.register(UnzipInflate)
  const reader = input.stream().getReader()
  try {
    while (true) {
      const r = await reader.read()
      if (r.done) break
      for (let i = 0; i < r.value.length; i += 32768) zip.push(r.value.subarray(i, i + 32768))
    }
    zip.push(new Uint8Array(), true)
  } finally {
    await reader.cancel()
  }
  if (files.size !== 12) throw Error('分区包缺少 layout.json 或分区 PNG。')
  const meta = JSON.parse(await files.get('layout.json')!.text())
  const rects = checkPack(meta, layout)
  const layers = await Promise.all(
    Object.entries(rects).map(async ([key, r]) => ({
      ...(await layer(files.get(key + '.png')!, key, r)),
      path: layout?.[key],
    })),
  )
  return { layers, width: meta.width as number, height: meta.height as number }
}

// Native JPEG/WebP decoders allocate the complete frame. Read its size
// first so that compressed, very large images never reach createImageBitmap.
async function nativeSize(blob: Blob, head: Bytes) {
  const v = new DataView(head.buffer)
  if (
    head.length >= 30 &&
    String.fromCharCode(...head.slice(0, 4)) === 'RIFF' &&
    String.fromCharCode(...head.slice(8, 12)) === 'WEBP'
  ) {
    const kind = String.fromCharCode(...head.slice(12, 16))
    if (kind === 'VP8X')
      return {
        width: (v.getUint32(24, true) & 0xffffff) + 1,
        height: (v.getUint32(26, true) >>> 8) + 1,
      }
    if (kind === 'VP8L') {
      const n = v.getUint32(21, true)
      return { width: (n & 16383) + 1, height: ((n >>> 14) & 16383) + 1 }
    }
    if (kind === 'VP8 ')
      return { width: v.getUint16(26, true) & 16383, height: v.getUint16(28, true) & 16383 }
  }
  if (head[0] === 255 && head[1] === 216) {
    const bytes = new Uint8Array(await blob.slice(0, 1024 * 1024).arrayBuffer())
    const jpeg = new DataView(bytes.buffer)
    let offset = 2
    while (offset + 9 < bytes.length && bytes[offset] === 255) {
      while (bytes[offset] === 255) offset++
      if (offset + 8 > bytes.length) break
      const marker = bytes[offset++]
      if (marker === 0xda || marker === 0xd9) break
      if (marker >= 0xc0 && marker <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(marker))
        return { width: jpeg.getUint16(offset + 5), height: jpeg.getUint16(offset + 3) }
      const size = jpeg.getUint16(offset)
      if (size < 2) break
      offset += size
    }
  }
  throw Error('贴图格式无法读取，请使用 PNG、JPEG 或 WebP。')
}
const nativeLimit = 17000000
const largeImageError = '超过 1700 万像素请改用非交错的 8 位 RGB 或 RGBA PNG。'

// A material texture has its own pixel grid. Only raw atlas/ZIP uploads
// live in the 3:4 coordinate system of the template.
export async function materialLayer(blob: Blob) {
  if ((await blob.slice(37, 41).text()) === 'zfSP')
    throw Error('这是已排版的印花。请使用设计模型或原始贴图，避免重复转印。')
  return layer(blob, undefined, undefined, true)
}
async function layer(blob: Blob, key?: string, rect?: Rect, material = false): Promise<Layer> {
  const head = new Uint8Array(await blob.slice(0, 33).arrayBuffer())
  const limit = material ? 8192 * 8192 : nativeLimit
  const limitError = material
    ? '大于 8192 × 8192 像素的贴图请用非交错 8 位 RGB 或 RGBA PNG。'
    : largeImageError
  const png = signature.every((v, i) => head[i] === v)
  let width: number, height: number, channels: number | undefined
  if (png && head.length === 33) {
    const v = new DataView(head.buffer)
    width = v.getUint32(16)
    height = v.getUint32(20)
    if (head[24] === 8 && head[26] === 0 && head[27] === 0 && head[28] === 0)
      channels = head[25] === 2 ? 3 : head[25] === 6 ? 4 : undefined
    if (key && !channels) throw Error(key + ' 请使用非交错的 8 位 RGB 或 RGBA PNG。')
  } else {
    if (key) throw Error(key + ' 分区须为 PNG。')
    // Probe the header only. Native decoders materialise a full frame,
    // so opening a bitmap here would decode the image twice.
    ;({ width, height } = await nativeSize(blob, head))
    if (width * height > limit) throw Error(limitError)
  }
  if (rect) {
    if (rect.width !== width || rect.height !== height)
      throw Error(key + ' 分区像素尺寸与清单不符。')
  } else if (material) {
    if (!width || !height || width > 32768 || height > 32768 || width * height > 18000 * 24000)
      throw Error('GLB 单张贴图最长边不得超过 32768 像素，总像素不得超过 4.32 亿。')
  } else validateSize(width, height)
  if (!channels && width * height > limit) throw Error(limitError)
  return { x: rect?.x ?? 0, y: rect?.y ?? 0, width, height, blob, channels, key }
}
export async function inspect(input: Blob, pack: boolean, layout?: Layout): Promise<Source> {
  if (pack) return unpack(input, layout)
  if (!layout && (await input.slice(37, 41).text()) === 'zfSP')
    throw Error('这是已排版的印花。请使用设计模型或原始贴图，避免重复转印。')
  const l = await layer(input)
  return { width: l.width, height: l.height, layers: [l] }
}

async function* rows(layer: Layer) {
  const { blob, width, height, channels } = layer
  if (channels) {
    yield* decode(blob, width, height, channels, true)
    return
  }
  const image = await createImageBitmap(blob)
  try {
    if (image.width !== width || image.height !== height)
      throw Error('贴图的旋转信息改变了宽高。请按实际方向另存为 PNG 后重试。')
    const ctx = new OffscreenCanvas(width, 128).getContext('2d', { willReadFrequently: true })!
    for (let y = 0; y < height; y += 128) {
      const h = Math.min(128, height - y)
      ctx.clearRect(0, 0, width, h)
      ctx.drawImage(image, 0, -y)
      const pixels = new Uint8Array(ctx.getImageData(0, 0, width, h).data.buffer)
      for (let j = 0; j < h; j++) yield pixels.subarray(j * width * 4, (j + 1) * width * 4)
    }
  } finally {
    image.close()
  }
}

// Imported templates may carry the UV mask as alpha. Prove it byte for
// byte across all rows before interpreting it as coverage instead of ink.
export function matchesUVMask(source: Source, y: number, height: number, pixels: Uint8Array) {
  const { width } = source
  const coverage = mask(Object.values(regions), { x: 0, y, width, height }, source)
  for (let i = 0; i < width * height; i++) {
    if (pixels[4 * i + 3] !== coverage[i]) return false
  }
  return true
}

// Decode sequentially to keep the working set independent of sheet height.
export async function* bands(source: Source, block: number, only?: string) {
  const inputs = source.layers
    .filter((l) => !only || !l.key || l.key === only)
    .map((l) => ({ l, it: rows(l) }))
  try {
    for (let y = 0; y < source.height; y += block) {
      const height = Math.min(block, source.height - y)
      const pixels = new Uint8Array(source.width * height * 4)
      for (const { l, it } of inputs) {
        const start = Math.max(y, l.y),
          end = Math.min(y + height, l.y + l.height)
        if (start >= end) continue
        const clip = l.key
          ? mask(
              [l.path ?? regions[l.key as keyof typeof regions]],
              { ...l, y: start, height: end - start },
              source,
            )
          : null
        for (let line = start; line < end; line++) {
          const row = await it.next()
          if (row.done) throw Error('贴图缺少像素行。')
          const dest = 4 * (line * source.width - y * source.width + l.x)
          if (!clip) pixels.set(row.value, dest)
          else
            for (let i = 0; i < l.width; i++) {
              const a = Math.min(row.value[4 * i + 3], clip[(line - start) * l.width + i])
              if (!a) continue
              const offset = dest + 4 * i
              for (let k = 0; k < 3; k++) pixels[offset + k] = row.value[4 * i + k]
              pixels[offset + 3] = a
            }
        }
        if (end === l.y + l.height && !(await it.next()).done) throw Error('贴图行数超出预期。')
      }
      // A nonempty source texel stores the unassociated colour of the
      // covered part. Its coverage belongs to the old UV, not to the new
      // pattern. The final cut has its own exact coverage in print space.
      if (source.alpha === 'uv-coverage') {
        for (let i = 3; i < pixels.length; i += 4) if (pixels[i]) pixels[i] = 255
      }
      yield { pixels, y, height }
    }
  } finally {
    for (const { it } of inputs) await it.return(undefined)
  }
}
