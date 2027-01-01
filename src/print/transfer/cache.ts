import { deflateSync, inflateSync } from 'fflate'
import type { Size, Source } from '../plan.ts'
import type { Bytes } from '../png.ts'
import { bands } from '../source.ts'

export const side = 128
export const pageSize = 4 * side * side
const sparseLimit = (side * side) / 16
export type PageStore = { file: Blob; offsets: Uint32Array }

// The input is immutable and stays local to the current design. A Blob
// lets browsers share the encoded pages across workers / spill them to disk.
// Keep the directory small, without a Blob or an object per 64 KiB page.
function pack(
  words: Uint32Array<ArrayBuffer>,
  delta: Uint32Array<ArrayBuffer>,
  scratch: Bytes,
): Bytes {
  const first = words[0]
  let i = 1
  while (i < words.length && words[i] === first) i++
  if (i === words.length) return new Uint8Array(words.buffer, 0, 4)
  // Subtract both neighbours (integer arithmetic modulo 2^32). This is
  // lossless even across alpha boundaries and helps with smooth gradients.
  // For flat artwork, a list of changed offsets avoids creating a
  // deflate stream for each tiny page. Keep a small dictionary of
  // repeated differences and short offsets between nonzero entries.
  const sparse = new DataView(scratch.buffer)
  const palette = new Map<number, number>()
  let n = 1,
    count = 0,
    from = 0
  for (let y = 0; y < words.length; y += side) {
    let prev = 0
    for (let j = y; j < y + side; j++) {
      const d = words[j] - (y ? words[j - side] : 0)
      delta[j] = d - prev
      const value = delta[j]
      if (value && ++count <= sparseLimit) {
        const gap = j - from
        scratch[n++] = Math.min(gap, 255)
        if (gap >= 255) {
          sparse.setUint16(n, gap, true)
          n += 2
        }
        from = j + 1
        const slot = palette.get(value)
        scratch[n++] = slot ?? 0
        if (!slot) {
          if (palette.size < 255) palette.set(value, palette.size + 1)
          sparse.setUint32(n, value, true)
          n += 4
        }
      }
      prev = d
    }
  }
  if (count <= sparseLimit) {
    scratch[0] = 1
    return scratch.subarray(0, n)
  }
  const encoded = deflateSync(new Uint8Array(delta.buffer), { level: 1, mem: 4 }) as Bytes
  if (encoded.length + 1 >= pageSize) return new Uint8Array(words.buffer)
  scratch[0] = 0
  scratch.set(encoded, 1)
  return scratch.subarray(0, encoded.length + 1)
}

function unpack(bytes: Bytes): Bytes {
  if (bytes.length === 4) {
    const word = new DataView(bytes.buffer, bytes.byteOffset, 4).getUint32(0, true)
    return new Uint8Array(new Uint32Array(side * side).fill(word).buffer)
  }
  if (bytes.length === pageSize) return bytes
  const data = new Uint8Array(pageSize),
    pixels = new Uint32Array(data.buffer)
  if (bytes[0] === 1) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
    const palette = new Uint32Array(256)
    let j = 1,
      at = 0,
      count = 0
    while (j < bytes.length) {
      let gap = bytes[j++]
      if (gap === 255) {
        gap = view.getUint16(j, true)
        j += 2
      }
      at += gap
      const slot = bytes[j++]
      if (at >= pixels.length || slot > count) throw Error('贴图缓存无效，请重新选择文件。')
      if (slot) pixels[at++] = palette[slot]
      else {
        const value = view.getUint32(j, true)
        j += 4
        pixels[at++] = value
        if (count < 255) palette[++count] = value
      }
    }
  } else if (
    bytes[0] !== 0 ||
    inflateSync(bytes.subarray(1), { out: data }).byteLength !== pageSize
  ) {
    throw Error('贴图缓存不完整，请重新选择文件。')
  }
  for (let y = 0; y < pixels.length; y += side) {
    let prev = 0
    for (let j = y; j < y + side; j++) {
      prev = (prev + pixels[j]) | 0
      pixels[j] = prev + (y ? pixels[j - side] : 0)
    }
  }
  return data
}

export function pageBuilder({ width, height }: Size) {
  const columns = Math.ceil(width / side),
    count = columns * Math.ceil(height / side)
  const offsets = new Uint32Array(count + 1)
  const parts: Blob[] = []
  let chunk = new Uint8Array(2 ** 20),
    next = 0,
    slot = 0,
    filled = 0
  const block = new Uint32Array(side * side),
    delta = new Uint32Array(side * side),
    scratch = new Uint8Array(pageSize)
  function flush() {
    if (filled) parts.push(new Blob([chunk.subarray(0, filled)]))
    filled = 0
  }
  function add(y: number, h: number, pixels: Bytes) {
    if (
      y !== next ||
      y % side ||
      (h % side && y + h !== height) ||
      y + h > height ||
      pixels.length !== width * h * 4
    )
      throw Error('贴图分块顺序无效。')
    const src = new Uint32Array(pixels.buffer, pixels.byteOffset, width * h)
    for (let row = 0; row < h; row += side)
      for (let x = 0; x < width; x += side) {
        const n = Math.min(side, width - x),
          rows = Math.min(side, h - row)
        if (n < side || rows < side) block.fill(0)
        for (let j = 0; j < rows; j++) {
          const offset = (row + j) * width + x
          block.set(src.subarray(offset, offset + n), j * side)
        }
        const bytes = pack(block, delta, scratch)
        if (filled + bytes.length > chunk.length) flush()
        chunk.set(bytes, filled)
        filled += bytes.length
        offsets[slot + 1] = offsets[slot] + bytes.length
        slot++
      }
    next += h
  }
  function finish(): PageStore {
    if (next !== height || slot !== count) throw Error('贴图缺少像素。')
    flush()
    return { file: new Blob(parts), offsets }
  }
  return { add, finish }
}

export function stored(source: Source) {
  return source.cache ?? (source.layers.length === 1 ? source.layers[0].cache : undefined)
}

export async function buildPages(source: Source, progress?: (v: number) => void) {
  const prior = stored(source)
  if (prior) return prior
  const builder = pageBuilder(source)
  for await (const { pixels, y, height } of bands(source, side)) {
    builder.add(y, height, pixels)
    progress?.((y + height) / source.height)
  }
  return builder.finish()
}

// Keep just a small packed working set in JS. Merge neighbouring Blob
// reads in each batch. Large, noisy designs remain random-access.
export function pageReader(store: PageStore, opaque = false, keep = false) {
  const { file, offsets } = store
  let all: Promise<Bytes> | undefined
  return async function load(ids: number[], visit: (id: number, pixels: Bytes) => void) {
    const ordered = ids.slice().sort((a, b) => a - b)
    for (let i = 0; i < ordered.length;) {
      const begin = offsets[ordered[i]]
      let end = offsets[ordered[i] + 1],
        j = i + 1
      while (
        j < ordered.length &&
        offsets[ordered[j] + 1] - begin <= 2 ** 21 &&
        (keep || offsets[ordered[j]] - end <= 16384)
      )
        end = offsets[ordered[j++] + 1]
      const view = keep
        ? await (all ??= file.arrayBuffer().then((b) => new Uint8Array(b)))
        : new Uint8Array(await file.slice(begin, end).arrayBuffer())
      const base = keep ? 0 : begin
      for (; i < j; i++) {
        const id = ordered[i]
        const page = unpack(view.subarray(offsets[id] - base, offsets[id + 1] - base))
        if (opaque) for (let c = 3; c < page.length; c += 4) if (page[c]) page[c] = 255
        visit(id, page)
      }
    }
  }
}

// Counting buckets avoid sorting hundreds of thousands of proof samples.
// Reads the full, lossless material bytes. No rendered or preview data.
export async function samplePages(
  source: Source,
  cache: PageStore,
  uv: Float64Array,
  progress: (v: number) => void,
) {
  const { width, height } = source,
    columns = Math.ceil(width / side)
  const n = uv.length / 2,
    first = new Int32Array(cache.offsets.length - 1).fill(-1)
  const next = new Int32Array(n),
    address = new Uint16Array(n)
  const ids: number[] = []
  for (let i = 0; i < n; i++) {
    const x = Math.floor(uv[i * 2] * width),
      y = Math.floor(uv[i * 2 + 1] * height)
    if (!(x >= 0 && x < width && y >= 0 && y < height)) throw Error('回贴坐标超出贴图。')
    const id = Math.floor(y / side) * columns + Math.floor(x / side)
    if (first[id] < 0) ids.push(id)
    next[i] = first[id]
    first[id] = i
    address[i] = 4 * ((y % side) * side + (x % side))
  }
  const out = new Uint8Array(n * 4)
  const load = pageReader(cache, source.alpha === 'uv-coverage', cache.file.size <= 16 * 2 ** 20)
  let done = 0
  await load(ids, (id, p) => {
    for (let i = first[id]; i >= 0; i = next[i]) {
      const k = address[i]
      for (let c = 0; c < 4; c++) out[4 * i + c] = p[k + c]
    }
    if (++done % 64 === 0) progress(done / ids.length)
  })
  progress(1)
  return out
}
