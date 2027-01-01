// 8-bit, non-interlaced RGB/RGBA. Only a scanline and the previous filter
// row are needed, even when the full image exceeds the browser canvas limit.
export type Bytes = Uint8Array<ArrayBuffer>
export const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10])
const table = Uint32Array.from({ length: 256 }, (_, i) => {
  for (let j = 0; j < 8; j++) i = (i >>> 1) ^ (i & 1 ? 0xedb88320 : 0)
  return i
})
function update(crc: number, bytes: Uint8Array) {
  for (let i = 0; i < bytes.length; i++) crc = (crc >>> 8) ^ table[(crc ^ bytes[i]) & 255]
  return crc
}
function chunk(type: string, bytes: Uint8Array = new Uint8Array()) {
  const b = new Uint8Array(12 + bytes.length),
    dv = new DataView(b.buffer)
  dv.setUint32(0, bytes.length)
  b.set(new TextEncoder().encode(type), 4)
  b.set(bytes, 8)
  dv.setUint32(8 + bytes.length, ~update(-1, b.subarray(4, 8 + bytes.length)))
  return b
}
function from(it: AsyncGenerator<Bytes>) {
  return new ReadableStream<Bytes>({
    async pull(controller) {
      const r = await it.next()
      if (r.done) controller.close()
      else controller.enqueue(r.value)
    },
    async cancel() {
      await it.return(undefined)
    },
  })
}
async function* chunks(stream: ReadableStream<Bytes>) {
  const reader = stream.getReader()
  try {
    while (true) {
      const r = await reader.read()
      if (r.done) return
      yield r.value
    }
  } finally {
    await reader.cancel().catch(() => {})
  }
}
export async function* encode(
  width: number,
  height: number,
  ppm: number,
  bands: AsyncIterable<Bytes>,
  material = false,
) {
  yield signature
  const header = new Uint8Array(13),
    hv = new DataView(header.buffer)
  hv.setUint32(0, width)
  hv.setUint32(4, height)
  header.set([8, 6], 8)
  yield chunk('IHDR', header)
  if (material) yield chunk('zfSP', new Uint8Array([1]))
  const phys = new Uint8Array(9),
    pv = new DataView(phys.buffer)
  pv.setUint32(0, ppm)
  pv.setUint32(4, ppm)
  phys[8] = 1
  yield chunk('pHYs', phys)
  async function* scan() {
    const stride = width * 4
    let rows = 0
    for await (const pixels of bands) {
      const n = pixels.length / stride
      if (!Number.isInteger(n)) throw Error('印花数据行不完整。')
      rows += n
      // Sub filter keeps solid fills and smooth gradients compact.
      const out = new Uint8Array((stride + 1) * n)
      for (let r = 0; r < n; r++) {
        const a = r * stride,
          b = r * (stride + 1)
        out[b] = 1
        out.set(pixels.subarray(a, a + 4), b + 1)
        for (let i = 4; i < stride; i++) out[b + 1 + i] = pixels[a + i] - pixels[a + i - 4]
      }
      yield out
    }
    if (rows !== height) throw Error('印花数据高度不符。')
  }
  const stream = from(scan()).pipeThrough(new CompressionStream('deflate'))
  for await (const part of chunks(stream)) yield chunk('IDAT', part)
  yield chunk('IEND')
}

function invalid(): never {
  throw Error('PNG 数据不完整或校验失败，请重新导出。')
}
async function* idat(blob: Blob) {
  const reader = blob.stream().getReader()
  let buf: Bytes = new Uint8Array(),
    offset = 0
  async function take(n: number) {
    const out = new Uint8Array(n)
    let filled = 0
    while (filled < n) {
      if (offset === buf.length) {
        const r = await reader.read()
        if (r.done) invalid()
        buf = r.value
        offset = 0
      }
      const len = Math.min(buf.length - offset, n - filled)
      out.set(buf.subarray(offset, offset + len), filled)
      offset += len
      filled += len
    }
    return out
  }
  try {
    const sig = await take(8)
    if (!signature.every((v, i) => v === sig[i])) invalid()
    let first = true,
      found = false
    for (;;) {
      const head = await take(8),
        type = String.fromCharCode(...head.subarray(4))
      let n = new DataView(head.buffer).getUint32(0),
        crc = update(-1, head.subarray(4))
      if (n > blob.size || first !== (type === 'IHDR') || (first && n !== 13)) invalid()
      first = false
      if (type === 'tRNS' || type === 'acTL') throw Error('请将大图另存为静态 RGBA PNG。')
      if (type === 'IDAT') found = true
      if (type === 'IEND' && (n !== 0 || !found)) invalid()
      while (n > 0) {
        const part = await take(Math.min(n, 65536))
        n -= part.length
        crc = update(crc, part)
        if (type === 'IDAT') yield part
      }
      if (new DataView((await take(4)).buffer).getUint32(0) !== ~crc >>> 0) invalid()
      if (type === 'IEND') break
    }
  } finally {
    await reader.cancel()
  }
}

function paeth(a: number, b: number, c: number) {
  if (b === c || a === b) return a
  if (a === c) return b
  const da = Math.abs(b - c),
    db = Math.abs(a - c),
    dc = Math.abs(a + b - 2 * c)
  return da <= db && da <= dc ? a : db <= dc ? b : c
}
// Band assembly consumes each yielded row immediately. Other consumers
// own their rows and must not see a later scanline written into them.
export async function* decode(
  blob: Blob,
  width: number,
  height: number,
  channels: number,
  transient = false,
) {
  const stream = from(idat(blob)).pipeThrough(new DecompressionStream('deflate'))
  const stride = width * channels + 1
  // Align the RGBA bytes (after the filter byte) for packed, lossless
  // channel arithmetic. A carry must never propagate to the next channel.
  const scratch = channels === 3 && transient ? new Uint8Array(width * 4) : undefined
  const makeRow = () => new Uint8Array(stride + 3).subarray(3)
  let row = makeRow(),
    prev = makeRow(),
    filled = 0,
    count = 0
  for await (const part of chunks(stream)) {
    let pos = 0
    while (pos < part.length) {
      const n = Math.min(stride - filled, part.length - pos)
      row.set(part.subarray(pos, pos + n), filled)
      pos += n
      filled += n
      if (filled < stride) continue
      const f = row[0]
      if (++count > height || f > 4) invalid()
      if (channels === 4 && (f === 1 || f === 2)) {
        const dst = new Uint32Array(row.buffer, 4, width)
        const up = new Uint32Array(prev.buffer, 4, width)
        let left = 0
        for (let i = 0; i < width; i++) {
          const word = dst[i],
            adjacent = f === 1 ? left : up[i]
          const rb = (word & 0x00ff00ff) + (adjacent & 0x00ff00ff)
          const ga = (word & 0xff00ff00) + (adjacent & 0xff00ff00)
          dst[i] = left = (rb & 0x00ff00ff) | (ga & 0xff00ff00)
        }
      } else if (f === 1) {
        for (let i = channels + 1; i < stride; i++) row[i] += row[i - channels]
      } else if (f === 2) {
        for (let i = 1; i < stride; i++) row[i] += prev[i]
      } else if (f)
        for (let i = 1; i < stride; i++) {
          const a = i > channels ? row[i - channels] : 0,
            b = prev[i],
            c = i > channels ? prev[i - channels] : 0
          row[i] += f === 3 ? (a + b) >>> 1 : paeth(a, b, c)
        }
      if (channels === 4) yield transient ? row.subarray(1) : row.slice(1)
      else {
        const rgba = scratch ?? new Uint8Array(width * 4)
        for (let i = 1, j = 0; i < stride; i += 3, j += 4) {
          rgba[j] = row[i]
          rgba[j + 1] = row[i + 1]
          rgba[j + 2] = row[i + 2]
          rgba[j + 3] = 255
        }
        yield rgba
      }
      const tmp = prev
      prev = row
      row = tmp
      filled = 0
    }
  }
  if (count !== height || filled) invalid()
}
