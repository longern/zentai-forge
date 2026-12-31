import { nativePrintSize, type Readback, type Size } from '../plan.ts'

// A review texture is a weighted area reduction of the decoded file.
// Accumulate integer overlaps on the whole sheet so that neither an
// arbitrary band boundary nor rounding an edge tile can move a texel.
// Peak storage outside the final RGBA buffer is two rows of sums plus
// the small horizontal span table.
export function reviewTexture(size: Size, maxWidth = 3072) {
  const { width: w, height: h } = size
  const { width, height } = nativePrintSize(size, maxWidth)
  if (width < 1 || width * h !== height * w) throw Error('预览与印花比例不一致。')
  const stride = width * 4
  const rgba = new Uint8Array(stride * height)
  const row = new Float64Array(stride),
    sum = new Float64Array(stride)
  const spans = new Uint32Array(stride)
  for (let x = 0; x < width; x++) {
    const a = x * w,
      b = a + w
    const first = Math.floor(a / width),
      last = Math.ceil(b / width) - 1
    spans[4 * x] = first * 4
    spans[4 * x + 1] = last * 4
    spans[4 * x + 2] = (first + 1) * width - a
    spans[4 * x + 3] = b - last * width
  }
  let next = 0,
    out = 0,
    remaining = h
  const area = w * h
  function add(y: number, count: number, pixels: Uint8Array) {
    if (y !== next || count <= 0 || y + count > h || pixels.length !== w * count * 4)
      throw Error('预览数据不完整。')
    next += count
    if (width === w) {
      for (let j = 0; j < pixels.length; j += 4) {
        const a = pixels[j + 3]
        for (let c = 0; c < 3; c++) rgba[out + c] = Math.round((pixels[j + c] * a) / 255)
        rgba[out + 3] = a
        out += 4
      }
      return
    }
    for (let base = 0; base < pixels.length; base += w * 4) {
      for (let i = 0; i < stride; i += 4) {
        const start = base + spans[i],
          last = base + spans[i + 1]
        let r = 0,
          g = 0,
          b = 0,
          a = 0
        for (let j = start; j <= last; j += 4) {
          const weight = j === start ? spans[i + 2] : j === last ? spans[i + 3] : width
          const alpha = pixels[j + 3] * weight
          r += pixels[j] * alpha
          g += pixels[j + 1] * alpha
          b += pixels[j + 2] * alpha
          a += alpha
        }
        row[i] = r
        row[i + 1] = g
        row[i + 2] = b
        row[i + 3] = a * 255
      }
      // Each source row contributes to at most two destination rows.
      // The largest sum is 255² × 18000 × 24000, below 2^53.
      if (remaining > height) {
        for (let i = 0; i < stride; i++) sum[i] += row[i] * height
        remaining -= height
      } else {
        const rest = height - remaining
        for (let i = 0; i < stride; i++) {
          rgba[out++] = Math.round((sum[i] + row[i] * remaining) / (area * 255))
          sum[i] = row[i] * rest
        }
        remaining = h - rest
      }
    }
  }
  function finish(): Readback {
    if (next !== h || out !== rgba.length) throw Error('预览图缺少部分像素。')
    return { width, height, rgba }
  }
  return { add, finish }
}
