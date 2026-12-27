import { zipSync, strToU8 } from 'fflate'
import { width, height } from './atlas.ts'
import regions from './regions.json'
import { readGLB, maxFile, writeGLB } from './glb.ts'
import type { MeshData } from './mesh.ts'

export const hints =
  '请以我上传的 Zentai GLB 为基础，将参考图的服装设计绘制到原 UV 对应的基础色贴图。保持网格、尺寸、姿势、节点、UV 和顶点位置不变，不要重拓扑或添加配件。请交付一个使用内嵌 PNG 基础色贴图的单网格、单材质、未压缩 GLB，或一张遵循原 UV 排布的 3:4 PNG 贴图，建议 2400 × 3200 像素。请勿返回渲染效果图。'
export type Artwork = { canvas: HTMLCanvasElement; name: string; sample?: boolean; blank?: boolean }
export function download(file: Blob, name: string) {
  const a = document.createElement('a'),
    url = URL.createObjectURL(file)
  a.href = url
  a.download = name
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 60000)
}
export function canvas(w = width, h = height) {
  const c = document.createElement('canvas')
  c.width = w
  c.height = h
  return c
}
export function png(c: HTMLCanvasElement) {
  return new Promise<Blob>((resolve, reject) =>
    c.toBlob((b) => (b ? resolve(b) : reject(Error('图像无法导出，请尝试较小的贴图。'))), 'image/png'),
  )
}
export async function exportModel(mesh: MeshData, art?: Artwork) {
  const c = art?.canvas ?? canvas()
  if (!art) {
    const g = c.getContext('2d')!
    g.fillStyle = '#f8f8f8'
    g.fillRect(0, 0, c.width, c.height)
  }
  const img = await png(c)
  const glb = writeGLB(mesh, new Uint8Array(await img.arrayBuffer()))
  download(
    new Blob([glb], { type: 'model/gltf-binary' }),
    art ? 'Zentai-design.glb' : 'Zentai-standard.glb',
  )
}
export async function loadFile(file: File, mesh: MeshData): Promise<Artwork> {
  if (!file.size || file.size > maxFile) throw Error('文件为空或超过 48 MB。')
  const model = /\.glb$/i.test(file.name)
  if (!model && !/\.(png|jpe?g|webp)$/i.test(file.name))
    throw Error('请选择 GLB 或对应的 PNG、JPEG、WebP 贴图。')
  const blob = model ? readGLB(await file.arrayBuffer(), mesh) : file
  const img = new Image(),
    url = URL.createObjectURL(blob)
  try {
    img.src = url
    try {
      await img.decode()
    } catch {
      throw Error('贴图无法读取，请重新导出。')
    }
    const w = img.naturalWidth,
      h = img.naturalHeight
    if (w < 96 || h < 128 || h > 5462 || w > 4096 || w * h > 17000000)
      throw Error('贴图尺寸超出范围。建议导出 2400 × 3200 像素。')
    if (Math.abs(w / h - 0.75) > 0.001) throw Error('需要 3:4 的原 UV 贴图，建议 2400 × 3200 像素。')
    const c = canvas(w, h),
      g = c.getContext('2d')!
    g.fillStyle = '#fff'
    g.fillRect(0, 0, w, h)
    g.drawImage(img, 0, 0)
    const check = canvas(60, 80).getContext('2d')!
    check.drawImage(c, 0, 0, 60, 80)
    const pixels = check.getImageData(0, 0, 60, 80).data
    const blank = pixels.every((v, i) => v === pixels[i % 4])
    return { canvas: c, name: file.name, blank }
  } finally {
    URL.revokeObjectURL(url)
  }
}
// An original colour study makes the round trip testable without an AI account.
export function sample(): Artwork {
  const c = canvas(width * 2, height * 2),
    g = c.getContext('2d')!
  g.scale(2, 2)
  const wash = g.createLinearGradient(0, 60, 0, 1510)
  for (const [t, color] of ['#431875', '#9b54e4', '#f78b9c', '#ffbe79', '#a13791'].entries())
    wash.addColorStop(t / 4, color)
  g.fillStyle = wash
  g.fillRect(0, 0, width, height)
  g.strokeStyle = 'rgba(255,255,255,.29)'
  g.lineWidth = 2.5
  for (let i = -240; i < 1800; i += 25) {
    g.beginPath()
    g.moveTo(0, i)
    g.bezierCurveTo(320, i + Math.sin(i / 190) * 355, 810, i - 310, 1200, i + 90)
    g.stroke()
  }
  return { canvas: c, name: '霞光 · 测试渐变', sample: true }
}
// Use a common clip for preview, vector output and individual PNG exports.
export const regionList = Object.entries(regions)
const outline = new Path2D(Object.values(regions).join(' '))
export function renderLayout(art: Artwork, lines: boolean, zoom = 1) {
  const c = canvas(Math.round(width * zoom), Math.round(height * zoom)),
    g = c.getContext('2d')!
  g.scale(zoom, zoom)
  g.save()
  g.clip(outline)
  g.drawImage(art.canvas, 0, 0, width, height)
  g.restore()
  if (lines) {
    g.strokeStyle = '#466791'
    g.lineWidth = 1.4
    g.stroke(outline)
  }
  return c
}
export async function exportLayout(art: Artwork, format: 'png' | 'svg' | 'zip') {
  const c = renderLayout(art, false, art.canvas.width / width)
  if (format === 'png') return download(await png(c), 'Zentai-atlas.png')
  const paths = regionList.map(([key, d]) => '<path id="' + key + '" d="' + d + '"/>').join('')
  if (format === 'svg') {
    const svg =
      '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 1200 1600" width="' +
      c.width +
      '" height="' +
      c.height +
      '"><title>ZF-Atlas-3 • UV artwork, no physical scale</title><image width="1200" height="1600" xlink:href="' +
      c.toDataURL() +
      '"/><g id="reference" fill="none" stroke="#036fee" stroke-width=".75">' +
      paths +
      '</g></svg>'
    return download(new Blob([svg], { type: 'image/svg+xml' }), 'Zentai-atlas.svg')
  }
  const files: Record<string, Uint8Array> = {}
  const meta: Record<string, object> = {}
  for (const [key, d] of regionList) {
    const numbers = d.match(/-?[0-9.]+/g)!.map(Number)
    const xs = numbers.filter((_, i) => i % 2 === 0),
      ys = numbers.filter((_, i) => i % 2 === 1)
    const z = c.width / width,
      x = Math.floor(Math.min(...xs) * z),
      y = Math.floor(Math.min(...ys) * z)
    const w = Math.ceil(Math.max(...xs) * z) - x,
      h = Math.ceil(Math.max(...ys) * z) - y
    const tile = canvas(w, h),
      g = tile.getContext('2d')!
    g.translate(-x, -y)
    g.scale(z, z)
    g.clip(new Path2D(d))
    g.drawImage(art.canvas, 0, 0, width, height)
    files[key + '.png'] = new Uint8Array(await (await png(tile)).arrayBuffer())
    meta[key] = { x, y, width: w, height: h }
  }
  files['layout.json'] = strToU8(
    JSON.stringify(
      {
        profile: 'ZF-Atlas-3',
        units: 'pixels',
        note: 'UV artwork only. No seam allowance or physical scale.',
        width: c.width,
        height: c.height,
        regions: meta,
      },
      null,
      2,
    ),
  )
  download(
    new Blob([zipSync(files, { level: 0 }) as Uint8Array<ArrayBuffer>], { type: 'application/zip' }),
    'Zentai-panels.zip',
  )
}
export async function exportGuide(mesh: MeshData) {
  const c = canvas(2400, 3200),
    g = c.getContext('2d')!
  g.scale(2, 2)
  g.fillStyle = '#f4f7fb'
  g.fillRect(0, 0, width, height)
  g.fillStyle = '#fff'
  g.fill(outline)
  const path = new Path2D()
  for (let i = 0; i < mesh.index.length; i += 3) {
    for (let j = 0; j < 3; j++) {
      const k = mesh.index[i + j] * 2,
        x = mesh.uv[k] * width,
        y = mesh.uv[k + 1] * height
      if (!j) path.moveTo(x, y)
      else path.lineTo(x, y)
    }
    path.closePath()
  }
  g.lineWidth = 0.36
  g.strokeStyle = '#97b6ce'
  g.stroke(path)
  g.strokeStyle = '#245cb7'
  g.lineWidth = 0.85
  g.stroke(outline)
  download(await png(c), 'Zentai-UV-guide.png')
}
