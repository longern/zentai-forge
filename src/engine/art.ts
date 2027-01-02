import type { Lines } from '../print/transfer/layout.ts'
import { guidePaths, drawGuides } from '../print/guides.ts'
import { prepare, type Controls } from '../print/client.ts'
import { maxImage, type Tiles, type Size, type Source, type Readback } from '../print/plan.ts'
import { width, height } from './atlas.ts'
import regions from './regions.json'
import { maxFile, writeGLB } from './glb.ts'
import type { SurfaceBinding } from './surface.ts'
import type { MeshData } from './mesh.ts'
import type { Mannequin } from './mannequin.ts'

export const hints =
  '请把参考图的服装设计画到我上传的 Zentai 标准模型上，交付未压缩的静态 GLB，文件不超过 512 MiB。保留原尺寸、站姿和表面，允许重新展开 UV、拆分顶点、重排三角面和在原面内线性细分。可以使用多个材质、不同的 UV 通道和不同尺寸的高清基础色贴图。若按材质拆成多个网格，请保持原坐标，避免重复面。将所有贴图嵌入 GLB，使用 sRGB，优先用非交错 8 位 RGB 或 RGBA PNG。也可使用材质基础色和 COLOR_0 顶点色。不要改变体型、添加配件、移动原有顶点或烘焙光影、缝线和 UV 网格。仅交付图片时，必须按我提供的原 UV 模板排布，导出 3∶4 高清 PNG 或原样保留 layout.json、文件名和尺寸的 11 分区 ZIP。请保留真实细节，勿放大低清图。'
export type Artwork = {
  canvas: HTMLCanvasElement
  body?: Mannequin
  readback?: Readback
  name: string
  blank?: boolean
  coverage?: Uint8Array
  binding?: SurfaceBinding
  original?: File
}
export type Design = Artwork & {
  source: Source
  tiles: Tiles
  previewSize: Size
  fitted?: Lines
}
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
    c.toBlob(
      (b) => (b ? resolve(b) : reject(Error('图像无法导出，请尝试较小的贴图。'))),
      'image/png',
    ),
  )
}
export async function exportModel(mesh: MeshData, art?: Artwork) {
  if (art?.original) return download(art.original, art.original.name)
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
export async function loadFile(file: File, mesh: MeshData, controls?: Controls): Promise<Design> {
  const model = /\.glb$/i.test(file.name)
  const pack = /\.zip$/i.test(file.name)
  if (!file.size) throw Error('请选择非空文件。')
  if (model && file.size > maxFile)
    throw Error('GLB 超过 512 MiB，请压缩内嵌贴图或移除未使用的材质。')
  if (file.size > maxImage) throw Error('贴图或分区包请控制在 512 MiB 内。')
  if (!model && !pack && !/\.(png|jpe?g|webp)$/i.test(file.name))
    throw Error('请选择 GLB、PNG、JPEG、WebP 或标准分区 ZIP。')
  if (model) {
    const result = await prepare(file, false, controls, { mesh })
    return { name: file.name, ...result, original: file }
  }
  return { name: file.name, ...(await prepare(file, pack, controls)) }
}
const outline = new Path2D(Object.values(regions).join(' '))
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
  drawGuides(g, guidePaths(), false, 0.85, true)
  download(await png(c), 'Zentai-UV-guide.png')
}
