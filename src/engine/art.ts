import type { Lines } from '../print/transfer/layout.ts'
import { guidePaths, drawGuides } from '../print/guides.ts'
import { prepare, type Controls } from '../print/client.ts'
import { maxImage, type Tiles, type Size, type Source, type Readback } from '../print/plan.ts'
import { width, height } from './atlas.ts'
import regions from './regions.json'
import { maxFile, writeGLB } from './glb.ts'
import type { SurfaceBinding } from './surface.ts'
import type { MeshData } from './mesh.ts'

export const hints =
  '请以我上传的 Zentai GLB 为基础，将参考图的服装设计绘制到原 UV 对应的基础色贴图。保持网格、尺寸、姿势、节点、UV 和顶点位置不变，不要重拓扑或添加配件。优先交付遵循原 UV 排布的 3:4 高清 PNG，使用 sRGB、8 位 RGB 或 RGBA、非交错格式。建议 12000 × 16000 像素，请保留真实细节，勿仅放大低清图。也可以交付带内嵌 PNG 基础色贴图的单网格、未压缩 GLB，也支持按三角面分配多种基础色材质或使用 COLOR_0 顶点色，或按我提供的 11 分区 ZIP 原样保留 layout.json、文件名和尺寸后分别上色。请勿把 UV 线框、水印、内侧细线或参考轮廓画入贴图。'
export type Artwork = {
  canvas: HTMLCanvasElement
  surface?: HTMLCanvasElement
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
  if (model && file.size > maxFile) throw Error('GLB 超过 48 MiB。请单独导入原 UV 高清 PNG。')
  if (file.size > maxImage) throw Error('贴图或分区包请控制在 512 MiB 内。')
  if (!model && !pack && !/\.(png|jpe?g|webp)$/i.test(file.name))
    throw Error('请选择 GLB、PNG、JPEG、WebP 或标准分区 ZIP。')
  if (model) {
    const data = await file.arrayBuffer()
    const result = await prepare(file, false, controls, { data, mesh })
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
