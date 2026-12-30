import type { Proof } from './proof.ts'
import type { SurfaceBinding } from '../engine/surface.ts'
import type { MeshData } from '../engine/mesh.ts'
import { width, height } from '../engine/atlas.ts'
import regions from '../engine/regions.json' with { type: 'json' }
import { profile } from '../engine/glb.ts'

export const presets = [
  { label: '原图', scale: 0 },
  { label: '4800', scale: 4 },
  { label: '12000', scale: 10 },
  { label: '18000', scale: 15 },
] as const
export type Size = { width: number; height: number }
export type Readback = Size & { rgba: Uint8Array<ArrayBuffer> }
export type Rect = Size & { x: number; y: number }
export type Layer = Rect & { blob: Blob; channels?: number; key?: string }
// Six floats per triangle corner: sheet UV followed by linear RGBA.
export type InkMesh = {
  panels: Uint8Array
  vertices: Float32Array
  groups: { start: number; count: number; texture?: number }[]
  textures: Layer[]
}
export type Source = Size & { layers: Layer[]; model?: InkMesh }
export type Format = 'png' | 'zip'
export type Layout = Record<string, string>
export type Job = {
  source: Source
  outlines: Layout
  format: Format
  size: Size
  cm: number
}
export type ModelInput = { data: ArrayBuffer; mesh: MeshData }
export type Request =
  | { guides: Size; cm: number; inferred: boolean }
  | { input: Blob; pack: boolean; model?: ModelInput }
  | { job: Job; mesh: MeshData; binding?: SurfaceBinding }
export type Reply =
  | { guides: Blob }
  | { error: string }
  | { progress: number }
  | {
      source: Source
      preview: ImageBitmap
      previewSize: Size
      tiles: Tiles
      coverage?: Uint8Array
      binding?: SurfaceBinding
    }
  | { file?: Blob; backend: string; proof: Proof; readback: Readback }

export const maxSize = { width: width * 15, height: height * 15 }
export const maxImage = 512 * 1024 * 1024
export const validateSize = (w: number, h: number) => {
  if (
    !Number.isInteger(w) ||
    !Number.isInteger(h) ||
    w < 96 ||
    h < 128 ||
    w > maxSize.width ||
    h > maxSize.height
  )
    throw Error('贴图尺寸须介于 96 × 128 和 18000 × 24000 像素之间。')
  if (Math.abs(w / h - 0.75) > 0.001) throw Error('请使用按原 UV 排布的 3:4 贴图。')
}
export const directInk = (s: Size & { model?: InkMesh }) => !!s.model && !s.model.textures.length
export function fits(source: Size & { model?: InkMesh }, size: Size) {
  const limit = directInk(source) ? maxSize : source
  return size.width <= limit.width && size.height <= limit.height
}
export function checkOutput(source: Source, size: Size) {
  validateSize(size.width, size.height)
  if (!fits(source, size))
    throw Error('输出尺寸超过原始贴图，无法放大导出。请使用更高分辨率的源文件。')
}
export function plan(source: Size & { model?: InkMesh }, scale: number, cm: number) {
  const size = scale
    ? { width: width * scale, height: height * scale }
    : { width: source.width, height: source.height }
  const valid = Number.isFinite(cm) && cm >= 1 && cm <= 1000
  const ppi = (w: number) => (valid ? (w * 2.54) / cm : 0)
  return {
    size,
    valid,
    available: fits(source, size),
    sourcePpi: ppi(source.width),
    outputPpi: ppi(size.width),
    cmHeight: (cm * size.height) / size.width,
  }
}

// Absolute pixel coordinates in the full atlas. The control hull encloses
// every point of each cubic, including antialiased boundary pixels.
export function boxes(size: Size, paths: Layout = regions): Record<string, Rect> {
  return Object.fromEntries(
    Object.entries(paths).map(([key, path]) => {
      const coords = path.match(/-?[0-9.]+/g)!.map(Number)
      const xs = coords.filter((_, i) => !(i % 2)),
        ys = coords.filter((_, i) => i % 2)
      const sx = size.width / width,
        sy = size.height / height
      const x = Math.floor(Math.min(...xs) * sx),
        y = Math.floor(Math.min(...ys) * sy)
      return [
        key,
        {
          x,
          y,
          width: Math.ceil(Math.max(...xs) * sx) - x,
          height: Math.ceil(Math.max(...ys) * sy) - y,
        },
      ]
    }),
  )
}
export function manifest(job: Job) {
  return {
    profile,
    units: 'pixels',
    ...job.size,
    printWidthCm: job.cm,
    printHeightCm: (job.cm * job.size.height) / job.size.width,
    sourceWidth: directInk(job.source) ? undefined : job.source.width,
    sourceHeight: directInk(job.source) ? undefined : job.source.height,
    rendering: job.source.model ? 'UV raster, 4x MSAA' : 'bitmap',
    note: 'Artwork placement only. No seam allowance, grading or calibrated pattern scale.',
    regions: boxes(job.size, job.outlines),
  }
}
export function checkPack(data: ReturnType<typeof manifest>) {
  if (data?.profile !== profile || data.units !== 'pixels')
    throw Error('请使用标准白模的 11 分区贴图包。')
  validateSize(data.width, data.height)
  const panels = boxes(data)
  for (const [key, b] of Object.entries(panels)) {
    const r = data.regions?.[key]
    if (!r || r.x !== b.x || r.y !== b.y || r.width !== b.width || r.height !== b.height)
      throw Error('分区坐标与原 UV 不符，请保留原 layout.json。')
  }
  return panels
}
export const tileSize = 512
export const levels = (s: Size) => Math.max(0, Math.ceil(Math.log2(s.height / 2048)))
export type Tiles = Record<string, Blob>
