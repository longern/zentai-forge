import { drawGuides, guidePaths, type GuideMode } from '../print/guides'
import regions from '../engine/regions.json'
import { useEffect, useRef, useState } from 'preact/hooks'
import { Maximize2, Minimize2, Minus, Plus } from 'lucide-preact'
import type OSD from 'openseadragon'
import type { Design } from '../engine/art'
import { directInk, maxSize, levels, tileSize } from '../print/plan'

export default function ArtworkViewer({
  art,
  lines,
  expanded,
  expand,
}: {
  art: Design
  lines: GuideMode
  expanded: boolean
  expand: () => void
}) {
  const mode = useRef(lines)
  mode.current = lines
  const holder = useRef<HTMLDivElement>(null),
    overlay = useRef<HTMLCanvasElement>(null)
  const view = useRef<OSD.Viewer | undefined>(undefined),
    redraw = useRef<(() => void) | undefined>(undefined)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    let disposed = false
    let worker: Worker | undefined
    const pending = new Map<string, (b?: ImageBitmap) => void>()
    let seq = 0
    function detail(
      rect: { x: number; y: number; width: number; height: number },
      size: { width: number; height: number },
    ) {
      if (!worker) {
        worker = new Worker(new URL('../print/detail.worker.ts', import.meta.url), {
          type: 'module',
        })
        worker.onmessage = ({ data }) => {
          pending.get(data.id)?.(data.bitmap)
          pending.delete(data.id)
        }
        worker.onerror = () => {
          for (const done of pending.values()) done()
          pending.clear()
        }
        worker.postMessage({ source: art.source })
      }
      const id = String(seq++)
      return new Promise<ImageBitmap>((resolve, reject) => {
        pending.set(id, (img) => (img ? resolve(img) : reject(Error('瓦片生成失败'))))
        worker!.postMessage({ id, rect, size })
      })
    }
    setFailed(false)
    import('openseadragon')
      .then(({ default: OS }) => {
        if (disposed) return
        const native = !!art.source.model
        const size = directInk(art.source) ? maxSize : art.previewSize
        const { width, height } = size,
          depth = levels(size)
        const paths = guidePaths(art.fitted)
        const outline = new Path2D(Object.values(art.fitted?.cut ?? regions).join(' '))
        // OSD schedules visible tiles and owns the decoded cache. The keys
        // are local IDs only. No request is ever sent to a tile server.
        const source = new OS.TileSource({
          width,
          height,
          tileSize,
          maxLevel: depth,
        })
        source.getTileUrl = (level, x, y) => [level, x, y].join('/') + '.png'
        source.downloadTileAbort = (job) => {
          job.userData.aborted = true
        }
        source.downloadTileStart = async (job) => {
          const { level, x, y } = job.tile
          try {
            const scale = 2 ** (level - depth),
              left = x * tileSize,
              top = y * tileSize
            const c = document.createElement('canvas')
            c.width = Math.min(tileSize, Math.ceil(width * scale) - left)
            c.height = Math.min(tileSize, Math.ceil(height * scale) - top)
            const g = c.getContext('2d')!
            g.setTransform((width * scale) / 1200, 0, 0, (height * scale) / 1600, -left, -top)
            g.clip(outline)
            g.resetTransform()
            if (level === 0)
              g.drawImage(
                art.canvas,
                -left,
                -top,
                Math.ceil(width * scale),
                Math.ceil(height * scale),
              )
            else if (native) {
              const tile = await detail(
                { x: left, y: top, width: c.width, height: c.height },
                {
                  width: Math.ceil(width * scale),
                  height: Math.ceil(height * scale),
                },
              )
              g.drawImage(tile, 0, 0)
              tile.close()
            } else {
              const tile = await createImageBitmap(art.tiles[[level, x, y].join('/')])
              g.drawImage(tile, 0, 0)
              tile.close()
            }
            if (!disposed && !job.userData.aborted) job.finish(g, null, 'context2d')
          } catch {
            if (!disposed && !job.userData.aborted) {
              job.fail('无法读取本地瓦片', null)
              setFailed(true)
            }
          }
        }
        const viewer = new OS.Viewer({
          element: holder.current!,
          tileSources: [source],
          drawer: 'canvas',
          showNavigationControl: false,
          maxImageCacheCount: 48,
          imageLoaderLimit: 4,
          animationTime: 0.3,
          subPixelRoundingForTransparency: {
            '*': OS.SUBPIXEL_ROUNDING_OCCURRENCES.ALWAYS,
          },
          blendTime: 0,
          visibilityRatio: 0.7,
          maxZoomPixelRatio: 6,
          minZoomImageRatio: 1,
          constrainDuringPan: true,
          gestureSettingsMouse: { clickToZoom: false, dblClickToZoom: true },
          gestureSettingsTouch: {
            pinchToZoom: true,
            dblClickToZoom: true,
            clickToZoom: false,
          },
        })
        view.current = viewer
        const draw = () => {
          const canvas = overlay.current,
            item = viewer.world.getItemAt(0)
          if (!canvas || !item || canvas.hidden) return
          const d = Math.min(devicePixelRatio, 2)
          const w = Math.round(canvas.clientWidth * d),
            h = Math.round(canvas.clientHeight * d)
          if (w !== canvas.width || h !== canvas.height) {
            canvas.width = w
            canvas.height = h
          }
          const p = viewer.viewport.pixelFromPoint(
            item.imageToViewportCoordinates(0, 0, true),
            true,
          )
          const q = viewer.viewport.pixelFromPoint(
            item.imageToViewportCoordinates(width, height, true),
            true,
          )
          const ctx = canvas.getContext('2d')!
          ctx.resetTransform()
          ctx.clearRect(0, 0, w, h)
          ctx.setTransform(
            ((q.x - p.x) * d) / 1200,
            0,
            0,
            ((q.y - p.y) * d) / 1600,
            p.x * d,
            p.y * d,
          )
          ctx.strokeStyle = art.fitted ? '#ce2674' : '#466791'
          ctx.lineWidth = 1200 / (q.x - p.x)
          if (!art.fitted || mode.current === 'outline') ctx.stroke(outline)
          if (mode.current === 'visible' || mode.current === 'all')
            drawGuides(
              ctx,
              paths,
              mode.current === 'all',
              (art.fitted?.net ? Math.min(0.87, (q.x - p.x) / 430) : 1.4) * ctx.lineWidth,
              !art.fitted || q.x - p.x > 980,
            )
        }
        redraw.current = draw
        viewer.addHandler('update-viewport', draw)
        viewer.addHandler('open', draw)
        viewer.addHandler('open-failed', () => setFailed(true))
      })
      .catch(() => {
        if (!disposed) setFailed(true)
      })
    return () => {
      disposed = true
      worker?.terminate()
      for (const done of pending.values()) done()
      pending.clear()
      view.current?.destroy()
      view.current = undefined
      redraw.current = undefined
    }
  }, [art])
  useEffect(() => {
    redraw.current?.()
  }, [lines])
  function zoom(factor: number) {
    const v = view.current?.viewport
    if (!v) return
    if (factor === 0) v.goHome()
    else if (factor === 1) v.zoomTo(v.imageToViewportZoom(1 / devicePixelRatio))
    else v.zoomBy(factor)
    v.applyConstraints()
  }
  return (
    <section class="studio flat">
      <div class="tools">
        <div class="glass zoom">
          <button aria-label="缩小" onClick={() => zoom(0.5)}>
            <Minus size={17} />
          </button>
          <button onClick={() => zoom(0)}>适应</button>
          <button
            title={directInk(art.source) ? '按 18000 像素宽度检查' : '按预览像素显示'}
            onClick={() => zoom(1)}
          >
            1:1
          </button>
          <button aria-label="放大" onClick={() => zoom(2)}>
            <Plus size={17} />
          </button>
        </div>
        <button
          aria-label={expanded ? '退出全屏' : '全屏预览'}
          class="circle glass"
          onClick={expand}
        >
          {expanded ? <Minimize2 /> : <Maximize2 />}
        </button>
      </div>
      <div class="layout-view">
        <div ref={holder} class="deep-zoom" aria-label="高清版图，可拖动、滚轮或双指缩放" />
        <canvas ref={overlay} hidden={lines === 'off'} aria-hidden="true" />
      </div>
      {failed && (
        <p role="alert" class="webglError">
          高清预览加载失败，请重新导入贴图。
        </p>
      )}
    </section>
  )
}
