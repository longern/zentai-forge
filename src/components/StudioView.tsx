import type { Field } from '../simulation/field'
import type { ComponentChildren } from 'preact'
import { useEffect, useLayoutEffect, useRef, useState } from 'preact/hooks'
import {
  Box,
  Check,
  ChevronDown,
  Expand,
  Minimize2,
  Rotate3D,
  Ruler,
  RotateCcw,
  Pause,
  PersonStanding,
  X,
} from 'lucide-preact'
import { projectTape } from '../engine/tape'
import { drawTape, MeasurementTape } from './MeasurementTape'
import { Studio, finishes, initialYaw } from '../engine/scene'
import type { MeshData, V3 } from '../engine/mesh'
import { onBody, type Anchor, type Cut } from '../cut/mapping'
import { fields, type Key, type Measures, type Inputs } from '../engine/measurements'
import type { Artwork } from '../engine/art'
export type Unit = 'cm' | 'in'

function PaperLocator({
  locator: { path, box, span, marks },
}: {
  locator: NonNullable<Field['locator']>
}) {
  const [large, expand] = useState(false)
  const radius = span * (large ? 0.043 : 0.056)
  // Opposite banks of a dart can be closer than a single glyph.
  // Leave the leader origins on the true material points.
  const dx = marks.length === 2 ? marks[1][0] - marks[0][0] : 0
  const dy = marks.length === 2 ? marks[1][1] - marks[0][1] : 0
  const distance = Math.hypot(dx, dy)
  const separate = large && marks.length === 2 && distance < radius * 2.4
  const angle = Math.atan2(dy, dx)
  return (
    <button
      class="paper-locator"
      aria-label={large ? '缩小裁片位置图' : '放大裁片位置图'}
      aria-expanded={large}
      onClick={() => expand(!large)}
    >
      <svg viewBox={box} aria-hidden="true">
        <path
          d={path}
          fill="#d0def3"
          stroke="#708eb9"
          stroke-width={span * (large ? 0.002 : 0.005)}
        />
        {marks.map(([a, b], i) => {
          const offset = separate ? (i ? 1 : -1) * radius * 1.95 : 0
          const x = a + Math.cos(angle) * offset
          const y = b + Math.sin(angle) * offset
          const ink = marks.length === 1 ? '#d52740' : i === 0 ? '#086dde' : '#9240be'
          return (
            <g key={i}>
              {separate && (
                <line
                  x1={a}
                  y1={b}
                  x2={x}
                  y2={y}
                  stroke={ink}
                  stroke-width={radius * 0.3}
                  stroke-linecap="round"
                />
              )}
              <circle
                cx={x}
                cy={y}
                r={radius}
                stroke="white"
                stroke-width={radius * 0.25}
                fill={ink}
              />
              {large && marks.length === 2 && (
                <text
                  x={x}
                  y={y + radius * 0.48}
                  font-size={radius * 1.32}
                  font-weight="700"
                  fill="white"
                  text-anchor="middle"
                >
                  {i ? 'B' : 'A'}
                </text>
              )}
            </g>
          )
        })}
      </svg>
      <span>{large ? '收起' : '裁片图'}</span>
    </button>
  )
}
export const amount = (v: number, unit: Unit) => Number((unit === 'cm' ? v : v / 2.54).toFixed(1))
interface Props {
  m: Measures
  inputs?: Inputs
  mesh: MeshData
  art?: Artwork
  showBody?: boolean
  toggleBody?: () => void
  unit: Unit
  focus?: Key
  editing?: boolean
  simple?: boolean
  split?: boolean
  paused?: boolean
  onDisplay?: (view?: Artwork) => void
  select?: (k?: Key) => void
  onPick: (k: Key) => void
  guide?: {
    cut: Cut
    body?: Artwork['body']
    point: Anchor
    manual: boolean
    edges?: number[]
    run?: { edges: number[] }
  }
  onSurfacePick?: (point: Anchor) => void
  simulation?: boolean
  field?: Field
  detailView?: Field['focus']
  trialPin?: number[]
  legend?: ComponentChildren
  children?: ComponentChildren
  expanded: boolean
  expand: () => void
}
const views: [string, number][] = [
  ['自由视角', initialYaw],
  ['正面', 0],
  ['侧面', -Math.PI / 2],
  ['背面', Math.PI],
]
const overviewPitch = 0.12
function measureView(key: Key, mesh: MeshData) {
  const length = mesh.guides[key].length === 2
  // Separate both arcs and show the entire heel-to-toe length in profile.
  const yaw = key === 'foot' ? -Math.PI / 2 : length ? 0 : initialYaw
  const pitch = key === 'ball' || key === 'footWidth' ? 0.42 : length ? 0 : 0.18
  return { yaw, pitch }
}
const tags: Key[] = ['head', 'chest', 'waist', 'hip']
export default function StudioView({
  m,
  inputs,
  mesh,
  art,
  showBody = true,
  toggleBody,
  unit,
  focus,
  editing,
  simple = false,
  split = false,
  paused = false,
  onDisplay,
  select,
  onPick,
  expanded,
  expand,
  guide,
  onSurfacePick,
  simulation,
  trialPin,
  field,
  detailView,
  legend,
  children,
}: Props) {
  const main = useRef<HTMLDivElement>(null),
    canvas = useRef<HTMLCanvasElement>(null)
  const stage = useRef<Studio | undefined>(undefined)
  const [color, setColor] = useState(0),
    [labels, setLabels] = useState(true),
    [view, setView] = useState(0),
    [spin, setSpin] = useState(false),
    [menu, setMenu] = useState(false),
    [failed, setFailed] = useState(false)
  const gesture = useRef(new Map<number, [number, number]>())
  const details = useRef({ m, mesh, focus, compact: simple && !expanded })
  details.current = { m, mesh, focus, compact: simple && !expanded }
  const marked = focus ? [focus] : tags
  function align() {
    const s = stage.current,
      host = main.current
    if (!s || !host) return
    const { mesh, m, focus, compact } = details.current
    const w = host.clientWidth,
      h = host.clientHeight
    // A narrow measuring pane only draws the selected tape, with its
    // label and value shown in the editor outside the viewport.
    const tapeOnly = compact && focus && host.closest('.split')
    const hide =
      h < (tapeOnly ? 90 : 160) ||
      w < (tapeOnly ? 120 : 200) ||
      (!focus && (s.state.spin || s.state.zoom > 1.2 || Math.abs(s.state.pitch) > 0.5))
    host.classList.toggle('turning', hide)
    host.classList.add('ready')
    const h1 = s.project([0, 0, 0])[1],
      h2 = s.project([0, m.height, 0])[1]
    host.style.setProperty('--feet', h1 + 'px')
    host.style.setProperty('--floor-width', (h1 - h2) * 0.62 + 'px')
    if (hide || !host.querySelector('.markers')) return
    // Keep labels in the clear space above and below the hands. They stay
    // on the same side of the screen as the tape follows a full turn.
    const body = h1 - h2
    const top = compact ? 29 : 72
    const bottom = h - (compact ? 79 : 27)
    const low = Math.min(bottom, h2 + body * 0.666)
    const high = Math.max(top, h2 + body * 0.16)
    host.querySelectorAll<HTMLElement>('[data-marker]').forEach((el) => {
      const k = el.dataset.marker as Key
      const line = mesh.guides[k]
      if (!line) return
      const group = host.querySelector<SVGGElement>('[data-guide="' + k + '"]')!
      const shape = projectTape(
        k,
        line.map((p) => s.project(p)),
        w,
        h,
      )
      drawTape(group.querySelector<SVGGElement>('.tape')!, shape)
      const side = focus ? (shape.right[0] < w / 2 - 15 ? -1 : 1) : Number(el.dataset.side)
      const [x, y] = side === 1 ? shape.right : shape.left
      const gutter = Math.max(10, Math.min(24, w * 0.05))
      const endX =
        w * 0.5 + side * Math.min(w / 2 - gutter, Math.max(body * 0.54, focus ? 185 : 162))
      let end = startX(el, side, endX)
      let tx = side === 1 ? end - 6 : end + el.offsetWidth + 6
      let endY = k === 'hip' || k === 'waist' ? low : high
      let bend =
        x + side * Math.min(Math.abs(tx - x) * 0.6, Math.max(12, Math.abs(y - endY) * 0.72))
      if (focus) {
        // A hand or shoulder can reach into the label column on a phone.
        // Route the leader above or below the limb in that case.
        const tight =
          (tx - x) * side <
          (['shoulder', 'chest', 'waist', 'hip', 'underbust', 'highHip', 'abdomen'].includes(k)
            ? 12
            : 35)
        const vertical = k === 'height' || k === 'waistHeight' || k === 'kneeHeight'
        if (vertical) {
          // Anchor the number on the free side of the dimension line.
          if (x + el.offsetWidth + 24 > w) {
            end = x - el.offsetWidth - 16
            tx = x - 11
          } else {
            end = Math.max(end, x + 15)
            tx = end - 5
          }
          endY = k === 'height' ? y + Math.abs(shape.ends[0][1] - shape.ends[1][1]) * 0.17 : y
          bend = x
        } else {
          const offset = tight
            ? (y < h * 0.65 && k !== 'shoulder' ? 1 : -1) * Math.min(95, h * 0.26)
            : (y < h / 2 ? -1 : 1) * Math.min(32, h * 0.08)
          endY = y + offset
          bend = tight ? x : x + side * 18
          if (tight) tx = Math.max(end + 10, Math.min(end + el.offsetWidth - 10, x))
        }
        if (compact) {
          // Leave the bottom corners free for the ruler and expand buttons.
          if (!vertical && y < low) endY = y < h2 + body * 0.32 ? high : low
          endY = Math.min(bottom, Math.max(top, endY))
        } else endY = Math.max(75, Math.min(h - el.offsetHeight / 2 - 6, endY))
      }
      el.style.transform = 'translate(' + end + 'px,' + (endY - el.offsetHeight / 2) + 'px)'
      const dot = group.querySelector('.origin')!
      dot.setAttribute('cx', String(x))
      dot.setAttribute('cy', String(y))
      group
        .querySelector('.leader')!
        .setAttribute('d', 'M' + x + ' ' + y + ' L' + bend + ' ' + endY + ' L' + tx + ' ' + endY)
    })
    function startX(el: HTMLElement, side: number, endX: number) {
      return Math.max(
        7,
        Math.min(w - 7 - el.offsetWidth, side === 1 ? endX - el.offsetWidth : endX),
      )
    }
  }
  useEffect(() => {
    let s: Studio
    try {
      s = new Studio(canvas.current!, () => setFailed(true))
    } catch {
      setFailed(true)
      return
    }
    stage.current = s
    if (!art && !simulation) s.state.pitch = overviewPitch
    s.onChange = align
    const host = main.current!
    const obs = new ResizeObserver(() => s.setSize(host.clientWidth, host.clientHeight))
    obs.observe(host)
    function escape(e: KeyboardEvent) {
      if (e.key === 'Escape') setMenu(false)
    }
    addEventListener('keydown', escape)
    return () => {
      s.destroy()
      obs.disconnect()
      removeEventListener('keydown', escape)
    }
  }, [])
  useEffect(() => {
    const s = stage.current
    if (!s) return
    s.onDisplay = failed ? undefined : onDisplay
    if (onDisplay && !failed) s.refresh()
    return () => {
      s.onDisplay = undefined
      onDisplay?.(undefined)
    }
  }, [onDisplay, failed])
  const cut = guide?.cut,
    point = guide?.point,
    panel = guide?.cut.piece[guide.point.face],
    edges = guide?.edges,
    run = guide?.run
  useEffect(() => {
    stage.current?.setGeometry(mesh, m.height, field, art, cut, panel, edges, guide?.body)
    setSample('')
  }, [mesh, field, art, cut, panel, edges, guide?.body])
  const closeUp = field?.focus ?? detailView
  useEffect(() => {
    stage.current?.frameBoundary(
      mesh,
      run?.edges,
      closeUp?.segments,
      !!detailView && detailView.seam < 0 && !field?.focus,
      field?.locator ? 32 : 12,
    )
  }, [mesh, run, closeUp, detailView, field?.focus])
  const priorSeam = useRef<number | undefined>(undefined)
  useEffect(() => {
    const detail = closeUp
    if (detail) {
      setSpin(false)
      setView(0)
      stage.current?.animate(detail.yaw, 1, detail.pitch)
    } else if (priorSeam.current !== undefined) choose(0)
    priorSeam.current = detail?.seam
  }, [closeUp?.seam])
  useEffect(() => {
    stage.current?.setMaterial(color, art)
  }, [color, art, cut])
  useEffect(() => {
    stage.current?.showMannequin(showBody)
  }, [showBody, art])
  useEffect(() => {
    stage.current?.refresh()
  }, [labels, focus, unit, art, editing, expanded, simple])
  // A modal covers this viewport. Suspend the continuous draw loop, but
  // keep the user's camera and rotation preference for their return.
  useLayoutEffect(() => {
    const s = stage.current
    if (!s) return
    s.state.spin = spin && !paused
    if (s.state.spin) s.refresh()
  }, [spin, paused])
  const priorMeasurement = useRef(false)
  useEffect(() => {
    if (focus) setLabels(true)
    if (focus || (priorMeasurement.current && !art && !simulation)) choose(0)
    priorMeasurement.current = !!focus
  }, [focus])
  const priorGuide = useRef(false)
  useEffect(() => {
    stage.current?.setPin(trialPin ?? (point && onBody(mesh, point)))
    if (point) {
      setSpin(false)
      setView(0)
      if (!priorGuide.current || !guide?.manual) {
        stage.current?.facePin(onBody(mesh, point, true))
      }
      priorGuide.current = true
    } else if (priorGuide.current) {
      priorGuide.current = false
      choose(0)
    }
  }, [point, mesh, trialPin])
  function choose(i: number) {
    setSpin(false)
    setMenu(false)
    setView(i)
    if (focus) {
      const { yaw, pitch } = measureView(focus, mesh)
      stage.current?.animate(i === 0 ? yaw : views[i][1], 1, pitch)
    } else {
      stage.current?.animate(views[i][1], 1, !art && !simulation && i === 0 ? overviewPitch : 0.045)
    }
  }
  const [sample, setSample] = useState('')
  const horizontal = useRef<boolean | undefined>(undefined)
  const touch = useRef<[number, number] | null>(null)
  function end(e: PointerEvent) {
    if (
      ((!simple && field) || guide) &&
      touch.current &&
      e.type === 'pointerup' &&
      Math.hypot(e.clientX - touch.current[0], e.clientY - touch.current[1]) < 5
    ) {
      const box = canvas.current!.getBoundingClientRect()
      const hit = stage.current?.pick(e.clientX - box.left, e.clientY - box.top)
      const face = hit?.faceIndex
      if (field) setSample(face == null ? '' : field.sample(face))
      if (guide && face != null && hit?.barycoord) {
        const b = hit.barycoord.toArray().map((v) => (v < 1e-7 ? 0 : v))
        const sum = b[0] + b[1] + b[2]
        onSurfacePick?.({ face, bary: b.map((v) => v / sum) as V3 })
      }
    }
    touch.current = null
    gesture.current.delete(e.pointerId)
    stage.current?.refresh()
  }
  function begin(e: PointerEvent) {
    horizontal.current = undefined
    touch.current = gesture.current.size === 0 ? [e.clientX, e.clientY] : null
    setSample('')
    canvas.current!.setPointerCapture(e.pointerId)
    stage.current?.stop()
    setView(0)
    setSpin(false)
    gesture.current.set(e.pointerId, [e.clientX, e.clientY])
    stage.current?.refresh()
  }
  function move(e: PointerEvent) {
    const g = gesture.current,
      p = g.get(e.pointerId),
      s = stage.current
    if (!s || !p) return
    const next: [number, number] = [e.clientX, e.clientY]
    if (g.size === 1) {
      s.state.yaw += (next[0] - p[0]) * 0.011
      // Keep near-horizontal swipes level. A slow vertical/diagonal drag
      // still tilts the view, including immediately after a pinch.
      if (horizontal.current === undefined && touch.current) {
        const dx = Math.abs(next[0] - touch.current[0])
        const dy = Math.abs(next[1] - touch.current[1])
        if (Math.max(dx, dy) > 5) horizontal.current = dx > dy * 2
      }
      if (horizontal.current === false || !touch.current) {
        const maxPitch = closeUp ? Math.PI / 2 : 0.75
        s.state.pitch = Math.max(
          -maxPitch,
          Math.min(maxPitch, s.state.pitch + (next[1] - p[1]) * 0.006),
        )
      }
    } else {
      const other = Array.from(g.entries()).find(([id]) => id !== e.pointerId)![1]
      const d = (v: number[]) => Math.max(1, Math.hypot(v[0] - other[0], v[1] - other[1]))
      s.state.zoom = Math.max(0.65, Math.min(3, (s.state.zoom * d(next)) / d(p)))
    }
    g.set(e.pointerId, next)
    s.refresh()
  }
  const bodyToggle = (art?.body || guide?.body) && toggleBody && (
    <button
      aria-label="显示人台"
      title={showBody ? '隐藏人台' : '显示人台'}
      aria-pressed={showBody}
      onClick={toggleBody}
    >
      <PersonStanding />
    </button>
  )
  const fullscreen = (
    <button
      class={split ? undefined : bodyToggle ? 'circle' : 'glass circle'}
      aria-label={expanded ? '退出全屏' : '全屏预览'}
      title={expanded ? '退出全屏' : '全屏预览'}
      onClick={expand}
    >
      {expanded ? <Minimize2 /> : <Expand />}
    </button>
  )
  return (
    <section class="studio" aria-label="模型预览">
      <div class="tools">
        {(!simple || expanded) && (
          <button class="glass view" aria-expanded={menu} onClick={() => setMenu(!menu)}>
            <Box size={18} />
            {views[view][0]}
            <ChevronDown size={14} />
          </button>
        )}
        {bodyToggle ? (
          <div class="glass modes">
            {bodyToggle}
            {fullscreen}
          </div>
        ) : (
          !split && fullscreen
        )}
        {menu && (!simple || expanded) && (
          <>
            <div class="dismiss" onClick={() => setMenu(false)} />
            <div class="menu glass">
              {views.map(([name], i) => (
                <button key={name} onClick={() => choose(i)}>
                  {name}
                  {view === i && <Check size={16} />}
                </button>
              ))}
            </div>
          </>
        )}
      </div>
      {children}
      <div ref={main} class="viewport">
        {!failed && <i class="loader" role="status" aria-label="正在显示模型" />}
        {field?.locator && <PaperLocator locator={field.locator} />}
        <div class="floor" hidden={!!closeUp}>
          <div />
          <div />
        </div>
        <canvas
          ref={canvas}
          aria-label="拖动旋转模型，双击复位"
          onPointerDown={begin}
          onPointerMove={move}
          onLostPointerCapture={end}
          onPointerCancel={end}
          onPointerUp={end}
          onDblClick={() => choose(0)}
          onWheel={(e) => {
            const s = stage.current
            if (!s || innerWidth < 760) return
            e.preventDefault()
            s.state.zoom = Math.max(0.65, Math.min(3, s.state.zoom - e.deltaY * 0.0015))
            s.refresh()
          }}
        />
        {failed && <div class="webglError">无法显示模型，请启用 WebGPU 或 WebGL 2 后重试。</div>}
        {sample && (
          <button class="sample-readout glass" onClick={() => setSample('')}>
            {sample}
          </button>
        )}
        {inputs && !simulation && !failed && !art && (labels || split) && (
          <div class={'markers' + (focus ? ' focused' : '')}>
            <svg width="100%" height="100%" aria-hidden="true">
              {marked.map((k) => (
                <g key={k} data-guide={k}>
                  <path class="leader" />
                  <MeasurementTape />
                  <circle class="origin" r="2.6" />
                </g>
              ))}
            </svg>
            {marked.map((k, i) => (
              <div
                class={'marker ' + (focus ? 'selected' : '')}
                key={k}
                data-side={i % 2 ? -1 : 1}
                data-marker={k}
              >
                <button
                  class="marker-value"
                  onClick={() => {
                    if (expanded) {
                      if (editing) expand()
                      else select?.(focus ? undefined : k)
                    } else onPick(k)
                  }}
                >
                  <span>{fields[k][0]}</span>
                  <strong>
                    {inputs && inputs[k] === undefined && '≈ '}
                    {amount(inputs?.[k] ?? m[k], unit)} <small>{unit}</small>
                  </strong>
                </button>
                {focus && !editing && (
                  <button class="unpin" aria-label="显示常用标注" onClick={() => select?.()}>
                    <X size={14} />
                  </button>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
      <div class="bottom-tools">
        {legend}
        {!simulation && !art && !guide && (!simple || expanded) && (
          <div class="glass palette">
            {finishes.map((f, i) => (
              <button
                key={i}
                aria-label={f.name}
                title={f.name}
                aria-pressed={color === i}
                onClick={() => setColor(i)}
              >
                <i style={{ backgroundColor: f.color }} />
              </button>
            ))}
          </div>
        )}
        <div class="glass modes">
          {inputs && !split && !simulation && !art && !guide && (
            <button
              aria-label="尺寸标注"
              title="尺寸标注"
              aria-pressed={labels}
              onClick={() => setLabels(!labels)}
            >
              <Ruler />
            </button>
          )}
          <button
            class="spin"
            aria-label={spin ? '暂停旋转' : '自动旋转'}
            title={spin ? '暂停旋转' : '自动旋转'}
            aria-pressed={spin}
            onClick={() => {
              const s = stage.current
              if (!s) return
              s.stop()
              setSpin(!spin)
              setView(0)
            }}
          >
            {spin ? <Pause /> : <Rotate3D />}
          </button>
          <button title="复位视角" aria-label="复位视角" onClick={() => choose(0)}>
            <RotateCcw />
          </button>
          {split && fullscreen}
        </div>
      </div>
    </section>
  )
}
