import type { Field } from '../simulation/field'
import type { ComponentChildren } from 'preact'
import { useEffect, useRef, useState } from 'preact/hooks'
import {
  Box,
  Check,
  ChevronDown,
  Expand,
  Minimize2,
  Rotate3D,
  Tags,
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
  unit: Unit
  focus?: Key
  editing?: boolean
  portrait?: boolean
  simple?: boolean
  onDisplay?: (view?: Artwork) => void
  select?: (k?: Key) => void
  onPick: (k: Key) => void
  guide?: { cut: Cut; point: Anchor; manual: boolean; edges?: number[]; run?: { edges: number[] } }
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
  unit,
  focus,
  editing,
  portrait = false,
  simple = false,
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
    [showBody, setShowBody] = useState(true),
    [menu, setMenu] = useState(false),
    [failed, setFailed] = useState(false)
  const gesture = useRef(new Map<number, [number, number]>())
  const details = useRef({ m, mesh, focus, portrait })
  details.current = { m, mesh, focus, portrait }
  const marked = focus ? [focus] : tags
  function align() {
    const s = stage.current,
      host = main.current
    if (!s || !host) return
    const { mesh, m, focus, portrait } = details.current
    const w = host.clientWidth,
      h = host.clientHeight
    const facing = Math.cos(s.state.yaw)
    const hide =
      h < 120 ||
      (!focus && (gesture.current.size > 0 || s.state.spin || s.state.zoom > 1.2 || facing < 0.54))
    host.classList.toggle('turning', hide)
    host.classList.add('ready')
    const h1 = s.project([0, 0, 0])[1],
      h2 = s.project([0, m.height, 0])[1]
    host.style.setProperty('--feet', h1 + 'px')
    host.style.setProperty('--floor-width', (h1 - h2) * 0.62 + 'px')
    if (hide) return
    if (portrait && focus) {
      const tape = host.querySelector<SVGGElement>('[data-guide="' + focus + '"] .tape')
      if (tape)
        drawTape(
          tape,
          projectTape(
            focus,
            mesh.guides[focus].map((p) => s.project(p)),
            w,
            h,
          ),
        )
      return
    }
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
      const endX = w * 0.5 + side * Math.min(w * 0.46, Math.max(h * 0.443, focus ? 180 : 155))
      let end = startX(el, side, endX)
      let tx = side === 1 ? end - 6 : end + el.offsetWidth + 6
      // On short phone screens give each side two separate label slots,
      // keeping the first row clear of the view and full-screen controls.
      const lowerSlot = k === 'hip' || k === 'waist'
      let endY = Math.max(
        h < 480 ? (lowerSlot ? Math.min(h - 18, 115) : 65) : 26,
        Math.min(
          h - 26,
          y +
            (k === 'head'
              ? -0.026
              : k === 'chest'
                ? -0.03
                : k === 'hip'
                  ? 0.104
                  : k === 'waist'
                    ? h < 480 || w / h < 1.27
                      ? 0.209
                      : 0.012
                    : 0.008) *
              h,
        ),
      )
      let bend =
        x + side * Math.min(Math.abs(tx - x) * 0.65, Math.max(20, Math.abs(y - endY) * 0.65))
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
        endY = Math.max(75, Math.min(h - el.offsetHeight / 2 - 6, endY))
      }
      el.style.transform = 'translate(' + end + 'px,' + (endY - el.offsetHeight / 2) + 'px)'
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
    s.portrait = portrait
    if (portrait) s.state.yaw = -1.15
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
    stage.current?.setGeometry(mesh, m.height, field, art, cut, panel, edges)
    setSample('')
  }, [mesh, field, art, cut, panel, edges])
  const closeUp = field?.focus ?? detailView
  useEffect(() => {
    stage.current?.frameBoundary(
      mesh,
      run?.edges,
      closeUp?.segments,
      !!detailView && !field?.focus,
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
  }, [labels, focus, unit, art, editing, expanded])
  const priorMeasurement = useRef(false)
  const wasPortrait = useRef(portrait)
  useEffect(() => {
    if (focus) setLabels(true)
    const s = stage.current
    if (s) s.portrait = portrait
    if (
      focus ||
      wasPortrait.current !== portrait ||
      (priorMeasurement.current && !art && !simulation)
    )
      choose(0)
    wasPortrait.current = portrait
    priorMeasurement.current = !!focus
  }, [focus, portrait])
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
      stage.current?.animate(
        i === 0 ? (portrait ? (focus === 'foot' ? -Math.PI / 2 : -1.15) : yaw) : views[i][1],
        1,
        portrait ? 0.085 : pitch,
      )
    } else {
      stage.current?.animate(views[i][1], 1, !art && !simulation && i === 0 ? overviewPitch : 0.045)
    }
  }
  const [sample, setSample] = useState('')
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
      const maxPitch = closeUp ? Math.PI / 2 : 0.75
      s.state.pitch = Math.max(
        -maxPitch,
        Math.min(maxPitch, s.state.pitch + (next[1] - p[1]) * 0.006),
      )
    } else {
      const other = Array.from(g.entries()).find(([id]) => id !== e.pointerId)![1]
      const d = (v: number[]) => Math.max(1, Math.hypot(v[0] - other[0], v[1] - other[1]))
      s.state.zoom = Math.max(0.65, Math.min(3, (s.state.zoom * d(next)) / d(p)))
    }
    g.set(e.pointerId, next)
    s.refresh()
  }
  return (
    <section class="studio" aria-label="模型预览">
      <div class="tools">
        {((!portrait && !simple) || expanded) && (
          <button class="glass view" aria-expanded={menu} onClick={() => setMenu(!menu)}>
            <Box size={18} />
            {views[view][0]}
            <ChevronDown size={14} />
          </button>
        )}
        <button
          class="glass circle"
          aria-label={expanded ? '退出全屏' : '全屏预览'}
          title={expanded ? '退出全屏' : '全屏预览'}
          onClick={expand}
        >
          {expanded ? <Minimize2 /> : <Expand />}
        </button>
        {menu && !portrait && (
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
        {inputs && !simulation && !failed && !art && labels && (
          <div class={'markers' + (focus ? ' focused' : '')}>
            <svg width="100%" height="100%" aria-hidden="true">
              {marked.map((k) => (
                <g key={k} data-guide={k}>
                  <path class="leader" />
                  <MeasurementTape />
                </g>
              ))}
            </svg>
            {!portrait &&
              marked.map((k, i) => (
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
      {portrait && focus && inputs && (
        <button
          class="measurement-focus"
          onClick={() => onPick(focus)}
          aria-label={'填写' + fields[focus][0]}
        >
          <span>{fields[focus][0]}</span>
          <strong>
            {inputs[focus] === undefined ? '≈ ' : ''}
            {amount(inputs[focus] ?? m[focus], unit)}
            <small> {unit}</small>
          </strong>
        </button>
      )}
      {!portrait && (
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
            {art?.coverage && (
              <button
                aria-label="显示人台"
                title="显示人台"
                aria-pressed={showBody}
                onClick={() => setShowBody(!showBody)}
              >
                <PersonStanding />
              </button>
            )}
            {inputs && !simulation && !art && !guide && (
              <button
                aria-label="尺寸标注"
                title="尺寸标注"
                aria-pressed={labels}
                onClick={() => setLabels(!labels)}
              >
                <Tags />
              </button>
            )}
            <button
              aria-label={spin ? '暂停旋转' : '自动旋转'}
              title={spin ? '暂停旋转' : '自动旋转'}
              aria-pressed={spin}
              onClick={() => {
                const s = stage.current
                if (!s) return
                s.stop()
                s.state.spin = !spin
                s.refresh()
                setSpin(!spin)
                setView(0)
              }}
            >
              {spin ? <Pause /> : <Rotate3D />}
            </button>
            <button title="复位视角" aria-label="复位视角" onClick={() => choose(0)}>
              <RotateCcw />
            </button>
          </div>
        </div>
      )}
    </section>
  )
}
