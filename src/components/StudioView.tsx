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
} from 'lucide-preact'
import { Studio, finishes, initialYaw } from '../engine/scene'
import type { MeshData } from '../engine/mesh'
import { fields, type Key, type Measures, type Inputs } from '../engine/measurements'
import type { Artwork } from '../engine/art'
export type Unit = 'cm' | 'in'
export const amount = (v: number, unit: Unit) => Number((unit === 'cm' ? v : v / 2.54).toFixed(1))
interface Props {
  m: Measures
  inputs?: Inputs
  mesh: MeshData
  art?: Artwork
  unit: Unit
  focus?: Key
  onPick: (k: Key) => void
  guideYaw?: number
  simulation?: boolean
  field?: Field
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
const tags: Key[] = ['head', 'chest', 'waist', 'hip']
export default function StudioView({
  m,
  inputs,
  mesh,
  art,
  unit,
  focus,
  onPick,
  expanded,
  expand,
  guideYaw,
  simulation,
  field,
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
  const details = useRef({ m, mesh, focus })
  details.current = { m, mesh, focus }
  const marked = focus ? [focus] : tags
  function align() {
    const s = stage.current,
      host = main.current
    if (!s || !host) return
    const { mesh, m } = details.current
    const w = host.clientWidth,
      h = host.clientHeight
    const facing = Math.cos(s.state.yaw)
    const hide =
      gesture.current.size > 0 || s.state.spin || s.state.zoom > 1.2 || facing < 0.54 || h < 120
    host.classList.toggle('turning', hide)
    host.classList.add('ready')
    const h1 = s.project([0, 0, 0])[1],
      h2 = s.project([0, m.height, 0])[1]
    host.style.setProperty('--feet', h1 + 'px')
    host.style.setProperty('--floor-width', (h1 - h2) * 0.62 + 'px')
    host.querySelectorAll<HTMLElement>('[data-marker]').forEach((el) => {
      const k = el.dataset.marker as Key
      const line = mesh.guides[k]
      if (!line) return
      const side = Number(el.dataset.side)
      const sorted = line.map((p) => s.project(p)).sort((a, b) => (a[0] - b[0]) * side)
      const tape = host.querySelector('[data-tape]')
      if (tape) {
        const contour = line.map((p) => s.project(p).slice(0, 2).join(','))
        tape.setAttribute('d', 'M' + contour.join('L') + (contour.length > 2 ? 'Z' : ''))
      }
      const [x, y] = k === 'height' ? s.project([0, m.height * 0.96, 0]) : sorted.at(-1)!
      const endX = w * 0.5 + side * Math.min(w * 0.46, Math.max(h * 0.443, 155))
      // On short phone screens give each side two separate label slots,
      // keeping the first row clear of the view and full-screen controls.
      const lowerSlot = k === 'hip' || k === 'waist'
      const endY = Math.max(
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
      const end = startX(el, side, endX)
      el.style.transform = 'translate(' + end + 'px,' + (endY - el.offsetHeight / 2) + 'px)'
      const tx = side === 1 ? end - 6 : end + el.offsetWidth + 6
      const lineEl = host.querySelector('[data-guide="' + k + '"]')
      const ex = x + side * 20
      lineEl
        ?.querySelector('path')
        ?.setAttribute('d', 'M' + x + ' ' + y + ' L' + ex + ' ' + endY + ' L' + tx + ' ' + endY)
      lineEl?.querySelector('circle')?.setAttribute('cx', String(x))
      lineEl?.querySelector('circle')?.setAttribute('cy', String(y))
    })
    function startX(el: HTMLElement, side: number, endX: number) {
      return Math.max(7, Math.min(w - 7 - el.offsetWidth, side === 1 ? endX - el.offsetWidth : endX))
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
    stage.current?.setGeometry(mesh, m.height, field)
    setSample('')
  }, [mesh, field])
  useEffect(() => {
    stage.current?.setMaterial(color, art)
  }, [color, art])
  useEffect(() => {
    stage.current?.refresh()
  }, [labels, focus, unit, art])
  const priorGuide = useRef(false)
  useEffect(() => {
    if (guideYaw !== undefined) {
      setSpin(false)
      setView(0)
      stage.current?.animate(guideYaw, 1, guideYaw === 2.65 ? -0.7 : 0.045)
      priorGuide.current = true
    } else if (priorGuide.current) {
      priorGuide.current = false
      choose(0)
    }
  }, [guideYaw])
  function choose(i: number) {
    setSpin(false)
    setMenu(false)
    setView(i)
    stage.current?.animate(views[i][1])
  }
  const [sample, setSample] = useState('')
  const touch = useRef<[number, number] | null>(null)
  function end(e: PointerEvent) {
    if (
      field &&
      touch.current &&
      e.type === 'pointerup' &&
      Math.hypot(e.clientX - touch.current[0], e.clientY - touch.current[1]) < 5
    ) {
      const box = canvas.current!.getBoundingClientRect()
      const face = stage.current?.pick(e.clientX - box.left, e.clientY - box.top)
      setSample(face == null ? '' : field.sample(face))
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
      s.state.pitch = Math.max(-0.75, Math.min(0.75, s.state.pitch + (next[1] - p[1]) * 0.006))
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
        <button class="glass view" aria-expanded={menu} onClick={() => setMenu(!menu)}>
          <Box size={18} />
          {views[view][0]}
          <ChevronDown size={14} />
        </button>
        <button
          class="glass circle"
          aria-label={expanded ? '退出全屏' : '全屏预览'}
          title={expanded ? '退出全屏' : '全屏预览'}
          onClick={expand}
        >
          {expanded ? <Minimize2 /> : <Expand />}
        </button>
        {menu && (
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
        <div class="floor">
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
        {failed && (
          <div class="webglError">无法启动 3D 预览，请启用 WebGPU 或 WebGL 2。仍可下载模型。</div>
        )}
        {sample && (
          <button class="sample-readout glass" onClick={() => setSample('')}>
            {sample}
          </button>
        )}
        {!simulation && !failed && !art && labels && (
          <div class="markers">
            <svg width="100%" height="100%" aria-hidden="true">
              {focus && <path data-tape="" />}
              {marked.map((k) => (
                <g key={k} data-guide={k}>
                  <path />
                  <circle r="4.5" />
                </g>
              ))}
            </svg>
            {marked.map((k, i) => (
              <button
                class={'marker ' + (focus === k ? 'selected' : '')}
                key={k}
                data-side={i % 2 ? -1 : 1}
                data-marker={k}
                onClick={() => {
                  if (!expanded) onPick(k)
                  else setLabels(false)
                }}
              >
                <span>{fields[k][0]}</span>
                <strong>
                  {inputs && inputs[k] === undefined && '≈ '}
                  {amount(inputs?.[k] ?? m[k], unit)} <small>{unit}</small>
                </strong>
              </button>
            ))}
          </div>
        )}
      </div>
      <div class="bottom-tools">
        {legend}
        {!simulation && !art && (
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
          {!simulation && !art && (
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
    </section>
  )
}
