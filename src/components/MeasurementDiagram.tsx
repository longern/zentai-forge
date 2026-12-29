import { useEffect, useRef, useState } from 'preact/hooks'
import { fields, type Key } from '../engine/measurements'
import type { MeshData } from '../engine/mesh'
import { Studio } from '../engine/scene'
import MeasureIcon from './MeasureIcon'

function view(key: Key) {
  // Vertical span (cm), yaw and pitch. Look down on the forefoot and
  // use an oblique view for width to keep the upper body out of frame.
  switch (key) {
    case 'foot':
      return [21, -Math.PI / 2, 0]
    case 'ball':
      return [31, -0.36, 0.96]
    case 'footWidth':
      return [32, 0, 1.04]
    case 'hand':
      return [33, -0.84, 0.16]
    case 'arm':
    case 'upperArm':
      return [48, -0.32, 0.08]
    case 'wrist':
      return [22, -0.42, 0.22]
    case 'bicep':
    case 'forearm':
    case 'elbow':
      return [34, -0.32, 0.23]
    case 'head':
    case 'neck':
      return [37, -0.36, 0.19]
    case 'ankle':
      return [27, -0.45, 0.19]
    case 'knee':
    case 'calf':
    case 'midThigh':
    case 'thigh':
      return [40, -0.4, 0.2]
    case 'height':
    case 'inseam':
    case 'waistHeight':
    case 'kneeHeight':
      return [60, 0, 0]
    case 'shoulder':
      return [52, 0, 0]
    default:
      return [60, -0.34, 0.2]
  }
}

function Tape({ points, name }: { points: number[][]; name: Key }) {
  if (!points.length) return null
  if (points.length === 2) {
    const [a, b] = points
    const vertical = ['height', 'waistHeight', 'kneeHeight'].includes(name)
    const x = vertical ? Math.min(a[0] - 12, name === 'kneeHeight' ? 78 : 122) : 0
    const y = name === 'foot' ? 29 : name === 'shoulder' ? -25 : 0
    return (
      <>
        {x || y
          ? points.map(([u, v]) => <line class="extension" x1={u} y1={v} x2={u + x} y2={v + y} />)
          : null}
        <line x1={a[0] + x} y1={a[1] + y} x2={b[0] + x} y2={b[1] + y} />
        {points.map(([u, v]) => (
          <circle cx={u + x} cy={v + y} r="4.5" />
        ))}
      </>
    )
  }
  // Split at the projected extremes so the far side of the tape is dashed.
  const xs = points.map((p) => p[0])
  const [a, b] = [xs.indexOf(Math.min(...xs)), xs.indexOf(Math.max(...xs))].sort((i, j) => i - j)
  const arcs = [points.slice(a, b + 1), points.slice(b).concat(points.slice(0, a + 1))]
  const depth = (arc: number[][]) => arc.reduce((s, p) => s + p[2], 0) / arc.length
  arcs.sort((u, v) => depth(v) - depth(u))
  const path = (arc: number[][]) => arc.map(([x, y]) => x + ',' + y).join(' ')
  return (
    <>
      <polyline class="far" points={path(arcs[0])} />
      <polyline class="outline" points={path(arcs[1])} />
      <polyline points={path(arcs[1])} />
    </>
  )
}

export default function MeasurementDiagram({ name, mesh }: { name: Key; mesh: MeshData }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const stage = useRef<Studio | undefined>(undefined)
  const [points, draw] = useState<number[][]>([])
  const [failed, fail] = useState(false)
  useEffect(() => {
    const el = canvas.current!
    let s: Studio
    try {
      s = new Studio(el, () => fail(true))
    } catch {
      fail(true)
      return
    }
    stage.current = s
    s.setMaterial(2)
    const observer = new ResizeObserver(() => s.setSize(el.clientWidth, el.clientHeight))
    observer.observe(el)
    return () => {
      observer.disconnect()
      s.destroy()
    }
  }, [])
  useEffect(() => {
    stage.current?.setGeometry(mesh, mesh.values.height)
  }, [mesh])
  useEffect(() => {
    const s = stage.current
    if (!s) return
    const [span, yaw, pitch] = view(name)
    const line = mesh.guides[name]
    s.frameGuide(line, span, yaw, pitch)
    s.onChange = () => draw(line.map((p) => s.project(p)))
  }, [name, mesh])
  return (
    <div class="measure-diagram" role="img" aria-label={fields[name][0] + '量法示意图'}>
      <canvas ref={canvas} />
      {failed ? (
        <MeasureIcon name={name} />
      ) : (
        <svg class="tape" width="100%" height="100%">
          <Tape name={name} points={points} />
        </svg>
      )}
    </div>
  )
}
