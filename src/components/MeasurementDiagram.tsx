import { useEffect, useRef, useState } from 'preact/hooks'
import { fields, type Key } from '../engine/measurements'
import type { MeshData } from '../engine/mesh'
import { Studio } from '../engine/scene'
import MeasureIcon from './MeasureIcon'
import { Expand } from 'lucide-preact'
import { projectTape } from '../engine/tape'
import { drawTape, MeasurementTape } from './MeasurementTape'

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

export default function MeasurementDiagram({
  name,
  mesh,
  reading,
  showBody,
}: {
  name: Key
  mesh: MeshData
  reading: string
  showBody: () => void
}) {
  const svg = useRef<SVGSVGElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const stage = useRef<Studio | undefined>(undefined)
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
    s.onChange = () => {
      const tape = svg.current?.querySelector<SVGGElement>('.tape')
      if (!tape) return
      const { clientWidth: w, clientHeight: h } = canvas.current!
      drawTape(
        tape,
        projectTape(
          name,
          line.map((p) => s.project(p)),
          w,
          h,
          true,
        ),
      )
    }
  }, [name, mesh])
  const label = fields[name][0]
  const placement = ['height', 'waistHeight', 'kneeHeight', 'inseam'].includes(name)
    ? 'vertical'
    : ['arm', 'upperArm', 'hand'].includes(name)
      ? 'limb'
      : 'across'
  return (
    <div class="measure-diagram">
      <canvas ref={canvas} />
      {failed ? (
        <MeasureIcon name={name} />
      ) : (
        <svg
          ref={svg}
          class="measure-overlay"
          width="100%"
          height="100%"
          role="img"
          aria-label={label + '量法示意图'}
        >
          <MeasurementTape />
        </svg>
      )}
      <div class={'measure-reading ' + placement}>
        {label}
        <strong>{reading}</strong>
      </div>
      <button
        class="see-body"
        onClick={showBody}
        aria-label="在全身模型上查看"
        title="在全身模型上查看"
      >
        <Expand size={16} />
        全身
      </button>
    </div>
  )
}
