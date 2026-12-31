import { useRef } from 'preact/hooks'
import type { Unit } from './StudioView'

interface Props {
  name: string
  unit: Unit
  value: number
  min: number
  max: number
  step: number
  edit: (text: string) => void
}

// One division is the same increment as the +/- buttons. The ruler follows
// the finger, while the reading stays under the stationary centre line.
const spacing = 10

export default function MeasureRuler({ name, unit, value, min, max, step, edit }: Props) {
  const drag = useRef<{ pointer: number; x: number; start: number; moved: boolean } | undefined>(
    undefined,
  )
  const center = value / step
  const ticks = []
  for (let i = Math.round(center) - 40; i <= Math.round(center) + 40; i++) {
    const n = Number((i * step).toFixed(1))
    if (n < min || n > max) continue
    const major = i % 10 === 0
    ticks.push(
      <i
        key={i}
        class={major ? 'major' : i % (unit === 'cm' ? 2 : 5) === 0 ? 'regular' : ''}
        style={{ transform: 'translateX(' + (i - center) * spacing + 'px)' }}
      >
        {major && <span>{n}</span>}
      </i>,
    )
  }
  function set(n: number) {
    const v = Math.min(max, Math.max(min, Number(n.toFixed(1))))
    if (v !== value) edit(String(v))
  }
  return (
    <div
      class="measure-ruler"
      role="slider"
      tabIndex={0}
      aria-label={'滑动调整' + name}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={value}
      aria-valuetext={value + ' ' + unit}
      onPointerDown={(e) => {
        if (!e.isPrimary || e.button !== 0) return
        e.currentTarget.setPointerCapture(e.pointerId)
        drag.current = { pointer: e.pointerId, x: e.clientX, start: center, moved: false }
      }}
      onPointerMove={(e) => {
        const d = drag.current
        if (!d || d.pointer !== e.pointerId) return
        const delta = d.x - e.clientX
        if (!d.moved && Math.abs(delta) < 4) return
        d.moved = true
        set(Math.round(d.start + delta / spacing) * step)
      }}
      onPointerUp={(e) => {
        const d = drag.current
        if (!d || d.pointer !== e.pointerId) return
        if (!d.moved) {
          const box = e.currentTarget.getBoundingClientRect()
          const delta = e.clientX - box.left - box.width / 2
          if (Math.abs(delta) > spacing / 2) set(Math.round(center + delta / spacing) * step)
        }
        drag.current = undefined
      }}
      onLostPointerCapture={() => (drag.current = undefined)}
      onKeyDown={(e) => {
        if (e.key === 'Home') set(min)
        else if (e.key === 'End') set(max)
        else if (e.key === 'ArrowRight' || e.key === 'ArrowUp') set(value + step)
        else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') set(value - step)
        else return
        e.preventDefault()
      }}
    >
      <div aria-hidden="true">{ticks}</div>
    </div>
  )
}
