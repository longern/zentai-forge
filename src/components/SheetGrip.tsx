import { useRef } from 'preact/hooks'
import { settleSheet, type Detent } from './sheet'

interface Props {
  value: Detent
  change: (value: Detent) => void
  canPeek: boolean
}

export default function SheetGrip({ value, change, canPeek }: Props) {
  const drag = useRef<
    | {
        panel: HTMLElement
        pointer: number
        start: number
        initial: number
        y: number
        time: number
        velocity: number
        moved: boolean
      }
    | undefined
  >(undefined)
  const skipClick = useRef(false)
  function stop(e: PointerEvent) {
    const d = drag.current
    if (!d || d.pointer !== e.pointerId) return
    drag.current = undefined
    d.panel.removeAttribute('data-dragging')
    d.panel.style.removeProperty('height')
    if (e.type !== 'pointerup' || !d.moved) return
    skipClick.current = true
    change(
      settleSheet(
        value,
        d.start - e.clientY,
        e.timeStamp - d.time < 90 ? d.velocity : 0,
        d.panel.parentElement!.clientHeight,
        canPeek,
      ),
    )
  }
  return (
    <button
      class="grip"
      aria-label={value === 'full' ? '收起面板' : value === 'peek' ? '展开身体尺寸' : '展开面板'}
      aria-expanded={value === 'full'}
      onPointerDown={(e) => {
        if (!e.isPrimary || e.button !== 0) return
        const panel = e.currentTarget.closest<HTMLElement>('.panel')!
        skipClick.current = false
        drag.current = {
          panel,
          pointer: e.pointerId,
          start: e.clientY,
          initial: panel.getBoundingClientRect().height,
          y: e.clientY,
          time: e.timeStamp,
          velocity: 0,
          moved: false,
        }
        e.currentTarget.setPointerCapture(e.pointerId)
      }}
      onPointerMove={(e) => {
        const d = drag.current
        if (!d || d.pointer !== e.pointerId) return
        const travel = d.start - e.clientY
        if (!d.moved && Math.abs(travel) < 6) return
        d.moved = true
        const elapsed = e.timeStamp - d.time
        if (elapsed > 0) {
          d.velocity = (d.y - e.clientY) / elapsed
          d.y = e.clientY
          d.time = e.timeStamp
        }
        d.panel.setAttribute('data-dragging', '')
        d.panel.style.height = d.initial + travel + 'px'
      }}
      onPointerUp={stop}
      onPointerCancel={stop}
      onLostPointerCapture={stop}
      onClick={(e) => {
        if (!skipClick.current || !e.detail) change(value === 'medium' ? 'full' : 'medium')
        skipClick.current = false
      }}
      onKeyDown={(e) => {
        if (e.key === 'ArrowUp') change(value === 'peek' ? 'medium' : 'full')
        else if (e.key === 'ArrowDown') change(value === 'full' || !canPeek ? 'medium' : 'peek')
        else return
        e.preventDefault()
      }}
    >
      <i />
    </button>
  )
}
