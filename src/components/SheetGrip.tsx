import { useEffect, useRef } from 'preact/hooks'
import { settleSheet, type Detent } from './sheet'

interface Props {
  value: Detent
  change: (value: Detent) => void
  canPeek: boolean
}

function dragSheet(panel: HTMLElement, start: number, time: number) {
  const initial = panel.getBoundingClientRect().height
  let last = start,
    velocity = 0,
    moved = false
  return {
    move(y: number, now: number) {
      const travel = start - y
      if (!moved && Math.abs(travel) < 6) return
      if (now > time) velocity = (last - y) / (now - time)
      last = y
      time = now
      moved = true
      panel.setAttribute('data-dragging', '')
      panel.style.height = initial + travel + 'px'
    },
    finish() {
      panel.removeAttribute('data-dragging')
      panel.style.removeProperty('height')
    },
    destination(now: number, current: Detent, peek: boolean) {
      if (!moved) return
      return settleSheet(
        current,
        start - last,
        now - time < 90 ? velocity : 0,
        panel.parentElement!.clientHeight,
        peek,
      )
    },
  }
}

export default function SheetGrip({ value, change, canPeek }: Props) {
  const grip = useRef<HTMLButtonElement>(null)
  const drag = useRef<{ pointer: number; sheet: ReturnType<typeof dragSheet> } | undefined>(
    undefined,
  )
  const skipClick = useRef(false)

  function stop(e: PointerEvent) {
    const d = drag.current
    if (!d || d.pointer !== e.pointerId) return
    drag.current = undefined
    d.sheet.finish()
    if (e.type !== 'pointerup') return
    const next = d.sheet.destination(e.timeStamp, value, canPeek)
    if (next) {
      skipClick.current = true
      change(next)
    }
  }

  // On phones a swipe can start on the measurements, not just the grabber.
  // Keep the browser's native scrolling and momentum when the sheet is fully
  // open or the list has scrolled. Never take over search, picking units,
  // multi-touch, or an ordinary tap on a row.
  useEffect(() => {
    if (!canPeek) return
    const handle = grip.current!
    const panel = handle.closest<HTMLElement>('.panel')!
    let candidate: { y: number; x: number; time: number } | undefined
    let active: ReturnType<typeof dragSheet> | undefined
    function cancel() {
      active?.finish()
      active = candidate = undefined
    }
    function start(e: TouchEvent) {
      cancel()
      if (e.touches.length !== 1 || !handle.offsetHeight || panel.closest('[data-keyboard]')) return
      const target = e.target as Element
      if (!target.closest('.measure-scroll, .measure-tabs')) return
      const list = target.closest('.measure-scroll')
      if (list && list.scrollTop > 1 && value === 'full') return
      candidate = { y: e.touches[0].clientY, x: e.touches[0].clientX, time: e.timeStamp }
    }
    function move(e: TouchEvent) {
      if (!candidate || !e.cancelable || e.touches.length !== 1) return cancel()
      const { clientX: x, clientY: y } = e.touches[0]
      if (!active) {
        const travel = candidate.y - y
        if (Math.abs(travel) < 6) return
        if (Math.abs(travel) < Math.abs(candidate.x - x)) return cancel()
        if (value === 'full' && travel > 0) return cancel()
        const list = (e.target as Element).closest('.measure-scroll')
        if (list && list.scrollTop > 1 && travel < 0) return cancel()
        active = dragSheet(panel, candidate.y, candidate.time)
      }
      e.preventDefault()
      active.move(y, e.timeStamp)
    }
    function end(e: TouchEvent) {
      const next = active?.destination(e.timeStamp, value, canPeek)
      cancel()
      if (next) change(next)
    }
    panel.addEventListener('touchstart', start, { passive: true })
    panel.addEventListener('touchmove', move, { passive: false })
    panel.addEventListener('touchend', end)
    panel.addEventListener('touchcancel', cancel)
    return () => {
      cancel()
      panel.removeEventListener('touchstart', start)
      panel.removeEventListener('touchmove', move)
      panel.removeEventListener('touchend', end)
      panel.removeEventListener('touchcancel', cancel)
    }
  }, [value, canPeek, change])
  useEffect(() => () => drag.current?.sheet.finish(), [])

  return (
    <button
      ref={grip}
      class="grip"
      aria-label={value === 'full' ? '收起面板' : value === 'peek' ? '展开身体尺寸' : '展开面板'}
      aria-expanded={value === 'full'}
      onPointerDown={(e) => {
        if (!e.isPrimary || e.button !== 0) return
        const panel = e.currentTarget.closest<HTMLElement>('.panel')!
        skipClick.current = false
        drag.current = { pointer: e.pointerId, sheet: dragSheet(panel, e.clientY, e.timeStamp) }
        e.currentTarget.setPointerCapture(e.pointerId)
      }}
      onPointerMove={(e) => {
        const d = drag.current
        if (d?.pointer === e.pointerId) d.sheet.move(e.clientY, e.timeStamp)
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
