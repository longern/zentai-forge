import type { ComponentChildren } from 'preact'
import { createPortal } from 'preact/compat'
import { useLayoutEffect, useRef } from 'preact/hooks'
import { settleSheet } from './sheet'

interface Props {
  label: string
  open: boolean
  expanded: boolean
  onDismiss: () => void
  onClosed: () => void
  children: ComponentChildren
}

// Leave the original page and its scroll containers in place. Keep the
// dialog in the top layer (and the page inert) until the exit has finished.
export default function ModalSheet({
  label,
  open,
  expanded,
  onDismiss,
  onClosed,
  children,
}: Props) {
  const ref = useRef<HTMLDialogElement>(null)
  const drag = useRef<
    { id: number; start: number; last: number; time: number; speed: number } | undefined
  >(undefined)

  useLayoutEffect(() => {
    const sheet = ref.current!
    const viewport = window.visualViewport
    const fit = () => {
      const keyboard = !!viewport && viewport.scale === 1 && innerHeight - viewport.height > 100
      sheet.toggleAttribute('data-keyboard', keyboard)
      if (keyboard) {
        sheet.style.setProperty('--visible-height', viewport.height + 'px')
        sheet.style.bottom = Math.max(0, innerHeight - viewport.height - viewport.offsetTop) + 'px'
      } else {
        sheet.style.removeProperty('--visible-height')
        sheet.style.removeProperty('bottom')
      }
    }
    fit()
    viewport?.addEventListener('resize', fit)
    viewport?.addEventListener('scroll', fit)
    sheet.showModal()
    // Resolve both starting styles before introducing the open state.
    getComputedStyle(sheet, '::backdrop').opacity
    sheet.getBoundingClientRect()
    sheet.dataset.presented = ''
    return () => {
      viewport?.removeEventListener('resize', fit)
      viewport?.removeEventListener('scroll', fit)
      if (sheet.open) sheet.close()
    }
  }, [])

  useLayoutEffect(() => {
    if (!open) return
    // Announce the current view without focusing a number field or
    // presenting a focus ring on Cancel when the sheet slides in.
    ref.current?.querySelector<HTMLElement>('[tabindex="-1"]')?.focus({ preventScroll: true })
  }, [label])

  useLayoutEffect(() => {
    if (open) return
    let current = true
    const sheet = ref.current!
    const active = document.activeElement
    if (active instanceof HTMLInputElement && sheet.contains(active)) active.blur()
    delete sheet.dataset.presented
    delete sheet.dataset.dragging
    // Also handles reduced motion (no CSS transitions) and interrupted drags.
    const motion = sheet
      .getAnimations({ subtree: true })
      .filter((animation) => (animation.effect as KeyframeEffect | null)?.target === sheet)
      .map((animation) => animation.finished)
    Promise.allSettled(motion).then(() => {
      if (!current) return
      sheet.close()
      onClosed()
    })
    return () => {
      current = false
    }
  }, [open])

  function release(e: PointerEvent) {
    const d = drag.current
    if (!d || d.id !== e.pointerId) return
    drag.current = undefined
    const sheet = ref.current!
    const speed = e.timeStamp - d.time < 90 ? d.speed : 0
    const close =
      e.type === 'pointerup' &&
      d.last - d.start >= 10 &&
      settleSheet('full', d.start - d.last, -speed, sheet.clientHeight, false) !== 'full'
    delete sheet.dataset.dragging
    sheet.style.removeProperty('--pull')
    sheet.style.removeProperty('--dim')
    if (close) onDismiss()
  }

  return createPortal(
    <dialog
      ref={ref}
      class="modal-sheet"
      aria-label={label}
      data-expanded={expanded || undefined}
      onCancel={(e) => {
        e.preventDefault()
        if (open) onDismiss()
      }}
      onClick={(e) => {
        const sheet = e.currentTarget
        if (!open || e.target !== sheet) return
        const r = sheet.getBoundingClientRect()
        if (e.clientY < r.top || e.clientX < r.left || e.clientX > r.right) onDismiss()
      }}
      onPointerDown={(e) => {
        if (!open || expanded || !e.isPrimary || e.button !== 0) return
        const el = e.target as Element
        if (!el.closest('.sheet-pull, header') || el.closest('button')) return
        drag.current = {
          id: e.pointerId,
          start: e.clientY,
          last: e.clientY,
          time: e.timeStamp,
          speed: 0,
        }
        e.currentTarget.setPointerCapture(e.pointerId)
      }}
      onPointerMove={(e) => {
        const d = drag.current
        if (!d || d.id !== e.pointerId) return
        const sheet = e.currentTarget
        if (e.timeStamp > d.time) d.speed = (e.clientY - d.last) / (e.timeStamp - d.time)
        d.last = e.clientY
        d.time = e.timeStamp
        const pull = Math.max(0, e.clientY - d.start)
        sheet.dataset.dragging = ''
        sheet.style.setProperty('--pull', pull + 'px')
        sheet.style.setProperty('--dim', String(Math.max(0, 1 - pull / sheet.clientHeight)))
      }}
      onPointerUp={release}
      onPointerCancel={release}
      onLostPointerCapture={release}
    >
      <div class="sheet-pull" aria-hidden="true" />
      {children}
    </dialog>,
    document.body,
  )
}
