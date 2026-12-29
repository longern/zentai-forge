import { useEffect, useRef, useState } from 'preact/hooks'
import {
  Activity,
  Check,
  ChevronDown,
  CircleHelp,
  Ellipsis,
  Layers,
  PersonStanding,
  ScanLine,
  Trash2,
  Upload,
} from 'lucide-preact'

const steps = [
  { name: '量体建模', Icon: PersonStanding },
  { name: '导入设计', Icon: Upload },
  { name: '展开版图', Icon: Layers },
]

interface Props {
  mobile: boolean
  step: number
  lab: boolean
  guide: boolean
  busy: boolean
  go: (step: number) => void
  toggleLab: () => void
  toggleGuide: () => void
  help: () => void
  reset?: () => void
}

export default function AppHeader({
  mobile,
  step,
  lab,
  guide,
  busy,
  go,
  toggleLab,
  toggleGuide,
  help,
  reset,
}: Props) {
  const [open, setOpen] = useState<'steps' | 'tools'>()
  const header = useRef<HTMLElement>(null)
  const title = lab ? '弹力实验' : guide ? '版型对照' : steps[step].name
  useEffect(() => {
    if (!open) return
    const trigger = header.current?.querySelector<HTMLButtonElement>('[aria-expanded="true"]')
    const escape = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return
      e.stopPropagation()
      setOpen(undefined)
      trigger?.focus()
    }
    window.addEventListener('keydown', escape, true)
    return () => window.removeEventListener('keydown', escape, true)
  }, [open])
  useEffect(() => setOpen(undefined), [mobile])
  const flow = steps.map(({ name, Icon }, i) => (
    <button
      key={name}
      disabled={busy}
      onClick={() => {
        setOpen(undefined)
        go(i)
      }}
      aria-current={!lab && !guide && step === i ? 'page' : undefined}
    >
      <Icon size={18} />
      {name}
      {mobile && title === name && <Check size={17} class="checked" />}
    </button>
  ))
  const tools = [
    { name: '弹力实验', Icon: Activity, action: toggleLab, active: lab },
    { name: '版型对照', Icon: ScanLine, action: toggleGuide, active: guide },
    { name: '使用指南', Icon: CircleHelp, action: help, active: undefined },
  ].map(({ name, Icon, action, active }) => (
    <button
      key={name}
      class="support"
      title={name}
      aria-label={name}
      aria-pressed={active}
      disabled={busy && active !== undefined}
      onClick={() => {
        setOpen(undefined)
        action()
      }}
    >
      <Icon size={mobile ? 19 : 21} />
      <span>{name}</span>
      {mobile && active && <Check size={17} class="checked" />}
    </button>
  ))
  if (!mobile)
    return (
      <header class="navbar">
        <div class="brand">
          <img width="35" height="35" src="/forge.svg" alt="" />
          Zentai Forge
        </div>
        <nav aria-label="设计流程" style={{ '--step': step }}>
          {flow}
        </nav>
        <div class="nav-tools">{tools}</div>
      </header>
    )
  return (
    <header
      class="navbar mobile-header"
      ref={header}
      onFocusOut={(e) => {
        if (e.relatedTarget && !header.current?.contains(e.relatedTarget as Node)) setOpen(undefined)
      }}
    >
      <button
        class="step-title"
        aria-expanded={open === 'steps'}
        aria-label={'设计流程，' + title}
        onClick={() => setOpen(open === 'steps' ? undefined : 'steps')}
      >
        {title}
        <ChevronDown size={19} />
      </button>
      <button
        class="more"
        aria-label="更多"
        aria-expanded={open === 'tools'}
        onClick={() => setOpen(open === 'tools' ? undefined : 'tools')}
      >
        <Ellipsis size={22} />
      </button>
      {open && (
        <>
          <div class="dismiss" onClick={() => setOpen(undefined)} />
          <div
            class={'glass app-menu ' + (open === 'tools' ? 'more-menu' : 'step-menu')}
            role="group"
            aria-label={open === 'steps' ? '设计流程' : '更多操作'}
          >
            {open === 'steps' ? (
              flow
            ) : (
              <>
                {tools}
                {reset && (
                  <button
                    class="danger"
                    disabled={busy}
                    onClick={() => {
                      setOpen(undefined)
                      reset()
                    }}
                  >
                    <Trash2 size={18} />
                    清空已填尺寸
                  </button>
                )}
              </>
            )}
          </div>
        </>
      )}
    </header>
  )
}
