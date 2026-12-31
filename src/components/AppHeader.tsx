import { useEffect, useRef, useState } from 'preact/hooks'
import {
  Activity,
  ChevronLeft,
  CircleHelp,
  Ellipsis,
  ScanLine,
  Trash2,
  PawPrint,
  FileDown,
  FileImage,
} from 'lucide-preact'
import { titles, type Page } from './flow'

interface Props {
  mobile: boolean
  page: Page
  previous?: Page
  lab: boolean
  guide: boolean
  busy: boolean
  confirmed: boolean
  download?: () => void
  back: () => void
  toggleLab: () => void
  toggleGuide: () => void
  help: () => void
  example?: () => void
  guideFile?: () => void
  original?: () => void
  reset?: () => void
}
export default function AppHeader({
  mobile,
  page,
  previous,
  lab,
  guide,
  busy,
  confirmed,
  download,
  back,
  toggleLab,
  toggleGuide,
  help,
  example,
  guideFile,
  original,
  reset,
}: Props) {
  const [open, menu] = useState(false)
  const header = useRef<HTMLElement>(null)
  const root = page === 'body' && !lab && !guide
  const title = lab ? '弹力实验' : guide ? '版型对照' : titles[page]
  const prior = lab || guide ? page : previous
  const label = prior ? titles[prior] : ''
  useEffect(() => {
    menu(false)
  }, [page, mobile, lab, guide])
  useEffect(() => {
    if (!open) return
    const escape = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return
      e.stopPropagation()
      menu(false)
      header.current?.querySelector<HTMLButtonElement>('.more')?.focus()
    }
    window.addEventListener('keydown', escape, true)
    return () => window.removeEventListener('keydown', escape, true)
  }, [open])
  const tools = [
    { name: '使用指南', Icon: CircleHelp, action: help },
    { name: '试用哈士奇示例', Icon: PawPrint, action: example },
    { name: '下载 UV 模板', Icon: FileDown, action: guideFile },
    { name: '下载设计文件', Icon: FileImage, action: original },
    { name: '版型对照', Icon: ScanLine, action: !lab && !guide ? toggleGuide : undefined },
    { name: '弹力实验', Icon: Activity, action: !lab && !guide ? toggleLab : undefined },
    { name: '清空尺寸和版型', Icon: Trash2, action: reset, danger: true },
  ]
  return (
    <header
      class={'navbar flow-header' + (mobile ? ' mobile-header' : '')}
      ref={header}
      onFocusOut={(e) => {
        if (e.relatedTarget && !header.current?.contains(e.relatedTarget as Node)) menu(false)
      }}
    >
      {root ? (
        !mobile && (
          <div class="brand">
            <img width="32" height="32" src="/forge.svg" alt="" />
            Zentai Forge
          </div>
        )
      ) : (
        <button class="flow-back" onClick={back} aria-label={'返回' + label}>
          <ChevronLeft size={26} strokeWidth={2.5} />
          <span>{label}</span>
        </button>
      )}
      {(!root || mobile) && (
        <h1 class="flow-title" key={title}>
          {title}
        </h1>
      )}
      <button class="more" aria-expanded={open} aria-label="更多" onClick={() => menu(!open)}>
        <Ellipsis size={22} />
      </button>
      {mobile && root && download && (
        <button
          class="next-model"
          disabled={busy}
          aria-busy={busy}
          aria-label={confirmed ? '继续上传设计' : '确认并下载标准 GLB'}
          onClick={download}
        >
          {confirmed ? '上传设计' : '下载模型'}
        </button>
      )}
      {open && (
        <>
          <div class="dismiss" onClick={() => menu(false)} />
          <div class="glass app-menu more-menu" role="group" aria-label="更多操作">
            {tools.map(
              ({ name, Icon, action, danger }) =>
                action && (
                  <button
                    key={name}
                    class={danger ? 'danger' : 'support'}
                    disabled={busy && action !== help}
                    onClick={() => {
                      menu(false)
                      action()
                    }}
                  >
                    {name}
                    <Icon size={18} />
                  </button>
                ),
            )}
          </div>
        </>
      )}
    </header>
  )
}
