import { useEffect, useLayoutEffect, useRef, useState } from 'preact/hooks'
import {
  ChevronRight,
  ChevronDown,
  ChevronUp,
  ChevronLeft,
  Download,
  Minus,
  Plus,
  RotateCcw,
  Search,
  CircleX,
  Ruler,
} from 'lucide-preact'
import { common, groups, fields, invalid, keys, type Key, type Inputs } from '../engine/measurements'
import type { MeshData } from '../engine/mesh'
import { amount, type Unit } from './StudioView'
import MeasureIcon from './MeasureIcon'
import MeasurementDiagram from './MeasurementDiagram'

interface Props {
  mobile: boolean
  full: boolean
  reset: boolean
  setReset: (show: boolean) => void
  inputs: Inputs
  mesh: MeshData
  preview: (v?: Inputs) => void
  selected?: Key
  pin: (k: Key) => void
  showBody: () => void
  change: (v: Inputs) => Promise<boolean>
  unit: Unit
  setUnit: (v: Unit) => void
  focus?: Key
  pick: (k?: Key) => void
  download: () => void
  expand: () => void
  busy: boolean
  fitting: boolean
}

function Editor({
  inputs,
  mesh,
  preview,
  pin,
  showBody,
  unit,
  focus,
  pick,
  change,
  fitting,
  order,
}: Props & { focus: Key; order: Key[] }) {
  const [name, min, max, tip] = fields[focus]
  const index = order.indexOf(focus)
  const input = useRef<HTMLInputElement>(null)
  const [draft, setDraft] = useState<string>()
  const [error, setError] = useState('')
  const estimate = amount(mesh.values[focus], unit)
  const saved = inputs[focus]
  const factor = unit === 'cm' ? 1 : 2.54
  const value = draft ?? (saved === undefined ? '' : String(amount(saved, unit)))
  const numeric = Number(value.trim().replace(',', '.'))
  const step = unit === 'cm' ? 0.5 : 0.1

  useLayoutEffect(() => {
    setDraft(undefined)
    setError('')
    input.current?.blur()
  }, [focus])

  const parsed = /^\d*([.,]\d*)?$/.test(value.trim()) && Number.isFinite(numeric)
  const inRange = parsed && numeric >= amount(min, unit) && numeric <= amount(max, unit)
  const cm = Math.min(max, Math.max(min, Math.round(numeric * factor * 10) / 10))
  useEffect(() => {
    if (draft === undefined || (value.trim() && !inRange)) return
    const updated = { ...inputs }
    if (value.trim()) updated[focus] = cm
    else delete updated[focus]
    if (updated[focus] !== saved && !invalid(updated)) preview(updated)
    return () => preview(undefined)
  }, [draft, focus, inputs, preview])

  function edit(text: string) {
    setDraft(text)
    setError('')
  }
  function adjust(direction: number) {
    const base = value && Number.isFinite(numeric) ? numeric : estimate
    edit(
      String(
        Math.max(
          amount(min, unit),
          Math.min(amount(max, unit), Number((base + direction * step).toFixed(1))),
        ),
      ),
    )
  }
  async function finish(next?: Key, clear = false) {
    if (fitting) return
    if (clear || draft !== undefined) {
      const updated = { ...inputs }
      if (clear || !value.trim()) delete updated[focus]
      else {
        if (!parsed) return setError('请输入有效的数字')
        // Allow the rounded, displayed inch equivalents of both limits.
        if (!inRange)
          return setError(
            '请输入 ' + amount(min, unit) + '–' + amount(max, unit) + ' ' + unit + ' 之间的数值',
          )
        updated[focus] = cm
      }
      const message = invalid(updated)
      if (message) return setError(message)
      if (!(await change(updated))) return setError('与其他尺寸不匹配，请检查测量位置和数值。')
    }
    if (!next) pin(focus)
    pick(next)
  }
  return (
    <div class="measure-editor">
      <header>
        <button onClick={() => pick()} disabled={fitting}>
          取消
        </button>
        <h2>{name}</h2>
        <button onClick={() => finish()} disabled={fitting}>
          完成
        </button>
      </header>
      <div class="panel-scroll">
        <MeasurementDiagram
          name={focus}
          mesh={mesh}
          showBody={showBody}
          reading={
            !value.trim() ? '≈ ' + estimate + ' ' + unit : inRange ? amount(cm, unit) + ' ' + unit : '—'
          }
        />
        <p class="measure-tip">{tip}</p>
        <div class="entry-block">
          <div class="entry">
            <button aria-label={'减小' + name} onClick={() => adjust(-1)}>
              <Minus />
            </button>
            <label>
              <input
                ref={input}
                id={'measure-' + focus}
                aria-label={name}
                inputMode="decimal"
                autoComplete="off"
                enterKeyHint="done"
                spellcheck={false}
                value={value}
                placeholder={'≈ ' + estimate}
                onFocus={(e) => e.currentTarget.select()}
                onInput={(e) => edit(e.currentTarget.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault()
                    finish()
                  }
                }}
              />
              {unit}
            </label>
            <button aria-label={'增加' + name} onClick={() => adjust(1)}>
              <Plus />
            </button>
          </div>
          {error && (
            <p role="alert" class="error">
              {error}
            </p>
          )}
          {saved === undefined ? (
            <p class="estimate-note">留空时根据其他尺寸自动估算</p>
          ) : (
            <button class="automatic" disabled={fitting} onClick={() => finish(undefined, true)}>
              <RotateCcw size={15} />
              恢复自动估算
            </button>
          )}
        </div>
      </div>
      {order.length > 1 && (
        <footer>
          <button
            disabled={index <= 0 || fitting}
            aria-label="上一项"
            onClick={() => finish(order[index - 1])}
          >
            <ChevronLeft size={19} /> {index > 0 ? fields[order[index - 1]][0] : '上一项'}
          </button>
          <span>
            {index + 1} / {order.length}
          </span>
          <button
            disabled={index >= order.length - 1 || fitting}
            aria-label="下一项"
            onClick={() => finish(order[index + 1])}
          >
            {index < order.length - 1 ? fields[order[index + 1]][0] : '下一项'}{' '}
            <ChevronRight size={19} />
          </button>
        </footer>
      )}
    </div>
  )
}

export function Inspector(props: Props) {
  const { inputs, mesh, change, unit, setUnit, focus, pick, download, expand, busy, fitting } = props
  const [tab, setTab] = useState(0)
  const [search, searchFor] = useState('')
  const { mobile, reset, setReset, selected } = props
  const filter = search.trim().toLowerCase()
  const filled = keys.filter((k) => inputs[k] !== undefined)
  const sections: [string, Key[]][] =
    tab === 0
      ? [['常用', common]]
      : groups.map(([title, items]) => [
          title,
          items.filter((k) =>
            tab === 2
              ? inputs[k] !== undefined
              : [fields[k][0], k.toLowerCase(), title].some((s) => s.includes(filter)),
          ),
        ])
  const order = sections.flatMap(([, items]) => items)
  // Keep the list mounted to preserve the scroll position when returning.
  const list = useRef<HTMLDivElement>(null)
  // A pull up from the short list opens the searchable directory. Explicit
  // tab choices remain available while the sheet is already open.
  useLayoutEffect(() => {
    if (mobile && props.full && tab === 0) select(1)
  }, [props.full])
  // Keep the pinned row visible as the sheet shrinks after Done. Use the
  // scroll container only, so this never moves the page under the keyboard.
  useLayoutEffect(() => {
    const box = list.current
    if (!box || focus || !props.selected || props.full) return
    const row = box.querySelector<HTMLElement>('[aria-current="true"]')
    if (!row) return
    const observer = new ResizeObserver(() => {
      const bounds = box.getBoundingClientRect()
      const item = row.getBoundingClientRect()
      if (bounds.height < item.height || box.closest('.peek, [data-dragging]')) return
      const top = bounds.top + (tab === 0 ? 0 : Math.min(35, Math.max(0, bounds.height - item.height)))
      if (item.bottom > bounds.bottom) box.scrollTop += item.bottom - bounds.bottom
      else if (item.top < top) box.scrollTop -= top - item.top
    })
    observer.observe(box)
    return () => observer.disconnect()
  }, [focus, props.selected, tab, props.full])
  // Mobile Safari keeps the layout viewport tall while the keyboard covers
  // it. Keep Done, the focused field and the next-item control reachable.
  useLayoutEffect(() => {
    const viewport = window.visualViewport
    const app = list.current?.closest<HTMLElement>('.app')
    if (!viewport || !app) return
    const update = () => {
      const keyboard = viewport.scale === 1 && window.innerHeight - viewport.height > 100
      app.toggleAttribute('data-keyboard', keyboard)
      if (keyboard) app.style.setProperty('--visible-height', viewport.height + 'px')
    }
    update()
    viewport.addEventListener('resize', update)
    return () => {
      viewport.removeEventListener('resize', update)
      app.removeAttribute('data-keyboard')
      app.style.removeProperty('--visible-height')
    }
  }, [])
  function select(t: number) {
    if (t !== 0) expand()
    setTab(t)
    searchFor('')
    if (list.current) list.current.scrollTop = 0
  }
  return (
    <>
      <div class="measure-list" hidden={!!focus}>
        <header class="panel-title">
          <h1>身体尺寸</h1>
          {mobile ? (
            <>
              <label class="unit-picker">
                {unit}
                <ChevronDown size={14} />
                <select
                  aria-label="尺寸单位"
                  value={unit}
                  onChange={(e) => setUnit(e.currentTarget.value as Unit)}
                >
                  <option value="cm">厘米 (cm)</option>
                  <option value="in">英寸 (in)</option>
                </select>
              </label>
              <span class="peek-reading">
                {selected ? (
                  <>
                    {fields[selected][0]}{' '}
                    <strong>
                      {inputs[selected] === undefined && '≈ '}
                      {amount(inputs[selected] ?? mesh.values[selected], unit)} {unit}
                    </strong>
                  </>
                ) : (
                  '已填 ' + filled.length + ' / ' + keys.length
                )}
                <ChevronUp size={16} />
              </span>
            </>
          ) : (
            <div class="units" aria-label="单位">
              {(['cm', 'in'] as const).map((u) => (
                <button key={u} aria-pressed={unit === u} onClick={() => setUnit(u)}>
                  {u}
                </button>
              ))}
            </div>
          )}
        </header>
        <div class="measure-tabs" role="group" aria-label="尺寸筛选" style={{ '--tab': tab }}>
          {['常用', '全部 ' + keys.length, '已填 ' + filled.length].map((label, i) => (
            <button key={i} aria-pressed={tab === i} onClick={() => select(i)}>
              {label}
            </button>
          ))}
        </div>
        {tab === 1 && (
          <div class="measure-search">
            <Search size={18} />
            <input
              type="search"
              aria-label="搜索尺寸"
              placeholder="搜索尺寸或部位"
              onFocus={expand}
              value={search}
              onInput={(e) => {
                searchFor(e.currentTarget.value)
                if (list.current) list.current.scrollTop = 0
              }}
            />
            {search && (
              <button aria-label="清除搜索" onClick={() => searchFor('')}>
                <CircleX size={18} />
              </button>
            )}
          </div>
        )}
        <div ref={list} class="panel-scroll measure-scroll">
          {sections.map(
            ([title, items]) =>
              items.length > 0 && (
                <section key={title}>
                  {tab !== 0 && <h2>{title}</h2>}
                  {items.map((k) => {
                    const label = fields[k][0]
                    const shown = amount(inputs[k] ?? mesh.values[k], unit)
                    const auto = inputs[k] === undefined
                    return (
                      <button
                        class="measure-row"
                        aria-current={props.selected === k ? 'true' : undefined}
                        key={k}
                        onClick={() => pick(k)}
                        disabled={busy}
                        aria-label={label + '，' + (auto ? '自动估算' : '已填写') + shown + ' ' + unit}
                      >
                        <MeasureIcon name={k} />
                        {label}
                        <span class={auto ? 'estimated' : ''}>
                          {auto && '≈ '}
                          {shown} <small>{unit}</small>
                        </span>
                        <ChevronRight size={16} />
                      </button>
                    )
                  })}
                </section>
              ),
          )}
          {!order.length && (
            <div class="measure-empty">
              {tab === 2 ? <Ruler /> : <Search />}
              <h2>{tab === 2 ? '还没有填写尺寸' : '未找到相关尺寸'}</h2>
              <button onClick={() => select(tab === 2 ? 0 : 1)}>
                {tab === 2 ? '查看常用尺寸' : '清除搜索'}
              </button>
            </div>
          )}
          {mobile && order.length > 0 && <p class="estimate-key">≈ 表示自动估算</p>}
          {tab === 0 && (
            <button class="all-sizes" onClick={() => select(1)}>
              查看全部 {keys.length} 项<ChevronRight size={16} />
            </button>
          )}
        </div>
        <footer class="actions">
          {!mobile && (
            <div class="measure-notes">
              <span>≈ 表示自动估算</span>
              {filled.length > 0 && <button onClick={() => setReset(true)}>清空已填尺寸</button>}
            </div>
          )}
          <button class="primary" onClick={download} disabled={busy || fitting}>
            <Download size={20} />
            {busy ? '正在生成…' : '下载标准 GLB'}
          </button>
        </footer>
      </div>
      {focus && <Editor {...props} focus={focus} order={order.includes(focus) ? order : common} />}
      {reset && (
        <div class="shade" onClick={() => setReset(false)}>
          <div
            class="dialog"
            role="alertdialog"
            aria-modal="true"
            aria-label="清空已填尺寸"
            onClick={(e) => e.stopPropagation()}
          >
            <h2>清空已填尺寸？</h2>
            <p>本机已填的 {filled.length} 项尺寸将恢复为自动估算。</p>
            <div>
              <button autoFocus onClick={() => setReset(false)}>
                取消
              </button>
              <button
                class="danger"
                onClick={async () => {
                  if (await change({})) {
                    setReset(false)
                    select(0)
                  }
                }}
              >
                清空
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  )
}
