import { useEffect, useLayoutEffect, useRef, useState } from 'preact/hooks'
import type { Ref } from 'preact'
import {
  ChevronRight,
  ChevronUp,
  ChevronDown,
  ChevronLeft,
  Download,
  Minus,
  Plus,
  RotateCcw,
  Search,
  CircleX,
  Ruler,
  Info,
} from 'lucide-preact'
import {
  common,
  matchingSizes,
  groups,
  fields,
  invalid,
  keys,
  type Key,
  type Inputs,
} from '../engine/measurements'
import type { MeshData } from '../engine/mesh'
import StudioView, { amount, type Unit } from './StudioView'
import ModalSheet from './ModalSheet'
import useBodyPreview, { type MakeSuit } from './useBodyPreview'
import type { Detent } from './sheet'
import MeasureIcon from './MeasureIcon'
import MeasureRuler from './MeasureRuler'
import MeasurementDiagram from './MeasurementDiagram'

// A single landmark to glance at while holding a tape. The diagram keeps
// the complete positioning and posture instructions from fields.
const hints: Record<Key, string> = {
  height: '赤脚站直，量头顶到地面的距离。',
  head: '经过眉弓上方和后脑最突出的位置。',
  neck: '沿颈根绕一圈，留出呼吸的空间。',
  shoulder: '水平量两侧肩端骨点之间的距离。',
  chest: '自然呼吸，沿胸部最丰满处水平绕一圈。',
  underbust: '沿胸部下缘贴紧肋骨，水平绕一圈。',
  waist: '腹部放松，沿自然腰线水平绕一圈。',
  waistHeight: '从身体侧面量自然腰线到地面的距离。',
  abdomen: '腹部放松，经过肚脐水平绕一圈。',
  highHip: '沿胯骨上缘水平绕一圈。',
  hip: '双脚并拢，沿臀部最丰满处水平绕一圈。',
  arm: '手臂伸直，从肩端骨点量到腕骨。',
  upperArm: '手臂伸直，从肩端骨点量到肘关节中心。',
  bicep: '手臂放松，沿上臂最粗处绕一圈。',
  elbow: '手臂伸直，经过肘尖绕一圈。',
  forearm: '沿肘部下方前臂最粗处绕一圈。',
  wrist: '沿腕骨附近最细处绕一圈。',
  hand: '手掌张平，从腕横纹中点量到中指尖。',
  inseam: '赤脚站直，垂直量裆底到地面的距离。',
  thigh: '沿大腿根部最粗处水平绕一圈。',
  midThigh: '在裆底和膝盖的中间水平绕一圈。',
  knee: '双膝伸直，经过膝盖中心水平绕一圈。',
  kneeHeight: '赤脚站直，量膝盖中心到地面的距离。',
  calf: '沿小腿最粗处水平绕一圈。',
  ankle: '沿踝骨上方最细处水平绕一圈。',
  foot: '从脚跟量到最长脚趾的尖端。',
  footWidth: '量前脚掌最宽处两侧的直线距离。',
  ball: '经过大脚趾和小脚趾根部，绕过脚底。',
}

export interface MeasurementMethod {
  key: Key
  order: Key[]
}

interface Props {
  makeSuit: MakeSuit
  method?: MeasurementMethod
  setMethod: (value?: MeasurementMethod) => void
  mobile: boolean
  split: boolean
  drafting: boolean
  setDrafting: (key?: Key) => void
  sheet: Detent
  setSheet: (value: Detent) => void
  reset: boolean
  setReset: (show: boolean) => void
  clear: () => Promise<boolean>
  inputs: Inputs
  warning: string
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
  confirmed: boolean
  download: () => void
  busy: boolean
  fitting: boolean
}

function UnitPicker({
  unit,
  setUnit,
  disabled,
}: Pick<Props, 'unit' | 'setUnit'> & { disabled?: boolean }) {
  return (
    <label class="unit-picker">
      {unit}
      <ChevronDown size={14} />
      <select
        aria-label="尺寸单位"
        value={unit}
        disabled={disabled}
        onChange={(e) => setUnit(e.currentTarget.value as Unit)}
      >
        <option value="cm">厘米 (cm)</option>
        <option value="in">英寸 (in)</option>
      </select>
    </label>
  )
}

function Editor({
  inline = false,
  setDrafting,
  warning,
  mobile,
  setSheet,
  inputs,
  mesh,
  preview,
  pin,
  showBody,
  unit,
  setUnit,
  focus,
  pick,
  change,
  fitting,
  order,
  onReading,
  collapse,
  showMethod,
  methodButton,
  apply,
  full,
}: Props & {
  focus: Key
  order: Key[]
  inline?: boolean
  onReading?: (reading?: number) => void
  collapse?: () => void
  showMethod?: () => void
  methodButton?: Ref<HTMLButtonElement>
  apply?: (values: Inputs, next?: Key) => Promise<boolean>
  full?: boolean
}) {
  const [name, min, max, tip] = fields[focus]
  const index = order.indexOf(focus)
  const input = useRef<HTMLInputElement>(null)
  const [draft, setDraft] = useState<string>()
  const [typing, setTyping] = useState(false)
  const active = draft !== undefined || typing
  const [error, setError] = useState('')
  const estimate = amount(mesh.values[focus], unit)
  const saved = inputs[focus]
  const factor = unit === 'cm' ? 1 : 2.54
  const value = draft ?? (saved === undefined ? '' : String(amount(saved, unit)))
  const placeholder = (inline ? '' : '≈ ') + estimate
  const numeric = Number(value.trim().replace(',', '.'))
  const step = unit === 'cm' ? 0.5 : 0.1

  // A portrait draft can move into the full editor on rotation. On
  // exit (Done, Cancel or Escape), resume the row's saved value.
  useLayoutEffect(discard, [focus])
  useLayoutEffect(() => {
    if (inline) discard()
  }, [inline])

  const parsed = /^\d*([.,]\d*)?$/.test(value.trim()) && Number.isFinite(numeric)
  const inRange = parsed && numeric >= amount(min, unit) && numeric <= amount(max, unit)
  const cm = Math.min(max, Math.max(min, Math.round(numeric * factor * 10) / 10))
  // The row and ruler share the draft even while the body is being fitted.
  useLayoutEffect(() => {
    onReading?.(inline && draft !== undefined && inRange ? numeric : undefined)
  }, [inline, draft, inRange, numeric])
  useEffect(() => {
    if (draft === undefined || (value.trim() && !inRange)) return
    const updated = { ...inputs }
    if (value.trim()) updated[focus] = cm
    else delete updated[focus]
    if (updated[focus] !== saved && !invalid(updated)) preview(updated)
    return () => preview(undefined)
  }, [draft, focus, inputs, preview])

  useLayoutEffect(() => {
    if (!inline || !active) return
    setDrafting(focus)
    return () => setDrafting()
  }, [inline, focus, active])
  function discard() {
    setTyping(false)
    setDraft(undefined)
    setError('')
    input.current?.blur()
  }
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
    let updated = inputs
    if (clear || draft !== undefined) {
      updated = { ...inputs }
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
      if (message && !warning) return setError(message)
    }
    const valid = apply ? await apply(updated, next) : updated === inputs || (await change(updated))
    if (!valid) return setError('与其他尺寸不匹配，请检查测量位置和数值。')
    if (apply) return
    if (!next) {
      pin(focus)
      if (mobile) setSheet('medium')
    }
    if (inline) {
      discard()
      collapse?.()
    } else pick(next)
  }
  return (
    <div
      class={inline ? 'measure-editor inline' : 'measure-editor'}
      onKeyDown={(event) => {
        if (inline && active && !fitting && event.key === 'Escape') {
          event.stopPropagation()
          discard()
        }
      }}
    >
      <header>
        {inline && !active ? (
          <button ref={methodButton} aria-haspopup="dialog" onClick={showMethod}>
            <Info size={18} />
            量法
          </button>
        ) : (
          <button onClick={() => (inline ? discard() : pick())} disabled={fitting}>
            取消
          </button>
        )}
        <h2 tabIndex={apply && !full ? -1 : undefined}>{name}</h2>
        <button onClick={() => finish()} disabled={fitting}>
          完成
        </button>
      </header>
      <div class="panel-scroll">
        {!inline && !full && <MeasurementDiagram name={focus} mesh={mesh} showBody={showBody} />}
        <p class="measure-tip">{inline ? hints[focus] : tip}</p>
        <div class="entry-block">
          <div class="entry">
            <button aria-label={'减小' + name} onClick={() => adjust(-1)}>
              <Minus />
            </button>
            <div class="measurement-value">
              <label>
                {inline && !value && !typing && <span class="approx">≈</span>}
                <input
                  ref={input}
                  id={(apply ? 'method-' : 'measure-') + focus}
                  style={{
                    width: Math.min(7, Math.max(2, (value || placeholder).length) + 0.35) + 'ch',
                  }}
                  aria-label={name}
                  inputMode="decimal"
                  autoComplete="off"
                  enterKeyHint="done"
                  spellcheck={false}
                  value={value}
                  placeholder={placeholder}
                  onFocus={(e) => {
                    if (inline) setTyping(true)
                    e.currentTarget.select()
                  }}
                  onInput={(e) => edit(e.currentTarget.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault()
                      finish()
                    }
                  }}
                />
                {!inline && unit}
              </label>
              {inline && <UnitPicker unit={unit} setUnit={setUnit} disabled={active} />}
            </div>
            <button aria-label={'增加' + name} onClick={() => adjust(1)}>
              <Plus />
            </button>
          </div>
          {mobile && (
            <MeasureRuler
              key={focus}
              name={name}
              value={inRange ? numeric : estimate}
              min={amount(min, unit)}
              max={amount(max, unit)}
              step={step}
              unit={unit}
              edit={edit}
            />
          )}
          {error && (
            <p role="alert" class="error">
              {error}
            </p>
          )}
          {!inline &&
            (saved === undefined || (apply && !value.trim()) ? (
              <p class="estimate-note">留空时根据其他尺寸自动估算</p>
            ) : (
              <button
                class="automatic"
                disabled={fitting}
                onClick={() => (apply ? edit('') : finish(undefined, true))}
              >
                <RotateCcw size={15} />
                恢复自动估算
              </button>
            ))}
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

function MeasurementSheet({
  props,
  method,
  close,
}: {
  props: Props
  method: MeasurementMethod
  close: () => void
}) {
  const [draft, setDraft] = useState({ key: method.key, inputs: props.inputs, mesh: props.mesh })
  const [trial, setTrial] = useState<Inputs>()
  const live = useBodyPreview(trial, props.makeSuit)
  const mesh = live?.mesh ?? draft.mesh
  const [full, expand] = useState(false)
  const [pending, setPending] = useState(false)
  const [exit, setExit] = useState<'done' | 'cancel'>()

  function dismiss() {
    if (full) expand(false)
    else if (!pending && !exit) setExit('cancel')
  }
  // Next and Previous stage their changes in the sheet. Only Done can
  // update storage, the background body and its associated print pattern.
  async function apply(inputs: Inputs, next?: Key) {
    if (pending || exit) return false
    setPending(true)
    try {
      if (next) {
        const fitted =
          inputs === draft.inputs
            ? draft.mesh
            : live && keys.every((k) => live.inputs[k] === inputs[k])
              ? live.mesh
              : await props.makeSuit(inputs)
        if (!Number.isFinite(fitted.residual) || fitted.residual > 1) return false
        setTrial(undefined)
        setDraft({ key: next, inputs, mesh: fitted })
      } else {
        if (!(await props.change(inputs))) return false
        setExit('done')
      }
      return true
    } catch {
      return false
    } finally {
      setPending(false)
    }
  }
  return (
    <ModalSheet
      label={fields[draft.key][0] + (full ? '全身预览' : '量法')}
      open={!exit}
      expanded={full}
      onDismiss={dismiss}
      onClosed={() => {
        if (exit === 'done') props.pin(draft.key)
        close()
      }}
    >
      <Editor
        {...props}
        inputs={draft.inputs}
        mesh={mesh}
        focus={draft.key}
        order={method.order}
        fitting={pending || !!exit}
        preview={setTrial}
        apply={apply}
        pick={dismiss}
        full={full}
        showBody={() => expand(true)}
      />
      {full && (
        <div class="method-body expanded" tabIndex={-1}>
          <StudioView
            mesh={mesh}
            m={mesh.values}
            inputs={live?.inputs ?? draft.inputs}
            unit={props.unit}
            focus={draft.key}
            editing
            expanded
            onPick={dismiss}
            expand={dismiss}
          />
        </div>
      )}
    </ModalSheet>
  )
}

export function Inspector(props: Props) {
  const { inputs, mesh, unit, setUnit, focus, pick, download, busy, fitting, split } = props
  const highlighted = props.selected
  const initial = focus ?? highlighted
  const [tab, setTab] = useState(() =>
    props.warning ? 2 : initial && !common.includes(initial) ? 1 : 0,
  )
  const [collapsed, setCollapsed] = useState(false)
  const { method, setMethod } = props
  const methodButton = useRef<HTMLButtonElement>(null)
  const [reading, setReading] = useState<number>()
  const [search, searchFor] = useState('')
  const [searchOrigin, setSearchOrigin] = useState<Key>()
  const searchInput = useRef<HTMLInputElement>(null)
  const searching = split && !!searchOrigin
  const filter = searching ? 1 : tab
  const query = split && !searching ? '' : search
  const { mobile, reset, setReset } = props
  const filled = keys.filter((k) => inputs[k] !== undefined)
  const sections: [string, Key[]][] =
    filter === 0
      ? [['常用', common]]
      : filter === 1
        ? matchingSizes(query)
        : groups.map(([title, items]) => [title, items.filter((k) => inputs[k] !== undefined)])
  const order = sections.flatMap(([, items]) => items)
  const editor = focus ?? (split && !searching && order.length ? highlighted : undefined)
  useLayoutEffect(() => {
    if (searching) searchInput.current?.focus()
    else if (searchOrigin) {
      setTab(1)
      setSearchOrigin(undefined)
    } else if (split) searchFor('')
  }, [split, searching, searchOrigin])
  useLayoutEffect(() => {
    if (
      props.split &&
      !focus &&
      !props.drafting &&
      order.length &&
      (!highlighted || !order.includes(highlighted))
    ) {
      props.pin(order[0])
    }
  }, [split, focus, props.drafting, highlighted, filter, search, inputs])
  // Keep the list mounted to preserve the scroll position when returning.
  const list = useRef<HTMLDivElement>(null)
  const savedScroll = useRef<number | undefined>(undefined)
  function revealSelection() {
    const box = list.current
    const row = box?.querySelector<HTMLElement>('[aria-current="true"]')
    if (!box || !row || box.closest('.peek, [data-dragging]')) return
    const bounds = box.getBoundingClientRect()
    const item = row.getBoundingClientRect()
    if (bounds.height < item.height) return
    if (split) {
      // The selected button can stick to either edge while browsing. Its
      // preceding row or group title still marks its actual place in the list.
      const y =
        row.previousElementSibling?.getBoundingClientRect().bottom ?? bounds.top - box.scrollTop
      if (y < bounds.top || y + item.height > bounds.bottom) {
        const before = Math.floor((bounds.height / item.height - 1) / 2)
        const heading = row.parentElement?.querySelector('h2')?.getBoundingClientRect()
        // Start on a complete row or on the heading of a short group.
        box.scrollTop += Math.max(heading?.top ?? -Infinity, y - before * item.height) - bounds.top
      }
    } else {
      const top = bounds.top + (filter === 0 ? 0 : Math.min(35, bounds.height - item.height))
      if (item.bottom > bounds.bottom) box.scrollTop += item.bottom - bounds.bottom
      else if (item.top < top) box.scrollTop -= top - item.top
    }
  }
  useLayoutEffect(() => {
    const box = list.current
    if (!box || focus) return
    const layout = () => {
      // Divide the available height into whole rows. Section headings use
      // the same rhythm, so a pinned selection never covers half a label.
      if (split) {
        box.style.setProperty('--page-rows', String(Math.max(1, Math.floor(box.clientHeight / 44))))
      }
      // Rotation can shrink the list while the modal is open. Keep its
      // original offset until the user returns or chooses another item.
      if (savedScroll.current !== undefined) box.scrollTop = savedScroll.current
      else revealSelection()
    }
    layout()
    const observer = new ResizeObserver(layout)
    observer.observe(box)
    return () => observer.disconnect()
  }, [focus, highlighted, filter, search, searching, split, collapsed, order.length])
  // Mobile Safari keeps the layout viewport tall while the keyboard covers
  // it. Keep Done, the focused field and the next-item control reachable.
  useLayoutEffect(() => {
    const viewport = window.visualViewport
    const app = list.current?.closest<HTMLElement>('.app')
    if (!viewport || !app || method) return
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
  }, [method])
  function checkDraft() {
    select(2)
    const named = filled.find((k) => props.warning.includes(fields[k][0]))
    pick(named ?? filled[0])
  }
  function select(t: number) {
    if (props.sheet === 'peek') props.setSheet('medium')
    setTab(t)
    searchFor('')
    if (list.current) list.current.scrollTop = 0
  }
  function closeSearch(result?: Key) {
    searchInput.current?.blur()
    searchFor('')
    setSearchOrigin(undefined)
    if (result) setTab(1)
    const key = result ?? searchOrigin
    if (key) props.pin(key)
  }
  function choose(k: Key) {
    if (!split) return pick(k)
    setCollapsed(false)
    if (searching) closeSearch(k)
    else if (k === highlighted) revealSelection()
    else props.pin(k)
  }
  return (
    <>
      <div class="measure-list" hidden={!!focus} inert={props.split && props.drafting}>
        {!mobile && (
          <header class="panel-title">
            <h1>身体尺寸</h1>
            <div class="units" aria-label="单位">
              {(['cm', 'in'] as const).map((u) => (
                <button key={u} aria-pressed={unit === u} onClick={() => setUnit(u)}>
                  {u}
                </button>
              ))}
            </div>
          </header>
        )}
        {!searching && (
          <div class="measure-filters">
            <div class="measure-tabs" role="group" aria-label="尺寸筛选" style={{ '--tab': tab }}>
              {['常用', '全部 ' + keys.length, '已填 ' + filled.length].map((label, i) => (
                <button key={i} aria-pressed={tab === i} onClick={() => select(i)}>
                  {label}
                </button>
              ))}
            </div>
            {split ? (
              <button
                class="find-measurement"
                aria-label="搜索尺寸"
                onClick={() => setSearchOrigin(highlighted)}
              >
                <Search size={20} />
              </button>
            ) : (
              mobile && <UnitPicker unit={unit} setUnit={setUnit} />
            )}
          </div>
        )}
        {(searching || (!split && tab === 1)) && (
          <div class="search-strip">
            <div class="measure-search">
              <Search size={18} />
              <input
                ref={searchInput}
                type="search"
                aria-label="搜索尺寸"
                enterKeyHint="search"
                onKeyDown={(e) => {
                  if (e.key === 'Enter') e.currentTarget.blur()
                  if (e.key === 'Escape') {
                    e.stopPropagation()
                    closeSearch()
                  }
                }}
                placeholder="搜索尺寸或部位"
                value={search}
                onFocus={() => mobile && !props.split && props.setSheet('full')}
                onInput={(e) => {
                  const text = e.currentTarget.value
                  searchFor(text)
                  const query = text.trim().toLowerCase()
                  if (query) {
                    const matches = matchingSizes(query).flatMap(([, items]) => items)
                    const first =
                      matches.find((k) => fields[k][0] === query || k.toLowerCase() === query) ??
                      matches[0]
                    if (first) props.pin(first)
                  }
                  if (list.current) list.current.scrollTop = 0
                }}
              />
              {search && (
                <button
                  aria-label="清除搜索"
                  onClick={() => {
                    searchFor('')
                    searchInput.current?.focus()
                  }}
                >
                  <CircleX size={18} />
                </button>
              )}
            </div>
            {searching && (
              <button aria-label="取消搜索" onClick={() => closeSearch()}>
                取消
              </button>
            )}
          </div>
        )}
        <div ref={list} class={'panel-scroll measure-scroll' + (filter === 0 ? ' frequent' : '')}>
          {sections.map(
            ([title, items]) =>
              items.length > 0 && (
                <section key={title}>
                  {filter !== 0 && <h2>{title}</h2>}
                  {items.map((k) => {
                    const label = fields[k][0]
                    const preview = props.drafting && k === highlighted ? reading : undefined
                    const shown = preview ?? amount(inputs[k] ?? mesh.values[k], unit)
                    const auto = inputs[k] === undefined && preview === undefined
                    return (
                      <button
                        class="measure-row"
                        aria-current={props.selected === k ? 'true' : undefined}
                        key={k}
                        onClick={() => choose(k)}
                        disabled={busy}
                        aria-label={
                          label + '，' + (auto ? '自动估算' : '已填写') + shown + ' ' + unit
                        }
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
              {filter === 2 ? <Ruler /> : <Search />}
              <h2>{filter === 2 ? '还没有填写尺寸' : '未找到相关尺寸'}</h2>
              {!searching && (
                <button onClick={() => select(filter === 2 ? 0 : 1)}>
                  {filter === 2 ? '查看常用尺寸' : '清除搜索'}
                </button>
              )}
            </div>
          )}

          {mobile && !split && !props.warning && order.length > 0 && (
            <p class="estimate-key">≈ 表示自动估算。尺寸只保存在本机。</p>
          )}
        </div>
        {(!mobile || props.warning) && (
          <footer class="actions">
            {props.warning ? (
              <p class="estimate-key draft-notice" role="alert">
                参考人台 · {props.warning}
              </p>
            ) : (
              <div class="measure-notes">
                <span>≈ 表示自动估算</span>
                {filled.length > 0 && (
                  <button onClick={() => setReset(true)}>清空尺寸和版型</button>
                )}
              </div>
            )}
            {props.warning ? (
              <button class="primary" onClick={checkDraft} disabled={busy || fitting}>
                核对已填尺寸
              </button>
            ) : (
              <button class="primary" onClick={download} disabled={busy || fitting}>
                {!props.confirmed && <Download size={20} />}
                {busy ? '正在生成模型…' : props.confirmed ? '继续上传设计' : '确认并下载标准 GLB'}
              </button>
            )}
          </footer>
        )}
      </div>
      {editor &&
        (collapsed && !focus ? (
          <button
            class="measure-summary"
            aria-label={'编辑' + fields[editor][0]}
            onClick={() => choose(editor)}
          >
            <MeasureIcon name={editor} />
            {fields[editor][0]}
            <span>
              {inputs[editor] === undefined && '≈ '}
              {amount(inputs[editor] ?? mesh.values[editor], unit)} {unit}
            </span>
            <ChevronUp size={18} />
          </button>
        ) : (
          <Editor
            {...props}
            onReading={setReading}
            collapse={() => setCollapsed(true)}
            methodButton={methodButton}
            showMethod={() => {
              savedScroll.current = list.current?.scrollTop
              setMethod({ key: editor, order })
            }}
            inline={!focus}
            focus={editor}
            order={focus ? (order.includes(focus) ? order : common) : []}
          />
        ))}
      {method && (
        <MeasurementSheet
          props={props}
          method={method}
          close={() => {
            savedScroll.current = undefined
            // Rotation may have replaced the original trigger.
            methodButton.current?.focus({ preventScroll: true })
            setMethod(undefined)
          }}
        />
      )}
      {reset && (
        <div class="shade" onClick={() => setReset(false)}>
          <div
            class="dialog"
            role="alertdialog"
            aria-modal="true"
            aria-label="清空尺寸和版型"
            onClick={(e) => e.stopPropagation()}
          >
            <h2>清空尺寸和版型？</h2>
            <p>这台设备上保存的尺寸和版型将被移除，当前设计也会关闭。</p>
            <div>
              <button autoFocus onClick={() => setReset(false)}>
                取消
              </button>
              <button
                class="danger"
                onClick={async () => {
                  if (await props.clear()) {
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
