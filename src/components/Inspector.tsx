import { useRef, useState } from 'preact/hooks'
import { ChevronRight, ChevronLeft, Download, Minus, Plus, RotateCcw } from 'lucide-preact'
import { defaults, fields, invalid, keys, type Key, type Measures } from '../engine/measurements'
import { amount, type Unit } from './StudioView'
import MeasureIcon from './MeasureIcon'
export function Inspector({
  m,
  change,
  unit,
  setUnit,
  focus,
  pick,
  download,
  more,
  setMore,
  busy,
  fitting,
}: {
  m: Measures
  change: (v: Measures) => void
  unit: Unit
  setUnit: (v: Unit) => void
  focus?: Key
  pick: (k?: Key) => void
  download: () => void
  more: boolean
  setMore: (b: boolean) => void
  busy: boolean
  fitting: boolean
}) {
  const [message, setMessage] = useState(''),
    [reset, setReset] = useState(false)
  const draft = useRef<string | null>(null)
  const [text, setText] = useState('')
  function commit(k: Key, cm: number) {
    const value = { ...m, [k]: Math.round(cm * 10) / 10 }
    const error = invalid(value)
    setMessage(error)
    if (!error) change(value)
  }
  function finish(k: Key) {
    if (draft.current === null) return
    const v = Number(draft.current.replace(',', '.'))
    if (v !== amount(m[k], unit)) commit(k, v * (unit === 'cm' ? 1 : 2.54))
    draft.current = null
    setText('')
    pick()
  }
  return (
    <>
      <header class="panel-title">
        {more ? (
          <button
            class="back"
            onClick={() => {
              setMore(false)
              pick()
              setMessage('')
            }}
          >
            <ChevronLeft />
            身体尺寸
          </button>
        ) : (
          <h1>身体尺寸</h1>
        )}
        <div class="units" aria-label="单位">
          {(['cm', 'in'] as const).map((k) => (
            <button key={k} aria-pressed={unit === k} onClick={() => setUnit(k)}>
              {k}
            </button>
          ))}
        </div>
      </header>
      <div class={'panel-scroll ' + (more ? 'deeper' : '')} key={String(more)}>
        {more && <h2>更多尺寸</h2>}
        {keys.slice(more ? 7 : 0, more ? keys.length : 7).map((k) => {
          const [name, , min, max, tip] = fields[k]
          function step(d: number) {
            const v = unit === 'cm' ? m[k] + d : (amount(m[k], unit) + d * 0.5) * 2.54
            commit(k, v)
            pick()
          }
          return (
            <div class={'measure-row ' + (focus === k ? 'current' : '')} key={k}>
              <label for={'measure-' + k} title={tip}>
                <MeasureIcon name={k} />
                {name}
              </label>
              <div class="value">
                <input
                  id={'measure-' + k}
                  aria-label={name}
                  inputMode="decimal"
                  autoComplete="off"
                  spellcheck={false}
                  value={focus === k && draft.current !== null ? text : String(amount(m[k], unit))}
                  onFocus={(e) => {
                    const target = e.currentTarget
                    pick(k)
                    draft.current = target.value
                    setText(target.value)
                    target.select()
                  }}
                  onInput={(e) => {
                    draft.current = e.currentTarget.value
                    setText(e.currentTarget.value)
                  }}
                  onBlur={() => finish(k)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') e.currentTarget.blur()
                    if (e.key === 'Escape') {
                      draft.current = String(amount(m[k], unit))
                      e.currentTarget.blur()
                    }
                  }}
                />
                <span>{unit}</span>
              </div>
              <div class="stepper">
                <button aria-label={'减小' + name} disabled={m[k] <= min} onClick={() => step(-1)}>
                  <Minus />
                </button>
                <span />
                <button aria-label={'增加' + name} disabled={m[k] >= max} onClick={() => step(1)}>
                  <Plus />
                </button>
              </div>
            </div>
          )
        })}
        {!more && (
          <button
            class="more"
            onClick={() => {
              setMore(true)
              pick()
              setMessage('')
            }}
          >
            更多尺寸
            <ChevronRight size={18} />
          </button>
        )}
      </div>
      <footer class="actions">
        {message ? (
          <div role="alert" class="error">
            {message}
          </div>
        ) : (
          focus && <div class="hint">{fields[focus][4]}</div>
        )}
        <button class="primary" onClick={download} disabled={busy || fitting}>
          <Download size={20} />
          {busy ? '正在生成…' : '下载标准 GLB'}
        </button>
        <button class="reset" onClick={() => setReset(true)}>
          <RotateCcw size={15} />
          恢复默认尺寸
        </button>
      </footer>
      {reset && (
        <div class="shade" onClick={() => setReset(false)}>
          <div
            class="dialog"
            role="alertdialog"
            aria-label="恢复默认尺寸"
            onClick={(e) => e.stopPropagation()}
          >
            <h2>恢复默认尺寸？</h2>
            <p>这将替换你在本机保存的所有尺寸。</p>
            <div>
              <button onClick={() => setReset(false)}>取消</button>
              <button
                class="danger"
                onClick={() => {
                  change({ ...defaults })
                  setReset(false)
                  pick()
                  setMessage('')
                }}
              >
                恢复
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  )
}
