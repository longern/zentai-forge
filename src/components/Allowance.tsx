import { useEffect, useState, useRef } from 'preact/hooks'
import { FileDown } from 'lucide-preact'
import { download } from '../engine/art'
import type { Trial } from '../simulation/sewn/trial'
import type { CuttingPlan } from '../simulation/sewn/allowance'
import { cuttingPNG } from '../print/cutting'

type Result = { plan?: CuttingPlan; error?: string }
export function useAllowance(result: Trial | undefined, width: number): Result {
  const [value, set] = useState<Result & { trial: Trial; mm: number }>()
  useEffect(() => {
    if (!result || (value?.mm === width && value.trial === result)) return
    const input = result
    let stopped = false
    let worker: Worker | undefined
    const { paper, block, report } = result
    const scale = report.mmPerPixel
    function done(data: Result) {
      worker?.terminate()
      if (!stopped) set({ ...data, trial: input, mm: width })
    }
    async function fallback() {
      try {
        const { cutLayout } = await import('../simulation/sewn/allowance')
        if (!stopped) done({ plan: cutLayout(block, paper, scale, width) })
      } catch (e) {
        done({ error: e instanceof Error ? e.message : '无法预留缝份' })
      }
    }
    try {
      worker = new Worker(new URL('../simulation/sewn/allowance.worker.ts', import.meta.url), {
        type: 'module',
      })
      worker.onmessage = ({ data }: MessageEvent<Result>) => done(data)
      worker.onerror = () => {
        worker?.terminate()
        void fallback()
      }
      worker.postMessage({ block, paper, scale, width })
    } catch {
      void fallback()
    }
    return () => {
      stopped = true
      worker?.terminate()
    }
  }, [result, width])
  return value?.mm === width && value.trial === result ? value : {}
}

export function Allowance({
  plan,
  width,
  error,
  setWidth,
}: {
  plan?: CuttingPlan
  width: number
  error?: string
  setWidth: (value: number) => void
}) {
  return (
    <>
      <label class="sew-width">
        预留缝份
        <select
          aria-label="预留缝份"
          value={String(width)}
          onChange={(e) => setWidth(Number(e.currentTarget.value))}
        >
          {Array.from({ length: 30 }, (_, i) => i + 1).map((n) => (
            <option key={n} value={n}>
              {n} mm
            </option>
          ))}
        </select>
      </label>
      {plan ? (
        <>
          <div class="allowance-key">
            <span>裁剪线</span>
            <span>缝合线</span>
            <span>缝份</span>
            <span>分剪复核</span>
          </div>
          {plan.problems.length > 0 && (
            <p role="alert" class="warn">
              {plan.problems.join('。')}。请调整缝份后复查。
            </p>
          )}
        </>
      ) : (
        <p class="explain" role="status">
          {error || '正在核对裁剪线和片间距离…'}
        </p>
      )}
    </>
  )
}

export function CutSummary({ plan, filename }: { plan: CuttingPlan; filename: string }) {
  const [error, notify] = useState('')
  const [progress, update] = useState<number>()
  const ctrl = useRef<AbortController | undefined>(undefined)
  useEffect(() => () => ctrl.current?.abort(), [plan])
  async function save() {
    if (ctrl.current) return
    const run = (ctrl.current = new AbortController())
    notify('')
    update(0)
    try {
      const png = await cuttingPNG(
        plan,
        (p) => {
          if (!run.signal.aborted) update(p)
        },
        run.signal,
      )
      if (!run.signal.aborted) download(png, filename + '-' + plan.widthMm + 'mm-254ppi.png')
    } catch (e) {
      if (!run.signal.aborted) notify(e instanceof Error ? e.message : '裁剪线图导出失败')
    } finally {
      if (!run.signal.aborted) update(undefined)
      ctrl.current = undefined
    }
  }
  const bridged = plan.pieces.filter((p) => p.extra.length)
  const moved = plan.pieces.filter((p) => Math.hypot(...p.shift) > 0.0001)
  return (
    <>
      <div class="cut-readout">
        <div>
          最小缝份<strong>{plan.clearanceMm.toFixed(1)} mm</strong>
        </div>
        <div>
          片间净距<strong>{plan.gapMm.toFixed(1)} mm</strong>
        </div>
        <div>
          图边余量<strong>{plan.borderMm.toFixed(1)} mm</strong>
        </div>
      </div>
      <p class="explain">
        {plan.widthMm} mm 从缝合线向外预留，不计入成衣围度。
        {bridged.length > 0 &&
          '指缝和省尖可能连成一片，沿内线缝合后再复核分剪位置。橙色标记处距外缘比设定值多 1 mm 以上。'}
        {moved.length > 0 && '为避免重叠，已平移 ' + moved.length + ' 片，布纹方向不变。'}
      </p>
      <details class="limits">
        <summary>逐片检查 · {plan.pieces.length} 片</summary>
        <table>
          <thead>
            <tr>
              <th>裁片</th>
              <th>最小缝份</th>
              <th>平移</th>
              <th>复核点</th>
            </tr>
          </thead>
          <tbody>
            {plan.pieces.map((p) => (
              <tr key={p.name}>
                <td>{p.name}</td>
                <td>{p.minimumMm.toFixed(2)}</td>
                <td>{Math.hypot(...p.shift).toFixed(1)}</td>
                <td>{p.extra.length}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p class="explain">
          单位为毫米。沿两条折线的最近距离计算预留宽度。圆角和内凹处可能更宽。原图细线外的着色范围含义未核实，实际缝份请按工艺选择。
        </p>
      </details>
      {plan.problems.length === 0 && (
        <>
          <button
            class="row-btn"
            onClick={() => {
              if (progress === undefined) void save()
              else {
                ctrl.current?.abort()
                update(undefined)
              }
            }}
          >
            <FileDown size={18} />
            {progress === undefined
              ? '下载裁剪线与缝合线 PNG'
              : '取消导出 · ' + Math.round(progress * 100) + '%'}
          </button>
          <p class="explain">
            {error ||
              '254 ppi · ' +
                plan.sheetMm.map((n) => (n / 10).toFixed(2)).join(' × ') +
                ' cm。图幅为试算值。仅含试样线，印花尚未按此净样重新排版。'}
          </p>
        </>
      )}
    </>
  )
}
