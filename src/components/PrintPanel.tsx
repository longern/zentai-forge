import { useLayoutEffect, useRef, useState } from 'preact/hooks'
import type { Key } from '../engine/measurements'
import type { ComponentChildren } from 'preact'
import { Box, CircleAlert, Download, RotateCw, ScanLine, Shirt, X } from 'lucide-preact'
import { download, type Design } from '../engine/art'
import type { Fabric } from '../simulation/stitch'
import PrintedSuit, { type PrintView } from './PrintedSuit'
import { presets, plan, type Format } from '../print/plan'
import type { GuideMode } from '../print/guides'
import { exportGuides, saveChecked, canSaveDirectly, type Controls } from '../print/client'
import { sewnPrintGLB } from '../print/sewn'
import { Option, Result, TrialDetails, rejected } from './PrintDetails'
import type { PatternState } from './usePattern'
import { allowExport } from './flow'
import './print.css'

type Props = {
  project: PatternState
  review: boolean
  showBody: boolean
  frame?: PrintView
  show: (art?: PrintView) => void
  reveal: () => void
  details: () => void
  art: Design
  back: () => void
  measure: (key?: Key) => void
  inspect: () => void
  busy: boolean
  error: string
  task: (run: (controls: Controls) => Promise<void>) => void
  progress: number
  cancel: () => void
  saved: () => void
}

export default function PrintPanel({
  project,
  review,
  showBody,
  frame,
  show,
  reveal,
  details,
  art,
  back,
  measure,
  inspect,
  busy,
  error,
  task,
  progress,
  cancel,
  saved,
}: Props) {
  const {
    format,
    setFormat,
    scale,
    setScale,
    fabric,
    material,
    margin,
    setMargin,
    lines,
    setLines,
    held,
    hold,
    direct,
    setDirect,
    fit,
    trial,
    transfer,
  } = project
  const { layout, done, output, active, preparing, sheet } = transfer
  const [saving, setSaving] = useState('')
  const [approved, approve] = useState<Blob>()
  const [reset, restore] = useState(0)
  const scroll = useRef<HTMLDivElement>(null)
  const cm = layout?.cm ?? trial?.report.sheetWidthCm ?? 0
  const { size, outputPpi, cmHeight } = plan(art.source, scale, cm)
  const low = outputPpi < 150
  const options = presets
    .map(({ scale: s }) => ({ value: s, ...plan(art.source, s, cm) }))
    .filter(
      (p, i, list) => p.available && list.findIndex((r) => r.size.width === p.size.width) === i,
    )
    .sort((a, b) => a.size.width - b.size.width)
  const higher = options.find((o) => o.size.width > size.width)
  const file = done?.proof.ok && fit.valid ? done.file : undefined
  const fail = done && !done.proof.ok
  const working = busy || !!active || fit.running || !!preparing
  const problem = fit.error || transfer.error || error
  const message =
    problem || (!working && fit.warning ? fit.warning.message : fail ? rejected(done.proof) : '')
  // The review has to show the exact, verified readback from the current
  // job, after the renderer has actually displayed the closed garment.
  const rendered = !!(done && frame?.complete && frame.readback === done.readback)
  const canApprove = allowExport(
    review ? 'review' : 'pattern',
    fit.valid,
    !!file,
    rendered,
    working,
  )
  const confirmed = !!file && approved === file
  const stage = busy
    ? saving || '正在保存'
    : fit.running
      ? fit.caption || '正在准备版型'
      : preparing
        ? '正在排列裁片'
        : active
          ? transfer.previewing
            ? '正在展开设计'
            : active.progress >= 64
              ? '正在检查印花文件'
              : low
                ? '正在生成校样'
                : '正在生成高清版图'
          : ''
  const fraction = active?.progress ?? (busy && progress ? progress : undefined)
  const stop = busy ? cancel : fit.running ? fit.cancel : active ? transfer.cancel : undefined

  function save(kind: 'print' | 'model' | 'lines') {
    if (!file || !layout || !done || !trial || working || !review) return
    if (kind === 'print' && !canApprove) return
    if (kind !== 'print' && !confirmed) return
    if (kind === 'print' && !direct) {
      download(file, done.name)
      approve(file)
      return
    }
    setSaving(
      kind === 'lines' ? '正在绘制缝线' : kind === 'model' ? '正在保存模型' : '正在保存印花',
    )
    task(async (controls) => {
      if (kind === 'print') {
        await saveChecked(file, done.name, controls.signal)
        controls.signal.throwIfAborted()
        approve(file)
        saved()
      } else if (kind === 'model') {
        const bytes = await sewnPrintGLB(
          trial,
          done.readback,
          layout.cm,
          controls.signal,
          layout.blank.net,
          showBody ? art.body : undefined,
        )
        controls.signal.throwIfAborted()
        download(
          new Blob([bytes], { type: 'model/gltf-binary' }),
          'Zentai-fitted-' + size.width + (held ? '-supported' : '') + '-review.glb',
        )
      } else {
        const data = await exportGuides(size, layout.cm, false, controls, layout.lines)
        controls.signal.throwIfAborted()
        download(data, 'Zentai-guides-' + size.width + '-' + margin + 'mm.png')
      }
    })
  }
  useLayoutEffect(() => {
    if (message || confirmed) scroll.current?.scrollTo(0, 0)
  }, [message, confirmed])
  const progressView = working && (
    <div class="make-progress" role="status">
      <div>
        {fraction === undefined ? (
          <i class="loader" />
        ) : (
          <progress max={100} value={fraction} aria-label={stage} />
        )}
        <strong>{stage}</strong>
        {fraction !== undefined && <span>{fraction}%</span>}
      </div>
      {stop && (
        <button aria-label="取消计算" onClick={stop}>
          <X size={16} />
        </button>
      )}
    </div>
  )
  const inspectNow = !review && !!sheet && !!output && fit.valid && !fail && !problem
  let action: ComponentChildren
  if (inspectNow) {
    action = (
      <button class="primary" onClick={inspect}>
        <Shirt />
        检查缝合效果
      </button>
    )
  } else if (working) {
    action = null
  } else if (fit.error || (!trial && !fit.warning)) {
    action = (
      <button class="primary" onClick={() => fit.command('reuse')}>
        {fit.retryLabel}
      </button>
    )
  } else if (!fit.valid) {
    action = (
      <button class="primary" onClick={() => measure(fit.warning?.key)}>
        {fit.checkLabel}
      </button>
    )
  } else if (!layout) {
    action = (
      <button class="primary" onClick={() => (margin !== 6 ? setMargin(6) : fit.command('solve'))}>
        {margin !== 6 ? '恢复 6 mm 缝份' : '重新生成版型'}
      </button>
    )
  } else if (!output || transfer.error) {
    action = (
      <button class="primary" onClick={transfer.retry}>
        <RotateCw />
        重新展开
      </button>
    )
  } else if (fail) {
    action = higher ? (
      <button class="primary" onClick={() => setScale(higher.value)}>
        提高分辨率后重试
      </button>
    ) : (
      <button class="primary" onClick={back}>
        {review ? '返回版图' : '返回上传设计'}
      </button>
    )
  } else if (review && file) {
    action =
      frame && !frame.complete ? (
        <button class="primary" onClick={() => restore((n) => n + 1)}>
          查看缝合后
        </button>
      ) : (
        <button class="primary" disabled={!canApprove} onClick={() => save('print')}>
          <Download />
          {confirmed ? '再次保存' : '确认并保存'}
          {low ? '校样' : '印花'}
        </button>
      )
  }
  const trials = <TrialDetails fit={fit} busy={busy || fit.running} hold={hold} held={held} />
  const warning = message && (
    <div class="fit-note warn" role="alert">
      <CircleAlert />
      <div>
        <strong>{message}</strong>
        {fit.warning && trial && !problem && <p>尺寸无误时，可在「印花设置」中核对面料。</p>}
        {fail && <p>印花文件没有通过检查，暂时无法保存。</p>}
      </div>
    </div>
  )
  const canReview = review && trial && output && layout
  return (
    <>
      <div class={'panel-scroll fitting' + (review ? ' review' : ' paper')} ref={scroll}>
        {warning}
        {canReview ? (
          <PrintedSuit
            key={fabric}
            art={art}
            reset={reset}
            trial={trial}
            readback={output!.readback}
            net={layout!.blank.net}
            proof={output!.proof}
            show={show}
            reveal={reveal}
            details={details}
          >
            {done && <Result proof={done.proof} />}
            {trials}
          </PrintedSuit>
        ) : (
          <>
            <div class="pattern-name">
              <h2 title={art.name}>{art.name}</h2>
              {layout && (
                <p>
                  {cm.toFixed(1)} × {cmHeight.toFixed(1)} cm　·　缝份 {margin} mm
                </p>
              )}
              {!sheet && working && <p>当前显示原设计，展开后会自动显示裁片。</p>}
              {art.body && sheet && <p>露肤处不印色。纸样保留完整裁片，开口需另行打版。</p>}
            </div>
            {sheet && (
              <>
                <Option
                  label="参考线"
                  value={lines === 'all' ? 'visible' : lines}
                  onChange={(v) => setLines(v as GuideMode)}
                >
                  <option value="off">隐藏</option>
                  <option value="outline">裁剪线</option>
                  <option value="visible">缝线和裁剪线</option>
                </Option>
                {lines !== 'off' && (
                  <p class="fit-legend">
                    {lines !== 'outline' && <span>蓝色为缝线</span>}
                    <span>粉色为裁剪线</span>
                  </p>
                )}
              </>
            )}
            <details
              class="readings settings"
              onToggle={(e) => {
                if (e.currentTarget.open) details()
              }}
            >
              <summary>
                印花设置<span>{format.toUpperCase()}</span>
              </summary>
              <div class="fit-config">
                {layout && (
                  <Option
                    label="分辨率"
                    value={options.find((p) => p.size.width === size.width)?.value ?? scale}
                    onChange={(v) => setScale(+v)}
                    disabled={busy}
                  >
                    {options.map((p) => (
                      <option key={p.value} value={p.value}>
                        {p.size.width} × {p.size.height} px
                      </option>
                    ))}
                  </Option>
                )}
                {!!art.source.model?.textures.length && (
                  <p>
                    已按 {art.source.model.textures.length}{' '}
                    张贴图的原始像素取色。各部位的细节取决于对应贴图的清晰度。
                  </p>
                )}
                <Option
                  label="保存格式"
                  value={format}
                  onChange={(v) => setFormat(v as Format)}
                  disabled={busy}
                >
                  <option value="png">整张 PNG</option>
                  <option value="zip">分片 ZIP</option>
                </Option>
                <Option
                  label="面料"
                  value={fabric}
                  onChange={(v) => material(v as Fabric)}
                  disabled={busy || fit.running}
                >
                  <option value="CL02">16% 氨纶 · CL02</option>
                  <option value="CL03">15% 氨纶 · CL03</option>
                </Option>
                <Option label="缝份" value={margin} onChange={(v) => setMargin(+v)} disabled={busy}>
                  {Array.from({ length: 30 }, (_, i) => (
                    <option key={i} value={i + 1}>
                      {i + 1} mm
                    </option>
                  ))}
                </Option>
                {canSaveDirectly && (
                  <Option
                    label="保存位置"
                    value={direct ? 1 : 0}
                    onChange={(v) => setDirect(v === '1')}
                    disabled={busy}
                  >
                    <option value="0">浏览器下载</option>
                    <option value="1">手动选择</option>
                  </Option>
                )}
                {trials}
                {done && <Result proof={done.proof} />}
                <p>
                  按原尺寸印制，关闭自动缩放。透明处不印色，缝线和裁剪线可在确认后另存。实际松紧还需打样确认。
                </p>
              </div>
            </details>
          </>
        )}
        {review && confirmed && (
          <div class="fit-assets" role="group" aria-label="另存文件">
            <button
              disabled={working}
              class="fit-action"
              aria-label="保存缝线和裁剪线"
              onClick={() => save('lines')}
            >
              <ScanLine />
              缝线和裁剪线<span>PNG</span>
            </button>
            <button
              disabled={working}
              class="fit-action"
              aria-label="保存试穿模型"
              onClick={() => save('model')}
            >
              <Box />
              试穿模型<span>{art.body ? (showBody ? '含人台' : '仅成衣') : 'GLB'}</span>
            </button>
          </div>
        )}
        {review && !confirmed && output && !message && (
          <p class="review-note">
            {!done
              ? '正在生成最终文件。完成后请再核对一次。'
              : art.body
                ? '点人形图标可隐藏人台。预览中的开口不会改变裁线。'
                : '切换前后效果，检查手掌、脚底和接缝处的图案。'}
          </p>
        )}
      </div>
      <footer class="actions fit-footer">
        {layout && low && !message && !confirmed && (
          <p class="print-caution">当前约 {outputPpi.toFixed(0)} PPI，清晰度较低，仅建议看样。</p>
        )}
        {progressView}
        {action}
      </footer>
    </>
  )
}
