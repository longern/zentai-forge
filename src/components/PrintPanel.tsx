import { useLayoutEffect, useRef, useState } from 'preact/hooks'
import type { ComponentChildren } from 'preact'
import {
  Box,
  ChevronDown,
  CircleAlert,
  CircleCheck,
  Download,
  FileImage,
  Layers,
  RotateCw,
  ScanLine,
  Shirt,
  WandSparkles,
  X,
} from 'lucide-preact'
import { download, type Design } from '../engine/art'
import type { MeshData } from '../engine/mesh'
import type { Trial } from '../simulation/sewn/trial'
import type { Fabric } from '../simulation/stitch'
import { panelNames, wornSeam } from '../simulation/sewn/labels'
import PrintedSuit, { type PrintView } from './PrintedSuit'
import { directInk, presets, plan, type Format } from '../print/plan'
import type { GuideMode } from '../print/guides'
import { exportGuides, saveChecked, canSaveDirectly, type Controls } from '../print/client'
import { sewnPrintGLB } from '../print/sewn'
import type { Proof } from '../print/proof'
import useFitting from './useFitting'
import { useTransfer } from './useTransfer'
import './print.css'

type Props = {
  mesh: MeshData
  show: (art?: PrintView) => void
  reveal: () => void
  art: Design
  lines: GuideMode
  setLines: (v: GuideMode) => void
  back: () => void
  busy: boolean
  error: string
  task: (run: (controls: Controls) => Promise<void>) => void
  progress: number
  cancel: () => void
  saved: () => void
}

function issue(r: Trial['report']) {
  if (r.closed.body || r.open.body || !r.coverage.enclosed)
    return '有些地方没能包住身体，暂时无法判断松紧。'
  if (r.open.self || r.closed.self || r.closed.reversed)
    return '有些裁片叠在了一起，暂时无法判断松紧。'
  if (Math.max(r.closed.peak, r.open.peak) > r.thresholds.extensionMax)
    return '部分位置拉得太紧，可能影响活动。'
  if (r.seams.maxFeed > r.thresholds.feedMax || r.seams.gapMax > r.thresholds.gapMaxMm)
    return '部分缝边长短相差过大，直接缝合可能起皱。'
  if (!r.corePass) return '胸、腰或臀部的松紧不合适。'
  if (!r.bandPass) return '领口或四肢的松紧不合适。'
  return '还无法确认所有裁片都能顺利缝合。'
}

function rejected(proof: Proof) {
  const invalid = proof.hands.find((h) => !h.paired)
  if (invalid) return invalid.name + '没有落在对应的手套裁片上。'
  if (proof.overall.lost) return '有些图案没有印到布上，请检查原图边缘。'
  if (proof.stitches && !proof.stitches.ok) {
    const line = proof.stitches.lines.find((l) => !l.ok)
    return (line ? wornSeam(line.key) : '部分缝线') + '附近的印花和原设计不一致。'
  }
  const bad = [...proof.hands, ...proof.pieces, ...proof.regionsOnDesign]
    .filter((h) => !h.ok)
    .sort((a, b) => a.rate - b.rate)[0]
  return (bad ? place(bad.name) : '部分图案') + '和原设计有色差。'
}
function place(name: string) {
  const [id, side] = name.split('-')
  return panelNames[id]
    ? (side ? '图' + (side === 'L' ? '左' : '右') + ' · ' : '') + panelNames[id]
    : name
}

function Result({ proof }: { proof: Proof }) {
  const { overall, registration, stitches } = proof
  return (
    <details class="readings">
      <summary>
        文件抽查<span>{(100 * overall.rate).toFixed(2)}% 颜色相符</span>
      </summary>
      <p>
        从印花文件读回 {overall.total.toLocaleString('zh-CN')} 个点，按布面上的位置与原设计对照。
        其中 {overall.failed} 个点色差过大，{overall.lost} 个点漏印。
      </p>
      {stitches && (
        <p>
          另沿 {stitches.lines.length} 条缝线检查了两边的图案，共取样{' '}
          {stitches.total.toLocaleString('zh-CN')} 个点，其中 {stitches.failed}{' '}
          个点与原设计的色差过大。
        </p>
      )}
      {registration && (
        <>
          {registration.outlines > 0 && (
            <p>
              已按 {registration.outlines}{' '}
              处封闭色块的轮廓调整图案，尽量保留它们穿上后的大小和位置。
              在「上身效果」中点「看原设计」可对照。
            </p>
          )}
          <p>
            人台与布面上对应的点，95% 相距不超过 {registration.p95.toFixed(1)} mm，最远{' '}
            {registration.max.toFixed(1)} mm。这个距离也包含衣服和身体之间的空隙。
          </p>
        </>
      )}
      <div class="proof-list">
        <div>
          <span>位置</span>
          <span>颜色相符</span>
          <span>平铺变形</span>
        </div>
        {[...proof.pieces, ...proof.hands].map((r) => (
          <div class={r.ok ? '' : 'warn'} key={r.name}>
            <span>{place(r.name)}</span>
            <span>
              {'paired' in r && !r.paired
                ? '裁片不符'
                : r.lost
                  ? r.lost + ' 点丢失'
                  : (100 * r.rate).toFixed(2) + '%'}
            </span>
            <span>{(100 * r.stretched).toFixed(1)}%</span>
          </div>
        ))}
      </div>
      <p>
        颜色和透明度的各项偏差均不超过 8/255 算作相符。整件和缝线分别需达到
        99%，每个设计区域、裁片、指尖和每条缝线的两边各需达到 98%。不允许漏印。
      </p>
      <p>
        圆形图案摊平后可能会变成椭圆。「平铺变形」统计长轴超过短轴两倍的区域占比。
        要看穿上后布料拉长多少，请选「拉伸」。
      </p>
    </details>
  )
}

function Option({
  label,
  value,
  children,
  onChange,
  disabled = false,
}: {
  label: string
  value: string | number
  children: ComponentChildren
  onChange: (v: string) => void
  disabled?: boolean
}) {
  return (
    <label class="fit-row">
      {label}
      <span class="fit-value">
        <select
          aria-label={label}
          value={String(value)}
          disabled={disabled}
          onChange={(e) => onChange(e.currentTarget.value)}
        >
          {children}
        </select>
        <ChevronDown size={15} />
      </span>
    </label>
  )
}

function TrialDetails({
  fit,
  held,
  hold,
  mode,
  grade,
  busy,
}: {
  fit: ReturnType<typeof useFitting>
  held: boolean
  hold: (v: boolean) => void
  mode: number | 'balanced'
  grade: (m: number | 'balanced') => void
  busy: boolean
}) {
  const pair = fit.selected
  const trial = held ? pair?.supported : pair?.contact
  const r = trial?.report
  return (
    <details class="readings">
      <summary>
        试穿详情<span>{fit.valid ? '两次均通过' : r ? '需要调整' : ''}</span>
      </summary>
      {pair && (
        <>
          <p>
            同一份纸样试穿两次。一次辅助固定，一次允许布料自由滑动。按自由滑动后的布料位置印上图案，再切换两种状态对照。换图案时可沿用本次试穿。
          </p>
          <div class="fit-tests">
            <div>
              <span>检查项目</span>
              <span>辅助固定</span>
              <span>自由滑动</span>
            </div>
            <div>
              <span>试穿结果</span>
              {[pair.supported, pair.contact].map((t) => (
                <span>{t.report.digitalPass ? '通过' : '未通过'}</span>
              ))}
            </div>
            <div>
              <span>局部最大拉伸</span>
              {[pair.supported, pair.contact].map((t) => (
                <span>{(100 * t.report.closed.peak).toFixed(1)}%</span>
              ))}
            </div>
            <div>
              <span>缝合前最大间隙</span>
              {[pair.supported, pair.contact].map((t) => (
                <span>{t.report.seams.gapMax.toFixed(2)} mm</span>
              ))}
            </div>
          </div>
          {!fit.valid &&
            [
              ...new Set(
                [pair.supported, pair.contact]
                  .filter((t) => !t.report.digitalPass)
                  .map((t) => issue(t.report)),
              ),
            ].map((m) => <p class="warn">{m}</p>)}
          {!!r?.tightAnkles.length && <p>脚踝比常规目标更紧，仍在设定的拉伸范围内。</p>}
          <p>面料的弹性和软硬程度为估算值，实际松紧请以打样为准。</p>
          {r && (
            <p>
              {fit.recorded && !r.adjustment
                ? '已沿用相同身材、纸样和面料的试穿结果。'
                : '试穿在这台设备上完成。'}
              {r.adjustment && '纸样已调整 ' + r.adjustment.rounds.length + ' 轮。'}
            </p>
          )}
          <Option
            label="试穿方式"
            value={held ? 1 : 0}
            onChange={(v) => hold(v === '1')}
            disabled={busy}
          >
            <option value="0">自由滑动</option>
            <option value="1">辅助固定</option>
          </Option>
        </>
      )}
      <Option
        label="纸样"
        value={mode}
        onChange={(v) => grade(v === 'balanced' ? 'balanced' : +v)}
        disabled={busy}
      >
        <option value="balanced">按身材调整</option>
        <option value="150">参考图 · 150 cm</option>
      </Option>
      {mode === 150 && <p>150 cm 是用来对比的假设宽度，原图没有标注印刷尺寸。</p>}
      {fit.adjusted && (
        <Option
          label="调整对比"
          value={fit.original ? 1 : 0}
          onChange={(v) => fit.compare(v === '1')}
          disabled={busy}
        >
          <option value="0">调整后</option>
          <option value="1">调整前</option>
        </Option>
      )}
      <button class="fit-action" disabled={busy} onClick={() => fit.command('solve')}>
        <RotateCw />
        重新模拟试穿
      </button>
    </details>
  )
}

// Keep the last successful blank for this in-memory body. Changing art
// must not silently switch a wearer back to another fabric or allowance.
const lastFit = new WeakMap<
  MeshData,
  { mode: 'balanced' | number; fabric: Fabric; margin: number }
>()
export default function PrintPanel({
  mesh,
  show,
  reveal,
  art,
  lines,
  setLines,
  back,
  busy,
  error,
  task,
  progress,
  cancel,
  saved,
}: Props) {
  const directModel = directInk(art.source)
  const [scale, setScale] = useState(directModel ? 15 : 0)
  const [format, setFormat] = useState<Format>('png')
  const [direct, setDirect] = useState(false)
  const [margin, setMargin] = useState(() => lastFit.get(mesh)?.margin ?? 6)
  const [mode, setMode] = useState<'balanced' | number>(() => lastFit.get(mesh)?.mode ?? 'balanced')
  const [fabric, setFabric] = useState<Fabric>(() => lastFit.get(mesh)?.fabric ?? 'CL02')
  const [held, hold] = useState(false)
  const [flat, choose] = useState(false)
  const [saving, setSaving] = useState('')
  const scroll = useRef<HTMLDivElement>(null)
  const fit = useFitting(mesh, mode, fabric)
  const pair = fit.selected
  const trial = held ? pair?.supported : pair?.contact
  const transfer = useTransfer(
    mesh,
    art,
    fit.valid ? pair?.contact : undefined,
    margin,
    format,
    scale,
  )
  const { layout, done, output, active, preparing, sheet, target } = transfer
  const isFlat = flat && !!sheet
  useLayoutEffect(() => {
    if (layout && fit.valid) lastFit.set(mesh, { mode, fabric, margin })
  }, [layout, fit.valid, mode, fabric, margin, mesh])
  // Only show a layout assembled from the pixels that came back from this
  // print job. The original artwork is never a substitute for this sheet.
  useLayoutEffect(() => {
    if (!isFlat || !sheet) return
    show({ ...art, sheet })
    return () => show()
  }, [art, sheet, isFlat, show])
  function switchView(next: boolean) {
    choose(next)
    reveal()
    scroll.current?.scrollTo(0, 0)
  }
  const cm = layout?.cm ?? trial?.report.sheetWidthCm ?? 0
  const { size, outputPpi, available, cmHeight } = plan(art.source, scale, cm)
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
  const canAdjust = mode === 'balanced' && trial?.report.customBody
  const working = busy || !!active || fit.running || !!preparing
  const stage = busy
    ? saving || '正在保存'
    : fit.running
      ? fit.caption || '正在准备试穿'
      : preparing
        ? '正在排列裁片'
        : active
          ? active.progress >= 64
            ? '正在检查图案'
            : active.progress < 9
              ? '正在对齐图案'
              : transfer.previewing
                ? '正在试印图案'
                : '正在生成印花'
          : ''
  const fraction = active?.progress ?? (busy && progress ? progress : undefined)
  function save(kind: 'print' | 'model' | 'lines') {
    if (!file || !layout || !done || !trial || working) return
    if (kind === 'print' && !direct) return download(file, done.name)
    setSaving(
      kind === 'lines' ? '正在绘制缝线' : kind === 'model' ? '正在保存模型' : '正在保存印花',
    )
    task(async (controls) => {
      if (kind === 'print') {
        await saveChecked(file, done.name, controls.signal)
        saved()
      } else if (kind === 'model') {
        const bytes = await sewnPrintGLB(
          trial,
          done.readback,
          layout.cm,
          controls.signal,
          layout.blank.net,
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
  function grade(next: 'balanced' | number) {
    hold(false)
    setMode(next)
  }
  function adjust() {
    hold(false)
    if (mode !== 'balanced') grade('balanced')
    else if (fit.adjusted) fit.compare(false)
    else if (canAdjust) fit.command('adjust')
    else return back()
    switchView(false)
  }
  const problem = fit.error || transfer.error || error
  const failed =
    pair &&
    (!pair.contact.report.digitalPass
      ? pair.contact
      : !pair.supported.report.digitalPass
        ? pair.supported
        : undefined)
  const report = failed?.report
  let action: ComponentChildren
  if (working) {
    const stop = busy ? cancel : fit.running ? fit.cancel : active ? transfer.cancel : undefined
    action = (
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
          <button aria-label="取消" onClick={stop}>
            <X size={16} strokeWidth={2.8} />
          </button>
        )}
      </div>
    )
  } else if (!trial) {
    action = (
      <button class="primary" onClick={() => fit.command('reuse')}>
        重新试穿
      </button>
    )
  } else if (!fit.valid) {
    action = (
      <button class="primary" onClick={adjust}>
        {mode !== 'balanced'
          ? '按身材调整'
          : fit.adjusted
            ? '使用调整后的纸样'
            : canAdjust
              ? '调整版型'
              : '返回设计'}
      </button>
    )
  } else if (!layout) {
    action = (
      <button class="primary" onClick={() => (margin !== 6 ? setMargin(6) : fit.command('solve'))}>
        {margin !== 6 ? '恢复 6 mm 缝份' : '重新试穿'}
      </button>
    )
  } else if (!output || transfer.error) {
    action = (
      <button class="primary" onClick={transfer.retry}>
        <RotateCw /> {transfer.error ? '重试' : '继续转印'}
      </button>
    )
  } else if (fail) {
    action = higher ? (
      <button class="primary" onClick={() => setScale(higher.value)}>
        改用 {higher.size.width} 像素
      </button>
    ) : (
      <button class="primary" onClick={back}>
        检查原设计
      </button>
    )
  } else if (file) {
    action = (
      <button class="primary" onClick={() => save('print')}>
        <Download />
        {low ? '保存校样' : '保存印花'} {format.toUpperCase()}
      </button>
    )
  } else {
    action = (
      <button class="primary" disabled={!available || !target} onClick={transfer.prepare}>
        <WandSparkles />
        {low ? '生成校样' : '生成高清版图'}
      </button>
    )
  }
  useLayoutEffect(() => {
    if (problem || fail || report || file) scroll.current?.scrollTo(0, 0)
  }, [problem, fail, report, file])
  return (
    <>
      <header class="panel-title fit-title">
        <div class="fit-tabs" role="group" aria-label="版图视图">
          <button aria-pressed={!isFlat} onClick={() => switchView(false)}>
            <Shirt />
            上身效果
          </button>
          <button aria-pressed={isFlat} disabled={!sheet} onClick={() => switchView(true)}>
            <Layers />
            平面版图
          </button>
        </div>
      </header>
      <div class="panel-scroll fitting" ref={scroll}>
        {problem ? (
          <div class="fit-note warn" role="alert">
            <CircleAlert />
            <div>
              <strong>{problem}</strong>
            </div>
          </div>
        ) : report && !working ? (
          <div class="fit-note warn" role="alert">
            <CircleAlert />
            <div>
              <strong>需要调整版型</strong>
              <p>{issue(report)}</p>
            </div>
          </div>
        ) : fail ? (
          <div class="fit-note warn" role="alert">
            <CircleAlert />
            <div>
              <strong>印花文件检查未通过</strong>
              <p>
                {rejected(done.proof)}
                {higher ? '试试更高的分辨率。' : '请核对原设计。'}
              </p>
            </div>
          </div>
        ) : file ? (
          <div class="fit-note passed" role="status">
            <CircleCheck />
            <div>
              <strong>{low ? '仅供看样，不建议印刷' : '印花文件检查通过'}</strong>
              <p>
                {size.width} × {size.height} px · {outputPpi.toFixed(0)} PPI
              </p>
            </div>
          </div>
        ) : null}
        {trial && (
          <PrintedSuit
            key={mode + '-' + fabric + '-' + fit.original}
            active={!isFlat}
            art={art}
            trial={trial}
            readback={output?.readback}
            net={layout?.blank.net}
            proof={output?.proof}
            show={show}
            reveal={reveal}
          />
        )}
        {isFlat && (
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
                {lines !== 'outline' && <span>沿蓝线缝合</span>}
                <span>沿粉线裁剪</span> 参考线单独保存。
              </p>
            )}
          </>
        )}
        {file && (
          <div class="fit-assets">
            <button disabled={working} class="fit-action" onClick={() => save('lines')}>
              <ScanLine />
              保存缝线和裁剪线<span>PNG</span>
            </button>
            <button disabled={working} class="fit-action" onClick={() => save('model')}>
              <Box />
              保存试穿模型<span>GLB</span>
            </button>
          </div>
        )}
        {fit.running && !trial && (
          <div class="fit-wait">
            <div class="fit-note">
              <Shirt />
              <div>
                <strong>先试穿，再印图案</strong>
                <p>正在让空白裁片贴合你的身材。上方显示的是原设计。</p>
              </div>
            </div>
            {fit.detail && (
              <details class="readings">
                <summary>查看进度</summary>
                <p>{fit.detail}</p>
              </details>
            )}
          </div>
        )}
        {fit.valid && layout && (
          <>
            <div class="fit-row">
              <span>印花尺寸</span>
              <span>
                {cm.toFixed(1)} × {cmHeight.toFixed(1)} cm
              </span>
            </div>
            <Option
              label="分辨率"
              value={scale}
              onChange={(v) => setScale(+v)}
              disabled={busy || (!!active && !transfer.previewing)}
            >
              {options.map((p) => (
                <option value={p.value}>
                  {p.size.width} × {p.size.height} px
                </option>
              ))}
            </Option>
            {low ? (
              <p class="warn">
                按当前尺寸打印，细节可能模糊。
                {higher ? '请提高分辨率。' : '请换用更清晰的原图。'}
              </p>
            ) : (
              !done && output && <p>当前为预览，生成后会用高清文件再次检查图案。</p>
            )}
            {done && <Result proof={done.proof} />}
          </>
        )}
        <div class="fit-config">
          <Option
            label="面料"
            value={fabric}
            onChange={(v) => {
              hold(false)
              setFabric(v as Fabric)
            }}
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
          <Option
            label="保存格式"
            value={format}
            onChange={(v) => setFormat(v as Format)}
            disabled={busy || (!!active && !transfer.previewing)}
          >
            <option value="png">整张 PNG</option>
            <option value="zip">分片 ZIP</option>
          </Option>
          <TrialDetails
            fit={fit}
            mode={mode}
            grade={grade}
            busy={busy || fit.running}
            hold={hold}
            held={held}
          />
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
        </div>
        <p>
          试穿模型仅供预览。打印时请使用原尺寸印花，关闭自动缩放。透明区域不印色，模拟仍按整件裁片计算。实际松紧还需打样确认。
        </p>
        <button class="fit-action" disabled={busy} onClick={back}>
          <FileImage />
          返回设计
        </button>
      </div>
      <footer class="actions fit-footer">{action}</footer>
    </>
  )
}
