import { useLayoutEffect, useMemo, useState, useEffect } from 'preact/hooks'
import { ChevronDown, Focus, Scan, Shirt, Spline, StretchHorizontal } from 'lucide-preact'
import type { Artwork, Design } from '../engine/art'
import type { Readback } from '../print/plan'
import { sewnField, visibleStitches, type PrintedLayer } from '../print/sewn'
import {
  locateLoad,
  locateStretch,
  stretchCaption,
  stretchDetail,
  tightestStep,
  type StretchTarget,
} from '../print/stretch'
import StretchReview from './StretchReview'
import type { ComponentChildren } from 'preact'
import { seamOverlay, type Field } from '../simulation/field'
import { seamPlacement, wornSeam } from '../simulation/sewn/labels'
import { atClosure } from '../simulation/sewn/frames'
import type { Trial } from '../simulation/sewn/trial'
import { overlay, type Proof } from '../print/proof'

export type PrintView = Artwork & { field?: Field; complete?: boolean; zoom?: Field['focus'] }

type Props = {
  art: Design
  reset: number
  details: () => void
  children?: ComponentChildren
  trial: Trial
  proof?: Proof
  net?: Float32Array
  readback?: Readback
  show: (view?: PrintView) => void
  reveal: () => void
}

const parts = {
  all: '全身',
  feet: '脚底',
  left: '左手掌',
  right: '右手掌',
  chest: '胸前',
  back: '后背',
}
function seamGroup(key: string) {
  if (/^(crown|hoodDart|neck)-/.test(key)) return '头颈'
  if (/^(frontArm|backArm|sleeve)-/.test(key)) return '肩膀和手臂'
  if (/^(cuff|thumb)/.test(key)) return '手掌和拇指'
  if (key.startsWith('finger')) return '四指'
  if (/^(foot|heel)/.test(key)) return '脚掌和脚跟'
  if (key.startsWith('inseam-')) return '裤腿'
  return '躯干和后裆'
}

type Part = keyof typeof parts
const layers = { art: '图案', pieces: '裁片', stretch: '拉伸', load: '压力' }
type Layer = PrintedLayer | 'errors' | 'distortion' | 'source'

// Frame the same region of both meshes, in the wearer's coordinate system.
// Panel names use the *front drawing's* left/right, opposite the wearer's.
function framePart(part: Part, trial: Trial): Field['focus'] {
  if (part === 'all') return
  const { block: b, points } = trial
  const ids = new Set<number>()
  const palm = part === 'left' || part === 'right'
  const side = part === 'left' ? 'R' : 'L'
  const torso = part === 'chest' || part === 'back'
  const seams = torso
    ? b.seams.filter(({ key }) => /^(frontArm|backArm|waistDart|side)-/.test(key))
    : []
  if (torso) {
    for (const s of seams) for (const i of s.points) ids.add(b.weld[i])
  } else {
    for (let f = 0; f < b.panel.length; f++) {
      const key = b.panels[b.panel[f]]
      if (palm ? key === 'C-' + side || key === 'D-' + side : key.startsWith('B-'))
        for (let i = f * 3; i < f * 3 + 3; i++) ids.add(b.sewn[i])
    }
  }
  if (!ids.size) return
  const segments = new Float32Array(ids.size * 3)
  let i = 0
  for (const id of ids) for (let j = 0; j < 3; j++) segments[i++] = points[id * 4 + j] * 0.001
  return {
    segments,
    seam: -100 - Object.keys(parts).indexOf(part),
    pitch: palm ? -0.88 : torso ? 0 : -Math.PI / 2,
    yaw: palm ? (side === 'R' ? 1.25 : -1.25) : part === 'back' ? Math.PI : 0,
  }
}

export default function PrintedSuit({
  art,
  reset,
  details,
  children,
  trial,
  proof,
  net,
  readback,
  show,
  reveal,
}: Props) {
  const [part, zoom] = useState<Part>('all')
  const [style, styleAs] = useState<Layer>('art')
  const [seam, select] = useState(-2)
  const [spot, locatePressure] = useState(false)
  const [target, locate] = useState<StretchTarget>()
  const [stage, seek] = useState(1)
  const ink = !!(readback && net && proof)
  const layer: Layer = ink
    ? style
    : style === 'pieces' || style === 'stretch' || style === 'load'
      ? style
      : 'source'
  const compare = layer === 'source' || layer === 'errors' || layer === 'distortion'
  const ranges = useMemo(
    () => visibleStitches(trial.block.seams, net, readback),
    [trial.block, net, readback],
  )
  const visible = layer === 'art' ? ranges : undefined
  const selected = visible && seam >= 0 && !visible[seam].length ? -2 : seam
  const pressure = layer === 'load' && spot ? trial.report.load : undefined
  const reference = compare && seam >= 0
  const close = useMemo(
    () => (reference ? seamOverlay(trial, seam).focus : framePart(part, trial)),
    [part, trial, reference, seam],
  )
  const frame = useMemo(() => {
    if (layer !== 'art' || stage === 1) return
    return atClosure(trial, stage * (trial.waypoint ? 3 : 2))
  }, [trial, layer, stage])
  const detail = useMemo(() => {
    if (layer === 'stretch' && target) return stretchDetail(trial, target)
  }, [layer, trial, target])
  const preview = useMemo(() => {
    try {
      if (layer === 'source') return { art }
      if (layer === 'errors' || layer === 'distortion')
        return { art: { canvas: art.canvas, name: art.name, binding: overlay(proof!, layer) } }
      const field = sewnField(trial, layer, selected !== -2, selected, frame, net, visible)
      return {
        art: {
          canvas: art.canvas,
          name: art.name,
          body: layer === 'art' ? art.body : undefined,
          readback: layer === 'art' ? readback : undefined,
          field: pressure
            ? locateLoad(trial, field)
            : detail
              ? locateStretch(trial, field, detail)
              : field,
        },
      }
    } catch (e) {
      return { error: e instanceof Error ? e.message : '无法显示试穿效果。' }
    }
  }, [art, trial, layer, selected, visible, frame, detail, pressure, net, readback, proof])
  useLayoutEffect(() => {
    show(
      preview?.art
        ? { ...preview.art, zoom: close, complete: layer === 'art' && stage === 1 }
        : undefined,
    )
    return () => show()
  }, [preview, close, show, layer, stage])
  function change(next: Layer) {
    locatePressure(false)
    styleAs(next)
    locate(undefined)
    seek(1)
    if (detail?.row) select(detail.row.seam)
    reveal()
  }
  function review(where?: StretchTarget) {
    change('stretch')
    select(-2)
    zoom('all')
    locate(where)
  }
  function choosePart(p: Part) {
    locatePressure(false)
    select(-2)
    zoom(p)
    locate(undefined)
    seek(1)
    reveal()
  }
  useEffect(() => {
    if (reset) {
      change('art')
      select(-2)
    }
  }, [reset])
  const groups = useMemo(() => {
    const groups: Record<string, { key: string; i: number }[]> = {}
    trial.block.seams.forEach(({ key }, i) => {
      if (visible && !visible[i].length) return
      const group = seamGroup(key)
      const items = (groups[group] ??= [])
      items.push({ key, i })
    })
    return groups
  }, [trial.block, visible])
  const interval = detail?.row
  const current = compare ? -2 : (interval?.seam ?? selected)
  const showSeams = current !== -2
  const focused = current >= 0
  const currentSeam = focused
    ? wornSeam(trial.block.seams[current].key)
    : showSeams
      ? '全部缝线'
      : '查看缝线'
  const chooser = (
    <label class="pocket">
      {currentSeam} <ChevronDown size={14} />
      <select
        aria-label="成衣缝线"
        value={String(current)}
        onChange={(e) => {
          const next = +e.currentTarget.value
          locatePressure(false)
          if (layer === 'stretch' && next >= 0) return review(tightestStep(trial, next))
          if (compare) change(ink ? 'art' : 'pieces')
          zoom('all')
          locate(undefined)
          select(next)
          reveal()
        }}
      >
        <option value="-2">隐藏缝线</option>
        <option value="-1">全部缝线</option>
        {Object.entries(groups).map(([title, items]) => (
          <optgroup key={title} label={title}>
            {items.map(({ key, i }) => (
              <option key={key} value={i}>
                {wornSeam(key)}
              </option>
            ))}
          </optgroup>
        ))}
      </select>
    </label>
  )
  return (
    <section class="garment" aria-label="缝合检查">
      <div class="fit-tabs" role="group" aria-label="对照图案">
        <button aria-pressed={compare} onClick={() => change('source')}>
          原设计
        </button>
        <button aria-pressed={!compare} disabled={!ink} onClick={() => change('art')}>
          缝合后
        </button>
      </div>
      {preview?.error && (
        <p role="alert" class="error">
          {preview.error}
        </p>
      )}
      <div class="inspect-tools">
        <label class="pocket">
          <Scan size={17} />
          {focused || reference ? '查看部位' : parts[part]} <ChevronDown size={14} />
          <select
            aria-label="查看部位"
            value={focused || reference ? '' : part}
            onChange={(e) => choosePart(e.currentTarget.value as Part)}
          >
            {(focused || reference) && (
              <option value="" disabled hidden>
                查看部位
              </option>
            )}
            {Object.entries(parts).map(([id, label]) => (
              <option key={id} value={id}>
                {label}
              </option>
            ))}
          </select>
        </label>
        <button
          class="quick-seams"
          aria-pressed={showSeams}
          onClick={() => {
            if (compare || layer !== 'art') change(ink ? 'art' : 'pieces')
            select(showSeams ? -2 : reference ? seam : -1)
            reveal()
          }}
        >
          <Spline size={17} />
          {showSeams ? '隐藏缝线' : '显示缝线'}
        </button>
      </div>
      {showSeams && (
        <>
          <div class="inspect-tools">
            {chooser}
            {focused ? (
              <button
                onClick={() => {
                  if (!interval) return review(tightestStep(trial, current))
                  change(ink ? 'art' : 'pieces')
                  select(current)
                }}
              >
                {interval ? <Shirt size={16} /> : <StretchHorizontal size={16} />}
                {interval ? (ink ? '看图案' : '看裁片') : '看拉伸'}
              </button>
            ) : (
              stage === 1 && (
                <span class="expert-caption">
                  {visible
                    ? '显示布面上的 ' + visible.filter((line) => line.length).length + ' 条缝线'
                    : seamPlacement(trial.report.routes, -1)}
                </span>
              )
            )}
          </div>
          {focused && stage === 1 && (
            <p class="review-note" aria-live="polite">
              {interval ? stretchCaption(interval) : seamPlacement(trial.report.routes, current)}
            </p>
          )}
        </>
      )}
      <details
        class="readings expert-check"
        onToggle={(e) => {
          if (e.currentTarget.open) details()
        }}
      >
        <summary>更多检查</summary>
        {art.body && <p>裁片、拉伸和压力按完整纸样计算，不含开口改版。</p>}
        <div class="inspect-tools">
          <label class="pocket">
            <Shirt size={17} />
            {layer === 'source'
              ? '原设计'
              : layer === 'errors'
                ? '色差'
                : layer === 'distortion'
                  ? '形变'
                  : layers[layer]}{' '}
            <ChevronDown size={14} />
            <select
              aria-label="显示内容"
              value={layer}
              onChange={(e) => change(e.currentTarget.value as Layer)}
            >
              {(Object.keys(layers) as PrintedLayer[]).map((k) => (
                <option key={k} value={k} disabled={k === 'art' && !ink}>
                  {layers[k]}
                </option>
              ))}
              <option value="source">原设计</option>
              {ink && (
                <optgroup label="在原设计上标出">
                  <option value="errors">色差</option>
                  <option value="distortion">形变</option>
                </optgroup>
              )}
            </select>
          </label>
          <span class="expert-caption">显示内容</span>
        </div>
        {layer === 'stretch' || layer === 'load' ? (
          <>
            <div class="suit-key">
              <span>0</span>
              <i />
              <span>{layer === 'stretch' ? '拉长 50% 及以上' : '3 kPa 以上'}</span>
            </div>
            {pressure ? (
              <>
                <div class="fit-row">
                  <strong>{pressure.hotspot.zone} · 压力最高</strong>
                  <button onClick={() => choosePart('all')}>查看全身</button>
                </div>
                <details class="readings">
                  <summary>
                    查看压力估算<span>约 {pressure.peak.toFixed(2)} kPa</span>
                  </summary>
                  <p>
                    黄圈标出站立时估算压力最高的点。单点数值受网格疏密影响，实际压力需试穿测量。
                  </p>
                  {pressure.hotspot.patches.map((patch) => (
                    <div key={patch.radiusMm} class="fit-row">
                      <span>周围 {patch.radiusMm} 毫米内平均</span>
                      <span>
                        {patch.nodes > 1 ? patch.meanKPa.toFixed(2) + ' kPa' : '仅一个测点'}
                      </span>
                    </div>
                  ))}
                </details>
              </>
            ) : layer === 'load' ? (
              <p>暖色区域受力更大。颜色来自静止站姿的估算，实际压力需试穿测量。</p>
            ) : null}
          </>
        ) : layer === 'errors' && proof ? (
          <p>橙红色表示有采样点与原图颜色不符，共 {proof.overall.failed.toLocaleString()} 个点。</p>
        ) : layer === 'distortion' ? (
          <p>橙红色标出图案摊平后变形较大的位置。想看哪里最紧，请选「拉伸」。</p>
        ) : null}
        {detail && (
          <>
            <div class="fit-row">
              <strong>{detail.row?.title ?? '局部拉伸'}</strong>
              <button onClick={() => review()}>查看全身</button>
            </div>
            {detail.peak && (
              <p>
                这里拉伸最多。10 厘米的布相当于拉到 {(10 * (1 + detail.peak.extension)).toFixed(1)}{' '}
                厘米。
              </p>
            )}
            <details class="readings">
              <summary>查看测量数据</summary>
              <StretchReview detail={detail} change={review} />
            </details>
          </>
        )}
        {layer === 'art' && trial.report.digitalPass && (
          <label class="progress-sew">
            <button type="button" onClick={() => seek(stage === 1 ? 0 : 1)}>
              {stage === 1 ? '拆开' : '缝合'}
            </button>
            <input
              aria-label="缝合进度"
              type="range"
              min="0"
              max="1"
              step=".005"
              value={stage}
              onInput={(e) => seek(+e.currentTarget.value)}
            />
            <span>
              {stage === 1 ? '已缝合' : stage === 0 ? '已拆开' : (frame?.label ?? '缝合中')}
            </span>
          </label>
        )}
        <div class="inspect-extra">
          {layer === 'load' ? (
            !spot && (
              <button
                onClick={() => {
                  choosePart('all')
                  locatePressure(true)
                }}
              >
                <Focus size={18} />
                查看受力点
              </button>
            )
          ) : (
            <button
              onClick={() => review(detail ? undefined : 'peak')}
              disabled={!!detail && !!detail.peak}
            >
              <StretchHorizontal size={18} />
              {detail?.peak ? '已定位' : '查看最紧处'}
            </button>
          )}
          {!showSeams && chooser}
        </div>
        {children}
      </details>
    </section>
  )
}
