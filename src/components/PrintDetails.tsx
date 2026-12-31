import type { ComponentChildren } from 'preact'
import { ChevronDown, RotateCw } from 'lucide-preact'
import type { Trial } from '../simulation/sewn/trial'
import { panelNames, wornSeam } from '../simulation/sewn/labels'
import type { Proof } from '../print/proof'
import type useFitting from './useFitting'

export function issue(r: Trial['report']) {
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

export function rejected(proof: Proof) {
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

export function Result({ proof }: { proof: Proof }) {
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
              切换「原设计」和「缝合后」即可对照。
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

export function Option({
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

export function TrialDetails({
  fit,
  held,
  hold,
  busy,
}: {
  fit: ReturnType<typeof useFitting>
  held: boolean
  hold: (v: boolean) => void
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
                ? '已复用相同身材、纸样和面料的试穿结果。'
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
      <button class="fit-action" disabled={busy} onClick={() => fit.command('solve')}>
        <RotateCw />
        重新模拟试穿
      </button>
    </details>
  )
}
