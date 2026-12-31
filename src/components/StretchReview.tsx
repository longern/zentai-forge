import { ChevronLeft, ChevronRight } from 'lucide-preact'
import { useState } from 'preact/hooks'
import { screens } from '../simulation/sewn/criteria'
import { panelNames } from '../simulation/sewn/labels'
import type { StretchDetail, StretchTarget } from '../print/stretch'

type Props = {
  detail: StretchDetail
  change: (value: StretchTarget) => void
}

const views = ['这一段', '整条缝', '布面张力'] as const

export default function StretchReview({
  detail: { peak, row, angle, total, tension },
  change,
}: Props) {
  const [mode, select] = useState<(typeof views)[number]>(views[0])
  const lengths = mode === '整条缝' ? total : row
  const scale = lengths && Math.max(lengths.x, lengths.y, lengths.worn)
  const minimum = row && row.worn / (1 + screens.planningMax)
  return (
    <section class="stretch-review" aria-label="局部伸长对照">
      {row && lengths && tension && scale && minimum ? (
        <>
          <div class="stretch-nav">
            <button
              aria-label="上一段缝线"
              disabled={row.step === 0}
              onClick={() => change({ seam: row.seam, step: row.step - 1 })}
            >
              <ChevronLeft />
            </button>
            <strong>
              {row.title} · 第 {row.step + 1} / {row.count} 段
            </strong>
            <button
              aria-label="下一段缝线"
              disabled={row.step === row.count - 1}
              onClick={() => change({ seam: row.seam, step: row.step + 1 })}
            >
              <ChevronRight />
            </button>
          </div>
          <div class="stretch-modes" role="group" aria-label="缝线读数">
            {views.map((label) => (
              <button key={label} aria-pressed={label === mode} onClick={() => select(label)}>
                {label}
              </button>
            ))}
          </div>
          {mode === '布面张力' ? (
            <>
              <table class="membrane" aria-label="这段缝线两侧的布面张力">
                <thead>
                  <tr>
                    <th>估算值</th>
                    <th>沿缝</th>
                    <th>垂直缝线</th>
                  </tr>
                </thead>
                <tbody>
                  {tension.map(({ axial, opening }, i) => (
                    <tr key={i}>
                      <th scope="row">布面 {i ? 'B' : 'A'}</th>
                      <td>{axial.toFixed(1)} N/m</td>
                      <td>{opening.toFixed(1)} N/m</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p>
                按两侧相邻布面估算。沿缝表示顺着缝线的张力，垂直方向的正值表示向两边拉开。单位为每米原布上的力，不能据此判断缝线强度或皮肤压强。
              </p>
            </>
          ) : (
            <>
              <table aria-label="两侧净缝线与上身长度">
                <thead>
                  <tr>
                    <th>{mode === '整条缝' ? '全长' : '分段'}</th>
                    <th>长度</th>
                    <th>沿缝伸长</th>
                  </tr>
                </thead>
                <tbody>
                  {[lengths.x, lengths.y, lengths.worn].map((v, i) => {
                    const strain = lengths.worn / v - 1
                    return (
                      <tr key={i}>
                        <th scope="row">{['缝边 A', '缝边 B', '上身后'][i]}</th>
                        <td>
                          <i aria-hidden="true">
                            <span style={{ width: (v / scale) * 100 + '%' }} />
                          </i>
                          {v.toFixed(2)} mm
                        </td>
                        <td class={i < 2 && strain > screens.extensionMax ? 'warn' : ''}>
                          {i === 2 ? '—' : (strain * 100).toFixed(2) + '%'}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
              <p>
                缝前两边相差 {Math.abs(lengths.x - lengths.y).toFixed(2)} mm。
                {mode === '整条缝'
                  ? '整条缝的平均伸长可能掩盖局部过紧。'
                  : angle != null && <>拉伸最大的方向与缝线夹角为 {angle.toFixed(1)}°。</>}
              </p>
              {mode === '这一段' && minimum > Math.min(row.x, row.y) && (
                <p>
                  若上身长度保持不变，按 {(screens.planningMax * 100).toFixed(0)}%
                  伸长估算，每边净线需 {minimum.toFixed(2)} mm。调整后须重新试缝。
                </p>
              )}
            </>
          )}
          {!peak && (
            <button class="stretch-link" onClick={() => change('peak')}>
              查看全身最紧处
            </button>
          )}
        </>
      ) : peak ? (
        <>
          <strong>
            {peak.panel} · {panelNames[peak.panel[0]]} · 裁片内部
          </strong>
          <p>
            沿拉伸最大的方向，10 mm 的布变为 {(10 * (1 + peak.extension)).toFixed(2)}{' '}
            mm。这里位于裁片内部。
          </p>
        </>
      ) : null}
    </section>
  )
}
