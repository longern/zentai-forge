import { ChevronLeft, ChevronRight } from 'lucide-preact'
import { screens } from '../simulation/sewn/criteria'
import { panelNames } from '../simulation/sewn/labels'
import type { StretchDetail, StretchTarget } from '../print/stretch'

type Props = {
  detail: StretchDetail
  change: (value: StretchTarget) => void
}

export default function StretchReview({ detail: { peak, row, angle }, change }: Props) {
  const scale = row && Math.max(row.x, row.y, row.worn)
  const minimum = row && row.worn / (1 + screens.planningMax)
  return (
    <section class="stretch-review" aria-label="局部伸长对照">
      {row && scale && minimum ? (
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
          <table aria-label="两侧净缝线与合缝长度">
            <thead>
              <tr>
                <th>同一段</th>
                <th>长度</th>
                <th>沿缝伸长</th>
              </tr>
            </thead>
            <tbody>
              {[row.x, row.y, row.worn].map((v, i) => {
                const strain = row.worn / v - 1
                return (
                  <tr key={i}>
                    <th scope="row">{['净样 A', '净样 B', '合缝后'][i]}</th>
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
          {angle != null && <p>峰值方向与这段缝线夹角 {angle.toFixed(1)}°。</p>}
          {minimum > Math.min(row.x, row.y) && (
            <p>
              若合缝长度保持不变，按 {(screens.planningMax * 100).toFixed(0)}% 伸长估算，每边净线需{' '}
              {minimum.toFixed(2)} mm。调整后须重新试缝。
            </p>
          )}
          {!peak && (
            <button class="stretch-link" onClick={() => change('peak')}>
              返回整件峰值
            </button>
          )}
        </>
      ) : peak ? (
        <>
          <strong>
            {peak.panel} · {panelNames[peak.panel[0]]} · 片内峰值
          </strong>
          <p>
            沿最大伸长方向，净样的 10 mm 变为 {(10 * (1 + peak.extension)).toFixed(2)}{' '}
            mm。标出的三角面没有与缝线共边。
          </p>
        </>
      ) : null}
    </section>
  )
}
