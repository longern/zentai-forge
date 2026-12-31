import { fields, type Key } from '../engine/measurements.ts'
import { bandStatus } from '../simulation/sewn/criteria.ts'
import { wornSeam } from '../simulation/sewn/labels.ts'
import type { Trial } from '../simulation/sewn/trial.ts'

type Finding = { message: string; key?: Key }
type Interruption = { message: string; action: 'check' | 'device' | 'retry' }

// These conflicts exist before the paper is relaxed. Repeating the same
// simulation or changing the fabric cannot remove them.
export function placementIssue(r: Trial['report']) {
  if (r.bodyCross) return '人体模型有部分重叠，暂时无法试穿。'
  if (r.baseline.body || r.baseline.self) return '衣服没能套在模型上，暂时无法判断松紧。'
}

export function fitInterruption(error: unknown): Interruption {
  const detail = error instanceof Error ? error.message : ''
  if (/WebGPU|GPUDevice|device (?:was )?lost/i.test(detail))
    return {
      action: 'device',
      message: '当前浏览器无法试穿。请更新浏览器，或换用支持 WebGPU 的设备。',
    }
  if (/局部接触|接触面在局部|无法约束截线|截线没有闭合|截线未与人台/.test(detail))
    return { action: 'check', message: '布料没能贴合模型，暂时无法判断松紧。' }
  if (/纸样边界自交|纸样存在翻面|放码后有翻折/.test(detail))
    return { action: 'check', message: '裁片有折叠或重叠，暂时无法试穿。' }
  return { action: 'retry', message: '试穿中断，请重新生成版型。' }
}

function circumference(key: Key, loose: boolean): Finding {
  const where = fields[key][0].replace(/围$/, '')
  const area =
    key === 'neck'
      ? '领口'
      : key === 'midThigh'
        ? '大腿中段'
        : key === 'underbust'
          ? '胸部下缘'
          : where.length === 1
            ? where + '部'
            : where
  return { key, message: '试穿时' + area + (loose ? '偏松。' : '偏紧。') }
}

// Offer a specific measurement only when the simulated cross-section
// supports it. A solver or seam failure cannot identify a mistyped size.
export function fitIssue(r: Trial['report']): Finding {
  const initial = placementIssue(r)
  if (initial) return { message: initial }
  const limit = r.thresholds
  if (r.closed.body || r.open.body || !r.coverage.enclosed)
    return { message: '衣服没能完整包住身体，暂时无法判断松紧。' }
  if (r.open.self || r.closed.self || r.open.reversed || r.closed.reversed)
    return { message: '有些裁片叠在了一起，暂时无法判断松紧。' }
  if (Math.max(r.open.travelMax, r.closed.travelMax) >= limit.travelMaxMm)
    return { message: '试穿时布料滑动过多，无法确认图案位置。' }
  const core = r.rings.find((x) => x.extension < limit.coreMin || x.extension > limit.coreMax)
  if (core) return circumference(core.key, core.extension < limit.coreMin)
  const band = r.bands.find((x) => bandStatus(x.key, x.extension) === 'fail')
  if (band && Number.isFinite(band.extension))
    return circumference(band.key, band.extension < limit.bandMin)
  const gap = r.seams.runs.find((x) => x.gapMax > limit.gapMaxMm)
  if (gap) return { message: wornSeam(gap.key) + '的两边没能合拢。' }
  const feed = r.seams.runs.find((x) => x.maxFeed > limit.feedMax)
  if (feed) return { message: wornSeam(feed.key) + '的缝边长短相差过大，缝合后可能起皱。' }
  if (Math.max(r.closed.peak, r.open.peak) > limit.extensionMax)
    return { message: '部分位置拉得太紧，可能影响活动。' }
  const misplaced = r.routes?.runs.find((x) => !x.passed)
  if (misplaced) {
    const side = misplaced.key.endsWith('-L') ? '右' : '左'
    if (misplaced.rule === 'footSide') return { message: side + '脚的接缝偏离了脚掌侧边。' }
    return { message: wornSeam(misplaced.key) + '的缝线偏离了预定位置。' }
  }
  if (!r.bandPass || !r.corePass) return { message: '部分位置无法测量，暂时无法判断松紧。' }
  return { message: '还无法确认所有裁片都能顺利缝合。' }
}
