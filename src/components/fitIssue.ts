import { fields, type Key } from '../engine/measurements.ts'
import { bandStatus } from '../simulation/sewn/criteria.ts'
import { wornSeam } from '../simulation/sewn/labels.ts'
import type { Trial } from '../simulation/sewn/trial.ts'

type Finding = { message: string; key?: Key }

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
  if (!r.bandPass || !r.corePass) return { message: '部分位置无法测量，暂时无法判断松紧。' }
  return { message: '还无法确认所有裁片都能顺利缝合。' }
}
