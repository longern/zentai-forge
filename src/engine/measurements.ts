// Ranges and stored measurements are in centimetres, independent of display units.
export const fields = {
  height: ['身高', 140, 210, '赤脚靠墙站直，平视前方。量头顶到地面的垂直距离。'],
  head: ['头围', 48, 68, '软尺经过眉弓上方与后脑最突出的位置，水平绕一圈。'],
  chest: ['胸围', 68, 145, '双臂放松，自然呼吸。软尺水平绕过胸部最丰满的位置。'],
  waist: ['腰围', 52, 135, '在肋骨和髋骨之间的自然腰线处水平绕一圈，腹部放松。'],
  hip: ['臀围', 70, 150, '双脚并拢，沿臀部最丰满处水平绕一圈。'],
  shoulder: ['肩宽', 30, 62, '双肩放松，从左肩端骨点水平量到右肩端骨点。'],
  arm: ['臂长', 42, 78, '手臂自然伸直，从肩端骨点量到腕骨。'],
  inseam: ['内腿长', 55, 105, '赤脚站直，在两腿间夹一本书，量裆底处的书脊到地面的垂直距离。'],
  neck: ['颈围', 24, 60, '软尺绕颈根一圈，贴合皮肤，留出自然呼吸的空间。'],
  bicep: ['上臂围', 19, 54, '手臂放松，在上臂最粗的位置绕一圈，软尺与手臂垂直。'],
  wrist: ['腕围', 12, 26, '手掌放松，在腕骨附近最细处绕一圈。'],
  thigh: ['大腿围', 38, 86, '双脚稍分开，在大腿根部最粗的位置水平绕一圈。'],
  calf: ['小腿围', 23, 58, '双脚均匀承重，在小腿最粗的位置水平绕一圈。'],
  ankle: ['踝围', 15, 34, '在脚踝骨上方最细的位置水平绕一圈。'],
  foot: ['脚长', 19, 34, '赤脚踩在纸上，标记脚跟和最长脚趾的端点，量前后距离。'],
  underbust: ['下胸围', 55, 135, '沿胸部下缘贴紧肋骨，保持软尺水平绕一圈。'],
  abdomen: ['腹围', 55, 150, '腹部放松，沿肚脐所在的水平线绕一圈。'],
  highHip: ['上臀围', 62, 150, '在自然腰线与臀部最丰满处之间，经过胯骨上缘水平绕一圈。'],
  elbow: ['肘围', 17, 43, '手臂自然伸直，软尺经过肘尖，垂直于手臂绕一圈。'],
  forearm: ['前臂围', 17, 45, '手掌放松，在肘部下方前臂最粗处绕一圈。'],
  midThigh: ['大腿中围', 30, 76, '找到裆底和膝盖中心的中点，在这个高度水平绕大腿一圈。'],
  knee: ['膝围', 24, 60, '双膝自然伸直，经过膝盖骨中心水平绕一圈。'],
  ball: ['前脚掌围', 15, 35, '赤脚站立，软尺经过大脚趾和小脚趾根部的凸点，绕过脚底一圈。'],
  footWidth: ['脚宽', 6, 15, '赤脚踩在纸上，标记前脚掌两侧最宽处，量左右直线距离。'],
  hand: ['手长', 13, 27, '手掌张平，从腕横纹中点直量到中指指尖。'],
  upperArm: ['上臂长', 19, 43, '手臂自然伸直，从肩端骨点直量到肘关节中心。'],
  waistHeight: ['腰高', 77, 143, '在自然腰线系一根细绳，赤脚站直，从身体侧面垂直量到地面。'],
  kneeHeight: ['膝高', 30, 68, '赤脚站直，量膝盖骨中心到地面的垂直距离。'],
} as const
export type Key = keyof typeof fields
export type Measures = Record<Key, number>
export type Inputs = Partial<Measures>
export const keys = Object.keys(fields) as Key[]
export const common: Key[] = [
  'height',
  'chest',
  'waist',
  'hip',
  'shoulder',
  'arm',
  'inseam',
  'head',
]
export const groups: [string, Key[]][] = [
  ['身高与头颈', ['height', 'head', 'neck']],
  [
    '肩胸与腰臀',
    ['shoulder', 'chest', 'underbust', 'waist', 'waistHeight', 'abdomen', 'highHip', 'hip'],
  ],
  ['手臂与手', ['arm', 'upperArm', 'bicep', 'elbow', 'forearm', 'wrist', 'hand']],
  ['腿部', ['inseam', 'thigh', 'midThigh', 'knee', 'kneeHeight', 'calf', 'ankle']],
  ['脚部', ['foot', 'footWidth', 'ball']],
]
// A short query such as 腰 should find 腰围 and 腰高 before considering
// the section title 肩胸与腰臀. Full group names still find a whole section.
export function matchingSizes(input: string): typeof groups {
  const query = input.trim().toLowerCase()
  if (!query) return groups
  const matches: typeof groups = []
  for (const [title, items] of groups) {
    const found = items.filter(
      (k) => fields[k][0].includes(query) || k.toLowerCase().includes(query),
    )
    if (found.length) matches.push([title, found])
  }
  return matches.length ? matches : groups.filter(([title]) => title.includes(query))
}

// The original 15-dimensional fit is the centre of the optional controls.
export const defaults = {
  height: 175,
  head: 57,
  chest: 96,
  waist: 80,
  hip: 98,
  shoulder: 43,
  arm: 59,
  inseam: 80,
  neck: 37,
  bicep: 31,
  wrist: 17,
  thigh: 55,
  calf: 36,
  ankle: 22,
  foot: 25.5,
} satisfies Inputs

export function invalid(m: Inputs) {
  for (const k of keys) {
    const [name, min, max] = fields[k]
    const v = m[k]
    if (v !== undefined && (!Number.isFinite(v) || v < min || v > max))
      return name + '应在 ' + min + '–' + max + ' cm 之间'
  }
  if (m.height && m.inseam && (m.inseam > m.height * 0.535 || m.inseam < m.height * 0.365))
    return '请核对内腿长与身高的比例'
  if (m.height && m.arm && (m.arm > m.height * 0.415 || m.arm < m.height * 0.255))
    return '请核对臂长与身高的比例'
  if (
    (m.bicep && m.wrist && m.bicep <= m.wrist + 3) ||
    (m.calf && m.ankle && m.calf <= m.ankle + 3) ||
    (m.thigh && m.calf && m.thigh <= m.calf + 3)
  )
    return '请核对四肢围度的比例'
  if (
    (m.kneeHeight && m.inseam && m.kneeHeight >= m.inseam) ||
    (m.waistHeight && m.inseam && m.waistHeight <= m.inseam)
  )
    return '请核对腰高、内腿长和膝高的顺序'
  if (m.upperArm && m.arm && m.upperArm >= m.arm) return '上臂长应小于臂长'
  return ''
}
export const storageKey = 'zf-measures-v2'
// Keep the confirmation next to its measurements, in one atomic write.
// Existing local records are drafts until their owner confirms the body.
export function saveMeasures(values: Inputs, confirmed: boolean, bodyRevision?: string) {
  localStorage.setItem(
    storageKey,
    JSON.stringify(confirmed ? { ...values, confirmed: true, bodyRevision } : values),
  )
  localStorage.removeItem('zf-measures-v1')
}
export function resumeBody(values: Inputs, bodyRevision?: string) {
  try {
    const m = JSON.parse(localStorage.getItem(storageKey) ?? '{}')
    return (
      m.confirmed === true &&
      m.bodyRevision === bodyRevision &&
      keys.every((k) => values[k] === m[k])
    )
  } catch {
    return false
  }
}
export function loadMeasures(): Inputs {
  try {
    // v1 saved all 15 sizes, without recording which ones were typed.
    const m = JSON.parse(
      localStorage.getItem(storageKey) ?? localStorage.getItem('zf-measures-v1') ?? '{}',
    )
    // A former release may have allowed a different range or combination.
    // Keep numeric entries visible for correction even if the fit is invalid.
    return Object.fromEntries(
      keys.filter((k) => Object.hasOwn(m, k) && Number.isFinite(m[k])).map((k) => [k, m[k]]),
    )
  } catch {
    /* Private browsing may disable local storage. */
  }
  return {}
}

export async function restoreMeasurements<T extends { residual: number }>(
  values: Inputs,
  make: (sizes: Inputs) => Promise<T>,
) {
  const warning = invalid(values)
  if (!warning) {
    try {
      const mesh = await make(values)
      if (Number.isFinite(mesh.residual) && mesh.residual <= 1) return { mesh, warning }
    } catch (e) {
      if (!Object.keys(values).length) throw e
    }
  }
  if (!Object.keys(values).length) throw Error('无法载入参考人台')
  // This placeholder is for the tape illustrations only. Never enable
  // download or start a fit until all retained measurements are usable.
  return { mesh: await make({}), warning: warning || '这些尺寸暂时无法生成模型' }
}
