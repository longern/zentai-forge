export const fields = {
  height: ['身高', 175, 140, 210, '赤脚站直，测量头顶到地面的垂直距离。'],
  head: ['头围', 57, 48, 68, '软尺经过眉弓上方与后脑最突出的位置，水平绕一圈。'],
  chest: ['胸围', 96, 68, 145, '自然呼吸，软尺水平绕过胸部最丰满的位置。'],
  waist: ['腰围', 80, 52, 135, '在自然腰线处水平绕一圈，腹部放松。'],
  hip: ['臀围', 98, 70, 150, '双脚并拢，沿臀部最丰满处水平测量。'],
  shoulder: ['肩宽', 43, 30, 62, '从左肩端点水平量到右肩端点。'],
  arm: ['臂长', 59, 42, 78, '从肩端经过微屈的肘部，量至腕骨。'],
  inseam: ['内腿长', 80, 55, 105, '站直后沿大腿内侧，从裆底量到脚下地面。'],
  neck: ['颈围', 37, 24, 60, '软尺绕颈根一圈，保持贴合。'],
  bicep: ['上臂围', 31, 19, 54, '手臂放松，在上臂最粗的位置绕量。'],
  wrist: ['腕围', 17, 12, 26, '在腕骨附近绕量一圈。'],
  thigh: ['大腿围', 55, 38, 86, '在大腿根部最粗的位置绕量一圈。'],
  calf: ['小腿围', 36, 23, 58, '在小腿最粗的位置水平绕量。'],
  ankle: ['踝围', 22, 15, 34, '在脚踝骨上方最细的位置绕量。'],
  foot: ['脚长', 25.5, 19, 34, '从脚跟量到最长的脚趾。'],
} as const
export type Key = keyof typeof fields
export type Measures = Record<Key, number>
export const keys = Object.keys(fields) as Key[]
export const defaults = Object.fromEntries(keys.map((k) => [k, fields[k][1]])) as Measures
export function invalid(m: Measures) {
  for (const k of keys) {
    const [name, , min, max] = fields[k]
    if (!Number.isFinite(m[k]) || m[k] < min || m[k] > max)
      return name + '应在 ' + min + '–' + max + ' cm 之间'
  }
  if (m.inseam > m.height * 0.535 || m.inseam < m.height * 0.365) return '请核对内腿长与身高的比例'
  if (m.arm > m.height * 0.415 || m.arm < m.height * 0.255) return '请核对臂长与身高的比例'
  if (m.bicep <= m.wrist + 3 || m.calf <= m.ankle + 3 || m.thigh <= m.calf + 3)
    return '请核对四肢围度的比例'
  return ''
}
export const storageKey = 'zf-measures-v1'
export function loadMeasures() {
  try {
    const m = JSON.parse(localStorage.getItem(storageKey) ?? '{}')
    if (!invalid(m)) return Object.fromEntries(keys.map((k) => [k, m[k]])) as Measures
  } catch {
    /* Private browsing may disable local storage. */
  }
  return { ...defaults }
}
