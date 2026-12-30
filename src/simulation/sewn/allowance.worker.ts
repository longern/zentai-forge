import { cutLayout } from './allowance.ts'
import type { Block } from './template.ts'

self.onmessage = ({
  data,
}: MessageEvent<{ block: Block; paper: Float64Array; scale: number; width: number }>) => {
  try {
    const { block, paper, scale, width } = data
    self.postMessage({ plan: cutLayout(block, paper, scale, width) })
  } catch (e) {
    self.postMessage({ error: e instanceof Error ? e.message : '无法生成缝份' })
  }
}
