import { test } from 'node:test'
import assert from 'node:assert/strict'
import { runTrial } from '../src/simulation/sewn/client.ts'
import type { Pattern } from '../src/simulation/pattern.ts'

test('sequential trials share a warm worker, concurrent jobs and cancellations remain isolated', async (t) => {
  const pool: Fake[] = []
  type Input = { mode: string | number }
  class Fake {
    requests: Input[] = []
    onmessage: ((event: { data: object }) => void) | null = null
    terminated = false
    constructor() {
      pool.push(this)
    }
    postMessage(input: Input) {
      assert.equal(this.terminated, false)
      this.requests.push(input)
    }
    deliver() {
      this.onmessage!({
        data: { type: 'done', value: { report: { mode: this.requests.at(-1)?.mode } } },
      })
    }
    terminate() {
      this.terminated = true
    }
  }
  const original = Object.getOwnPropertyDescriptor(globalThis, 'Worker')
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: Fake })
  t.after(() => {
    if (original) Object.defineProperty(globalThis, 'Worker', original)
    else Reflect.deleteProperty(globalThis, 'Worker')
  })
  const start = (mm: number, controller = new AbortController()) =>
    runTrial({ mesh: {} } as Pattern, 'CL02', mm, controller.signal, () => {})
  const first = start(130)
  pool[0].deliver()
  assert.equal((await first).report.mode, 130)
  assert.equal(pool[0].onmessage, null)
  const second = start(140),
    parallel = start(145)
  assert.equal(pool.length, 2)
  assert.equal(pool[0].requests.length, 2)
  pool[0].deliver()
  assert.equal((await second).report.mode, 140)
  pool[1].deliver()
  assert.equal((await parallel).report.mode, 145)
  assert.equal(pool[1].terminated, true)
  const controller = new AbortController()
  const interrupted = start(146, controller)
  controller.abort()
  await assert.rejects(interrupted, { name: 'AbortError' })
  assert.equal(pool[0].terminated, true)
  const failed = start(147)
  assert.equal(pool.length, 3)
  pool[2].onmessage!({ data: { type: 'error', message: '试缝失败' } })
  await assert.rejects(failed, /试缝失败/)
  assert.equal(pool[2].terminated, true)
  await assert.rejects(start(148, controller), { name: 'AbortError' })
  assert.equal(pool.length, 3)
})
