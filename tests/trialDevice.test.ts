import { test } from 'node:test'
import assert from 'node:assert/strict'
import { device, trialDevice } from '../src/engine/gpu.ts'

test('discard a lost device before an idle worker starts a new solve', async (t) => {
  const previous = Object.getOwnPropertyDescriptor(navigator, 'gpu')
  let count = 0,
    lose: () => void
  const adapter = {
    async requestDevice() {
      count++
      return {
        lost: new Promise<void>((r) => {
          lose = r
        }),
      }
    },
  }
  Object.defineProperty(navigator, 'gpu', {
    configurable: true,
    value: { requestAdapter: async () => adapter },
  })
  t.after(() => {
    if (previous) Object.defineProperty(navigator, 'gpu', previous)
    else Reflect.deleteProperty(navigator, 'gpu')
  })
  const a = await trialDevice()
  assert.ok(a)
  assert.equal(await trialDevice(), a)
  assert.equal(count, 1)
  lose!()
  await Promise.resolve()
  assert.equal(device, undefined)
  const b = await trialDevice()
  assert.notEqual(a, b)
  assert.equal(count, 2)
  lose!()
  await Promise.resolve()
  assert.equal(device, undefined)
})
