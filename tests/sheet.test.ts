import test from 'node:test'
import assert from 'node:assert/strict'
import { settleSheet } from '../src/components/sheet.ts'

test('a sizing sheet can settle at all three heights', () => {
  assert.equal(settleSheet('medium', -140, 0, 720, true), 'peek')
  assert.equal(settleSheet('peek', 134, 0, 720, true), 'medium')
  assert.equal(settleSheet('medium', 86, 0, 720, true), 'full')
  assert.equal(settleSheet('full', -98, 0, 720, true), 'medium')
  assert.equal(settleSheet('full', -554, 0, 720, true), 'peek')
  assert.equal(settleSheet('peek', 506, 0, 720, true), 'full')
})
test('flicks, small movements and two-stop sheets respect their boundaries', () => {
  assert.equal(settleSheet('medium', 16, 0.65, 720, true), 'full')
  assert.equal(settleSheet('medium', 16, 0, 720, true), 'medium')
  assert.equal(settleSheet('medium', -118, -1, 720, false), 'medium')
  assert.equal(settleSheet('full', -600, -1, 720, false), 'medium')
  assert.equal(settleSheet('full', 232, 1, 720, true), 'full')
})
