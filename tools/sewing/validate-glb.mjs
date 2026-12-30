// Check exported files with Khronos' implementation in addition to the
// coordinate and seam comparisons in verify.py. Use shell globs for batches.
import { validateBytes } from 'gltf-validator'
import { readFileSync } from 'node:fs'

const paths = process.argv.slice(2)
if (!paths.length) throw Error('Supply at least one trial.glb')
const results = []
for (const path of paths) {
  const { issues } = await validateBytes(new Uint8Array(readFileSync(path)), {
    maxIssues: 100,
    writeTimestamp: false,
  })
  const { numErrors, numWarnings, numInfos, numHints } = issues
  results.push({ path, numErrors, numWarnings, numInfos, numHints })
  if (numErrors || numWarnings) {
    console.error(path, issues.messages)
    process.exitCode = 1
  }
}
console.log(JSON.stringify(results, null, 2))
