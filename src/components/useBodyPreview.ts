import { useEffect, useState } from 'preact/hooks'
import type { createTemplate, MeshData } from '../engine/mesh'
import type { Inputs } from '../engine/measurements'

export type MakeSuit = Awaited<ReturnType<typeof createTemplate>>

// Preview each editor's own draft. Late fits from another reading must
// never replace this body or become the mesh used to confirm the input.
export default function useBodyPreview(trial: Inputs | undefined, makeSuit: MakeSuit) {
  const [preview, setPreview] = useState<{ inputs: Inputs; mesh: MeshData }>()
  useEffect(() => {
    if (!trial) {
      setPreview(undefined)
      return
    }
    let current = true
    const timer = window.setTimeout(async () => {
      try {
        const body = await makeSuit(trial)
        if (current && body.residual <= 1) setPreview({ inputs: trial, mesh: body })
      } catch {
        // Keep the saved mesh. Confirmation reports any fit error inline.
      }
    }, 140)
    return () => {
      current = false
      clearTimeout(timer)
    }
  }, [trial, makeSuit])
  return trial && preview?.inputs === trial ? preview : undefined
}
