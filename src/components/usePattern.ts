import { useState } from 'preact/hooks'
import type { MeshData } from '../engine/mesh'
import type { Design } from '../engine/art'
import type { Fabric } from '../simulation/stitch'
import type { GuideMode } from '../print/guides'
import { directInk, type Format } from '../print/plan'
import useFitting from './useFitting'
import { useTransfer } from './useTransfer'

// Keep expensive work independent of which view is being inspected.
// Only confirmed measurements and a complete design can reach the printer.
export default function usePattern(
  mesh: MeshData,
  enabled: boolean,
  example: boolean,
  design?: Design,
) {
  const art = enabled && !design?.coverage ? design : undefined
  const [lines, setLines] = useState<GuideMode>('off')
  const [sizing, setSizing] = useState<{ art: Design; scale: number }>()
  const [format, setFormat] = useState<Format>('png')
  const [direct, setDirect] = useState(false)
  const [margin, setMargin] = useState(6)
  const [fabric, setFabric] = useState<Fabric>('CL02')
  const [held, hold] = useState(false)
  const scale = sizing && sizing.art === art ? sizing.scale : art && directInk(art.source) ? 15 : 0
  const setScale = (scale: number) => {
    if (art) setSizing({ art, scale })
  }
  const fit = useFitting(mesh, fabric, enabled, !example)
  const trial = held ? fit.selected?.supported : fit.selected?.contact
  const transfer = useTransfer(
    mesh,
    art,
    fit.valid ? fit.selected?.contact : undefined,
    margin,
    format,
    scale,
  )
  function reset() {
    hold(false)
    setSizing(undefined)
    setLines('off')
  }
  function material(f: Fabric) {
    hold(false)
    setFabric(f)
  }
  return {
    lines,
    setLines,
    scale,
    setScale,
    format,
    setFormat,
    direct,
    setDirect,
    margin,
    setMargin,
    fabric,
    material,
    held,
    hold,
    fit,
    trial,
    transfer,
    reset,
  }
}
export type PatternState = ReturnType<typeof usePattern>
