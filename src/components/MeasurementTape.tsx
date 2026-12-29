import type { TapeShape } from '../engine/tape'

// Reuse the SVG nodes while the camera moves, without re-rendering the scene.
export function drawTape(group: SVGGElement, shape: TapeShape) {
  const far = group.querySelector('.far')!
  far.setAttribute('d', shape.back || shape.extensions)
  far.classList.toggle('extension', !!shape.extensions)
  group.querySelector('.outline')!.setAttribute('d', shape.front)
  group.querySelector('.near')!.setAttribute('d', shape.front)
  group.querySelectorAll('circle').forEach((node, i) => {
    const p = shape.ends[i]
    node.style.display = p ? '' : 'none'
    if (p) {
      node.setAttribute('cx', String(p[0]))
      node.setAttribute('cy', String(p[1]))
    }
  })
}

export function MeasurementTape() {
  return (
    <g class="tape">
      <path class="far" />
      <path class="outline" />
      <path class="near" />
      <circle r="4.5" />
      <circle r="4.5" />
    </g>
  )
}
