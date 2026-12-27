import type { Key } from '../engine/measurements'
const head = 'M10 22v-3q-3-1-3-5V9a6 6 0 1 1 12 0v5q0 4-3 5v3'
const torso = 'M10 3v2L4 8l2 5 1 8 M16 3v2l6 3-2 5-1 8'
const bottom = 'M6 4l-2 6 1 11m15-17 2 6-1 11m-9 0 1-7 1 7'
const marks = {
  height: ['M8 3h8M8 22h8M12 4v17', 'M18 4h3v17h-3M19 8h2M19 12h2M19 16h2'],
  head: [head, 'M5 9c4-1 12-1 16 0v2q-8 1.5-16 0z'],
  chest: [torso, 'M4 10q9-2 18 0v2q-9 1-18 0z'],
  waist: [torso, 'M6 15q7-1 14 0v2q-7 1-14 0z'],
  hip: [bottom, 'M4 8q9-1 18 0v3q-9 1-18 0z'],
  shoulder: [torso, 'M4 4h18m-18-1v2m18-2v2'],
  arm: ['M7 21V11l-2 4m2-4V6l5-2 5 2 4 14-3 1-4-11v11', 'M19 5l4 13'],
  inseam: [bottom, 'M10 13v9m-2-9h3m-3 9h3'],
  neck: [head, 'M8 20q5-1 10 0v2H8z'],
  bicep: ['M8 21V9l3-4 5 1 5 14-4 1-5-9v9', 'M12 11l6-2'],
  wrist: ['M8 4l1 10-2 4 3 4h6l2-4-2-4 1-10', 'M8 13h9v2H8z'],
  thigh: [bottom, 'M4 14h8v2H4z'],
  calf: ['M9 3l-1 6 2 12h5l2-11-1-7', 'M7 10h11v2H7z'],
  ankle: ['M9 3l-1 6 2 12h5l2-11-1-7', 'M9 17h7v2H9z'],
  foot: ['M5 3v12q0 3 4 3h11q3-2 0-4l-6-2-3-5V3', 'M5 21h17m0-1v2M5 20v2'],
}
export default function MeasureIcon({ name }: { name: Key }) {
  const [outline, highlight] = marks[name]
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 26 26"
      width="25"
      height="25"
      fill="none"
      stroke="currentColor"
      stroke-width="1.55"
      stroke-linejoin="round"
      stroke-linecap="round"
    >
      <path d={outline} />
      <path d={highlight} stroke="var(--blue)" fill="var(--pale)" />
    </svg>
  )
}
