export type Detent = 'peek' | 'medium' | 'full'

// Positive travel opens the panel. A quick flick advances one stop even
// when the finger has only moved a short distance. Slow drags use distance.
export function settleSheet(
  current: Detent,
  travel: number,
  velocity: number,
  height: number,
  canPeek: boolean,
): Detent {
  const stops: Detent[] = canPeek ? ['peek', 'medium', 'full'] : ['medium', 'full']
  const index = stops.indexOf(current)
  const projected = travel + Math.max(-110, Math.min(110, velocity * 120))
  if (Math.abs(projected) < Math.min(64, height * 0.1)) return current
  const steps = Math.abs(travel) > height * 0.61 ? 2 : 1
  return stops[Math.max(0, Math.min(stops.length - 1, index + Math.sign(projected) * steps))]
}
