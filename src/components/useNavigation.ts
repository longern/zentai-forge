import { useEffect, useRef, useState } from 'preact/hooks'
import { accessiblePage, type Page, titles } from './flow'

type Trail = { id: number; page: Page; previous?: Page; depth: number }
function route(trail: Trail, example = false) {
  const url = new URL(location.href)
  if (example) url.searchParams.set('view', 'husky')
  else url.searchParams.delete('view')
  url.searchParams.delete('cut')
  url.searchParams.delete('map')
  return [trail, '', url] as const
}

// Store the route only. A reload can still return to the previous page,
// while a browser history entry can never bring back an old design file.
export default function useNavigation(
  initial: Page,
  canVisit: () => [boolean, boolean, boolean],
  leaving: (to: Page) => void,
) {
  const [trail, set] = useState<Trail>(() => {
    const old = history.state as Trail | undefined
    if (old?.page === initial && Number.isInteger(old.depth) && Number.isFinite(old.id)) return old
    return { id: Date.now(), page: initial, depth: 0 }
  })
  const latest = useRef({ trail, canVisit, leaving })
  const returnToBody = useRef(false)
  latest.current = { trail, canVisit, leaving }
  useEffect(() => {
    // Direct entry creates its example page after loading. A return to the
    // initial page should not reload that example on the next refresh.
    if (new URL(location.href).searchParams.get('view') === 'husky')
      history.replaceState(...route(trail))
    else history.replaceState(trail, '')
    function read(e: PopStateEvent) {
      const { trail: last, canVisit, leaving } = latest.current
      const next = e.state as Trail | undefined
      if (!next || next.id !== last.id || !Object.hasOwn(titles, next.page)) return
      const page = returnToBody.current ? 'body' : accessiblePage(next.page, ...canVisit())
      returnToBody.current = false
      const safe: Trail = page === next.page ? next : { id: last.id, page, depth: 0 }
      if (safe !== next) history.replaceState(...route(safe))
      leaving(page)
      set(safe)
    }
    window.addEventListener('popstate', read)
    return () => window.removeEventListener('popstate', read)
  }, [])
  function push(page: Page, example = false) {
    const next = { page, id: trail.id, previous: trail.page, depth: trail.depth + 1 }
    history.pushState(...route(next, example))
    leaving(page)
    set(next)
  }
  function measure() {
    if (trail.depth && history.state?.id === trail.id) {
      returnToBody.current = true
      history.go(-trail.depth)
      return
    }
    const next: Trail = { page: 'body', id: trail.id, depth: 0 }
    history.replaceState(...route(next))
    leaving('body')
    set(next)
  }
  function back() {
    if (trail.previous && history.state?.id === trail.id) history.back()
    else measure()
  }
  return {
    page: trail.page,
    previous: trail.previous ?? (trail.page !== 'body' ? 'body' : undefined),
    push,
    back,
    measure,
  }
}
