export type Page = 'body' | 'upload' | 'pattern' | 'review'
export const titles = {
  body: '身体尺寸',
  upload: '上传设计',
  pattern: '平面版图',
  review: '检查图案',
} as const

export function accessiblePage(
  page: Page,
  confirmed: boolean,
  design: boolean,
  preview: boolean,
): Page {
  if (page === 'body') return page
  if (page !== 'upload' && design) return page === 'review' && preview ? 'review' : 'pattern'
  return confirmed ? 'upload' : 'body'
}

// Selecting a zoom, restoring an old tab or viewing an interim proof is
// not confirmation of the actual exported file.
export function allowExport(
  page: Page,
  fitted: boolean,
  verified: boolean,
  exactView: boolean,
  working: boolean,
): boolean {
  return page === 'review' && fitted && verified && exactView && !working
}
