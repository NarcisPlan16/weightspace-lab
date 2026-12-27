import { call } from './api'

/** The matrices that the drafts of this page use are told to the backend, which deletes the others to free space.
    A message that fails is sent again until it arrives, and they go one at a time so that the last one wins. */
const random = () => Array.from(crypto.getRandomValues(new Uint8Array(8)), b => b.toString(16).padStart(2, '0')).join('')
const page = random()
const RENEW = 600_000, RETRY = 5_000

function browser() {
  try {
    const id = localStorage.getItem('weightspace-browser') ?? random()
    localStorage.setItem('weightspace-browser', id)
    return id
  } catch { return page }
}

interface Held { refs: string[]; stored: boolean; due: boolean }
const models = new Map<string, Held>()
let turn = 0, sending = false, timer = 0

const body = (model: string, refs: string[], stored: boolean, closing = false) =>
  ({ page: `${page} ${model}`, browser: `${browser()} ${model}`, refs, stored, closing, turn: ++turn })

async function send() {
  if (sending) return
  sending = true
  clearTimeout(timer)
  let wait = RENEW
  for (let next; (next = [...models].find(([, h]) => h.due));) {
    const [model, h] = next, { stored } = h
    h.due = h.stored = false
    try { await call('/drafts/held', body(model, h.refs, stored), 'PUT') }
    catch { h.due = true; h.stored ||= stored; wait = RETRY; break }
  }
  sending = false
  timer = window.setTimeout(renew, wait)
}
function renew() { for (const h of models.values()) h.due = true; void send() }

/** `stored`: it is what this browser keeps, and not only what this page shows. */
export function hold(model: string, refs: string[], stored: boolean) {
  const before = models.get(model)
  models.set(model, { refs, stored: stored || !!before?.stored, due: true })
  void send()
}

window.addEventListener('pagehide', () => {
  // The stored drafts stay protected: only what this page had apart is let go.
  for (const [model] of models) void fetch('/api/drafts/held', { method: 'PUT', keepalive: true, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body(model, [], false, true)) }).catch(() => {})
})
window.addEventListener('pageshow', e => { if (e.persisted) renew() })
document.addEventListener('visibilitychange', () => { if (!document.hidden) renew() })
