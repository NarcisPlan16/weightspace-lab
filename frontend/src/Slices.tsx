import { ChevronLeft, ChevronRight } from 'lucide-react'
import { useState, useSyncExternalStore } from 'react'
import type { Layer, Model, Param } from './api'
import { t } from './i18n'
import { dimName, plural, type Changed } from './model'

/** Which slice of each tensor of more than two dimensions is on screen. The map, the zone and the matrix share it. */
export type Slices = Record<string, number[]>
const NONE: Slices = {}
const chosen = new Map<string, Slices>()
const models = new Map<string, Model>()
const listeners = new Set<() => void>()
const subscribe = (f: () => void) => { listeners.add(f); return () => { listeners.delete(f) } }

export function useSlices(model: Model) {
  models.set(model.name, model)
  return useSyncExternalStore(subscribe, () => chosen.get(model.sha256) ?? NONE)
}
/** For what only knows the name of its model. */
export const modelNamed = (name: string) => models.get(name)!
function setSlice(model: Model, param: string, at: number[]) {
  chosen.set(model.sha256, { ...chosen.get(model.sha256), [param]: at })
  listeners.forEach(f => f())
}
/** The position in the third dimension and on: the first one until another is chosen. */
export const sliceOf = (slices: Slices, p: Param) => slices[p.name] ?? p.shape.slice(2).map(() => 0)

/** How many of the changes of a parameter are in the slice on screen. */
function inSlice(changed: Changed, param: string, at: number[]) {
  if (changed.zones) return (changed.zones[param] ?? []).flat().reduce((a, b) => a + b, 0)
  return [...changed.keys].filter(([k, p]) => p === param && k.slice(p.length + 1, -1).split(',').slice(2).join() === at.join()).length
}

/** One selector for each dimension after the second, and what changes out of sight. */
export function SlicePicker({ model, layer, param, changed }: { model: Model; layer: Layer; param: Param; changed?: Changed }) {
  const at = sliceOf(useSlices(model), param)
  if (!at.length) return null
  const elsewhere = changed ? (changed.count.get(param.name) ?? 0) - inSlice(changed, param.name, at) : 0
  return (
    <div className="slices" role="group" aria-label={t(`Slice of ${param.name} shown`, `Tall de ${param.name} que es veu`)}>
      {at.map((i, k) => <Stepper key={k} label={dimName(layer, param, k + 2)} value={i} max={param.shape[k + 2]}
        onChange={v => setSlice(model, param.name, at.map((x, j) => j === k ? v : x))} />)}
      {changed && <p className="elsewhere" role="status">{elsewhere > 0 && t(`${plural(elsewhere, 'change', 'changes')} in other slices`, `${plural(elsewhere, 'canvi', 'canvis')} en altres talls`)}</p>}
    </div>
  )
}

/** A number from 1 to `max`, typed or stepped. `value` starts at 0. */
function Stepper({ label, value, max, onChange }: { label: string; value: number; max: number; onChange: (v: number) => void }) {
  const [text, setText] = useState<string | null>(null)
  const go = (v: number) => { setText(null); const to = Math.max(0, Math.min(max - 1, v)); if (to !== value) onChange(to) }
  const commit = () => { if (text === null) return; const n = Number(text); if (text.trim() && Number.isInteger(n)) go(n - 1); else setText(null) }
  const step = (d: number, name: string, icon: React.ReactNode) => (
    <button type="button" className="icon" aria-label={`${name}: ${label.toLowerCase()}`} title={`${name}: ${label.toLowerCase()}`} aria-disabled={value + d < 0 || value + d >= max}
      onClick={() => go(value + d)}>{icon}</button>
  )
  return (
    <div className="stepper">
      <span aria-hidden>{label}</span>
      {step(-1, t('Previous', 'Anterior'), <ChevronLeft size={16} />)}
      <input role="spinbutton" aria-label={label} aria-valuemin={1} aria-valuemax={max} aria-valuenow={value + 1} inputMode="numeric" value={text ?? value + 1}
        onFocus={e => e.target.select()} onChange={e => setText(e.target.value)} onBlur={commit}
        onKeyDown={e => {
          const to = ({ ArrowUp: value + 1, ArrowDown: value - 1, Home: 0, End: max - 1 } as Record<string, number>)[e.key]
          if (to !== undefined) { e.preventDefault(); go(to) }
          else if (e.key === 'Enter') { e.preventDefault(); commit() }
          else if (e.key === 'Escape' && text !== null) { e.stopPropagation(); setText(null) }
        }} />
      {step(1, t('Next', 'Següent'), <ChevronRight size={16} />)}
      <span className="of">{t('of', 'de')} {max}</span>
    </div>
  )
}

/** What there is to know about a tensor before changing it. */
export function ParamNotes({ param }: { param: Param }) {
  const others = param.shared?.join(', ')
  return <>
    {param.buffer && <p className="param-note">{t('Internal memory: it can be seen but not edited.', 'Memòria interna: es pot veure però no editar.')}</p>}
    {others && <p className="param-note">{param.shared!.length > 1 ? t(`Shared with ${others}: a change applies to all of them.`, `Compartit amb ${others}: un canvi val per a tots.`)
      : t(`Shared with ${others}: a change applies to both.`, `Compartit amb ${others}: un canvi val per a tots dos.`)}</p>}
  </>
}
