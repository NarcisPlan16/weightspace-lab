import { Plus } from 'lucide-react'
import { useId, useState } from 'react'
import type { DraftOp, Layer } from './api'
import { grouped, t } from './i18n'
import { capital, opSize, parseNumber, words } from './model'

/** A piece of one parameter. A vector has no `cols`, and only a tensor of more than two dimensions has `rest`. */
export type Target = Pick<DraftOp, 'param' | 'rows' | 'cols' | 'rest'>

const editable = (l: Layer) => l.params.filter(p => !p.buffer)
/** All the parameters of a layer that can be edited, whole. */
export const layerTargets = (l: Layer): Target[] => editable(l).map(p => ({
  param: p.name, rows: [0, p.shape[0]], cols: p.shape.length > 1 ? [0, p.shape[1]] : null,
  ...p.shape.length > 2 && { rest: p.shape.slice(2).map((n): [number, number] => [0, n]) },
}))
/** How many neurons, channels, entries or rows a layer has, if every parameter has a first index for each one. */
export const neuronsOf = (l: Layer) => { const ps = editable(l), n = ps[0]?.shape[0]; return ps.every(p => p.shape[0] === n) ? n : undefined }

interface Props {
  /** What the changes apply to, in words. */
  name: string
  targets: Target[]
  /** The layer and the number of its neurons, to offer changing only one. `targets` are then its parameters. */
  layer?: Layer
  neurons?: number
  onAdd: (ops: DraftOp[]) => void
}

/** Changes by blocks made by hand: multiply, add or set to zero. */
export default function ByHand({ name, targets, layer, neurons, onAdd }: Props) {
  const [kind, setKind] = useState<'mul' | 'add' | 'set'>('mul')
  const [text, setText] = useState('')
  const [one, setOne] = useState(false)
  const [neuron, setNeuron] = useState('1')
  const [error, setError] = useState('')
  const id = useId()
  const n = Number(neuron), known = !one || (Number.isInteger(n) && n >= 1 && n <= neurons!)
  const w = layer && words(layer)
  const chosen: Target[] = !one ? targets : known ? targets.map(x => ({ ...x, rows: [n - 1, n] })) : []
  const ops = (value: number): DraftOp[] => chosen.map(x => ({ ...x, op: kind, value, author: 'manual', reason: '', on: true }))
  const touched = ops(0).reduce((sum, o) => sum + opSize(o), 0)
  const add = () => {
    if (!known) { setError(t(`Enter ${w!.a} between 1 and ${neurons}.`, `Escriu ${w!.a} entre 1 i ${neurons}.`)); return }
    const value = kind === 'set' ? 0 : parseNumber(text)
    if (value === null) { setError(t('Enter a number between −100 and 100.', 'Escriu un número entre −100 i 100.')); return }
    setError('')
    onAdd(ops(value))
  }
  if (!targets.length) return null
  return (
    <details className="by-hand">
      <summary>{t('Change by hand', 'Canvia a mà')}<span className="sr">: {name}</span></summary>
      <form onSubmit={e => { e.preventDefault(); add() }}>
        {neurons !== undefined && neurons > 1 && <>
          <label>{t('Applies to', "S'aplica a")}<select aria-label={t('Applies to', "S'aplica a")} value={one ? 'one' : 'all'} onChange={e => { setOne(e.target.value === 'one'); setError('') }}>
            <option value="all">{name}</option><option value="one">{w!.one}</option>
          </select></label>
          {one && <label>{capital(w!.row)}<input inputMode="numeric" value={neuron} aria-describedby={error ? id : undefined} onChange={e => { setNeuron(e.target.value); setError('') }} /></label>}
        </>}
        <label>{t('Change', 'Canvi')}<select aria-label={t('Change', 'Canvi')} value={kind} onChange={e => { setKind(e.target.value as typeof kind); setText(''); setError('') }}>
          <option value="mul">{t('Multiply by…', 'Multiplica per…')}</option>
          <option value="add">{t('Add…', 'Suma…')}</option>
          <option value="set">{t('Set to zero', 'Posa a zero')}</option>
        </select></label>
        {kind !== 'set' && <label>{t('Value', 'Valor')}<input inputMode="decimal" value={text} aria-describedby={error ? id : undefined} onChange={e => { setText(e.target.value); setError('') }} /></label>}
        <button className="btn"><Plus size={16} aria-hidden />{t('Add to the patch', 'Afegeix a la millora')}</button>
        <p className="muted small" role="status">{t(`Touches ${grouped(touched)} ${touched === 1 ? 'weight' : 'weights'}.`, `Toca ${grouped(touched)} ${touched === 1 ? 'pes' : 'pesos'}.`)}</p>
      </form>
      {error && <p id={id} className="error" role="alert">{error}</p>}
    </details>
  )
}
