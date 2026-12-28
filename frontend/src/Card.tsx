import { Check, Info, TriangleAlert, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { call, type Card, type Layer, type LayerCard, type LayerType, type Model, type Note, type Source, type Task } from './api'
import { grouped, t } from './i18n'
import { plural } from './model'

const TASKS: [Task, () => string][] = [['classification', () => t('Classification', 'Classificació')], ['regression', () => t('Regression', 'Regressió')],
  ['reconstruction', () => t('Reconstruction', 'Reconstrucció')], ['other', () => t('Other', 'Altra')]]
const TYPES: Record<LayerType, () => string> = {
  linear: () => t('Linear', 'Lineal'), convolution: () => t('Convolution', 'Convolució'), embedding: () => 'Embedding', normalization: () => t('Normalization', 'Normalització'),
  activation: () => t('Activation', 'Activació'), dropout: () => 'Dropout', other: () => t('Other', 'Altra'),
}
/** The types of a layer with tensors: the other two have none. */
const WEIGHTED: LayerType[] = ['linear', 'convolution', 'embedding', 'normalization', 'other']
const ACTIVATIONS = ['identity', 'relu', 'tanh', 'sigmoid', 'gelu', 'silu', 'elu', 'leaky_relu', 'softplus']
const sourceName = (s?: Source) => s === 'assumed' ? t('Assumed', 'Suposat') : s === 'user' ? t('Set by you', 'Posat per tu') : t('Recognised', 'Reconegut')
/** Above these many layers, only what is assumed is shown at first, and this many rows at a time. */
const FOLD = 12, PAGE = 50

interface Row { key: string; c: LayerCard; l?: Layer; at: number }

const prefix = (param: string) => param.includes('.') ? param.slice(0, param.lastIndexOf('.')) : param
const fits = (c: LayerCard, l: Layer) => !!c.params && l.params.some(p => p.name === c.params || prefix(p.name) === c.params)
const typeOf = ({ type }: Layer): LayerType => type.startsWith('Conv') ? 'convolution' : type.endsWith('Norm') ? 'normalization'
  : type === 'Linear' ? 'linear' : type === 'Embedding' ? 'embedding' : 'other'

/** The layers the card lists, each with what the file has of it, and those of the file that it does not list. */
function rowsOf(card: Card, layers: Layer[]): Row[] {
  const listed = card.network.layers ?? []
  const rows = listed.map((c, at): Row => ({ key: c.params || `#${at}`, c, l: layers.find(l => fits(c, l)), at }))
  for (const l of layers) if (l.params.length && !listed.some(c => fits(c, l))) {
    const params = prefix(l.params[0].name)
    rows.push({ key: params, l, at: -1, c: { type: typeOf(l), params, activation: l.activation || undefined, source: (l as Layer & { source?: Source }).source } })
  }
  return rows
}

/** Whether something of a model is still a guess. */
export const assumed = (card: Card, notes: Note[]) => notes.some(n => n.level === 'assumed') || !!card.network.layers?.some(l => l.source === 'assumed')

interface FormProps { card: Card; onChange: (c: Card) => void; structure: Model['structure']; notes: Note[] }

/** What a card says and the user can correct. */
export function CardForm({ card, onChange, structure, notes }: FormProps) {
  const rows = rowsOf(card, structure.layers)
  const pending = rows.filter(r => r.c.source === 'assumed')
  // Rows do not move when they stop being a guess.
  const [first] = useState(() => new Set(pending.map(r => r.key)))
  const [others, setOthers] = useState(false)
  const [confirmed, setConfirmed] = useState(false)
  const said = useRef<HTMLParagraphElement>(null)
  useEffect(() => { if (confirmed) said.current?.focus() }, [confirmed])

  const put = (changed: Map<string, Partial<LayerCard>>) => {
    const layers = [...card.network.layers ?? []]
    for (const r of rows) {
      const patch = changed.get(r.key)
      if (!patch) continue
      const next: LayerCard = { ...r.c, ...patch, source: 'user' }
      if (!next.activation) delete next.activation
      if (r.at < 0) layers.push(next); else layers[r.at] = next
    }
    onChange({ ...card, network: { ...card.network, layers } })
  }
  const inputs = card.inputs?.length ? card.inputs : structure.inputs
  const names = () => <div className="input-names">{inputs.map((name, i) => <input key={i} aria-label={t(`Name of input ${i + 1}`, `Nom de l'entrada ${i + 1}`)} value={name}
    onKeyDown={noSubmit} onChange={e => onChange({ ...card, inputs: inputs.map((x, j) => j === i ? e.target.value : x) })} />)}</div>
  const [many, setMany] = useState(false)
  const big = rows.length > FOLD
  /** Without a chain, an activation that is not written is one that nobody knows. */
  const none = card.network.kind === 'layers' ? t('None', 'Cap') : t('Not known', 'No se sap')
  const shown = big ? rows.filter(r => first.has(r.key)) : rows
  const rest = big ? rows.filter(r => !first.has(r.key)) : []

  return (
    <>
      <p>{t(`${plural(rows.length, 'layer', 'layers')} and ${grouped(structure.params)} weights.`, `${plural(rows.length, 'capa', 'capes')} i ${grouped(structure.params)} pesos.`)} {structure.note}</p>
      {notes.length > 0 && <ul className="notes">{notes.map((n, i) => <li key={i} data-level={n.level}>
        {n.level === 'info' ? <Info size={16} aria-hidden /> : <TriangleAlert size={16} aria-hidden />}<span><strong>{n.level === 'assumed' ? t('Assumed', 'Suposat') : n.level === 'info' ? t('Note', 'Nota') : t('Warning', 'Avís')}:</strong> {n.text}</span></li>)}</ul>}
      {pending.length > 0 ? <div className="confirm">
        <p>{t(`${plural(pending.length, 'layer has', 'layers have')} something assumed. Correct what is wrong, or save it as it is.`, `${plural(pending.length, 'capa té', 'capes tenen')} alguna cosa suposada. Corregeix el que no sigui així, o desa-ho tal com està.`)}</p>
        <button type="button" className="btn" onClick={() => { put(new Map(pending.map(r => [r.key, {}]))); setConfirmed(true) }}><Check size={16} aria-hidden />{t('Everything is right', 'Tot és correcte')}</button>
      </div> : confirmed && <p className="good" role="status" tabIndex={-1} ref={said}>{t('Nothing is left as assumed.', 'No queda res suposat.')}</p>}

      <datalist id="activations">{ACTIVATIONS.map(a => <option key={a} value={a} />)}</datalist>
      {shown.length > 0 && <Layers none={none} rows={shown} onSet={(k, p) => put(new Map([[k, p]]))} label={t('Layers', 'Capes')} />}
      {rest.length > 0 && <details className="settings" onToggle={e => setOthers(e.currentTarget.open)}>
        <summary>{shown.length ? t(`The other ${plural(rest.length, 'layer', 'layers')}`, rest.length === 1 ? "L'altra capa" : `Les altres ${rest.length} capes`) : t(`All ${rest.length} layers`, `Totes les ${rest.length} capes`)}</summary>
        {others && <Layers none={none} rows={rest} onSet={(k, p) => put(new Map([[k, p]]))} label={t('Other layers', 'Altres capes')} />}
      </details>}
      {rows.length > 0 && <p className="muted small">{t('An activation is a name, such as relu, or a formula in x. Leave it empty if there is none or you do not know it.', "Una activació és un nom, com relu, o una fórmula amb x. Deixa-la buida si no n'hi ha cap o si no la saps.")}</p>}

      <label className="stacked">{t('Task', 'Tasca')}
        <select value={card.task} onChange={e => onChange({ ...card, task: e.target.value as Task })}>{TASKS.map(([id, name]) => <option key={id} value={id}>{name()}</option>)}</select></label>
      <label className="stacked">{t('Description', 'Descripció')}
        <textarea rows={3} value={card.description ?? ''} placeholder={t('What the network is for', 'Per a què serveix la xarxa')} onChange={e => onChange({ ...card, description: e.target.value })} /></label>
      {inputs.length > 0 && (inputs.length <= 16 ? <fieldset><legend>{t('Names of the inputs', 'Noms de les entrades')}</legend>{names()}</fieldset>
        : <details className="settings" onToggle={e => setMany(e.currentTarget.open)}><summary>{t(`Names of the ${inputs.length} inputs`, `Noms de les ${inputs.length} entrades`)}</summary>{many && names()}</details>)}
    </>
  )
}

/** Enter in a field of the list must not save the whole form. */
const noSubmit = (e: React.KeyboardEvent) => { if (e.key === 'Enter') e.preventDefault() }

function Layers({ none, rows, onSet, label }: { none: string; rows: Row[]; onSet: (key: string, patch: Partial<LayerCard>) => void; label: string }) {
  const [most, setMost] = useState(PAGE)
  return <>
    <table className="card-layers" aria-label={label}>
      <thead><tr><th scope="col">{t('Layer', 'Capa')}</th><th scope="col">{t('Type', 'Tipus')}</th><th scope="col">{t('Size', 'Mida')}</th><th scope="col">{t('Activation', 'Activació')}</th><th scope="col">{t('Origin', 'Origen')}</th></tr></thead>
      <tbody>{rows.slice(0, most).map(({ key, c, l }) => {
        const name = c.params || TYPES[c.type]()
        const bare = c.type === 'activation' || c.type === 'dropout'
        return <tr key={key} data-source={c.source}>
          <th scope="row">{name}</th>
          <td data-label={t('Type', 'Tipus')}>{bare ? TYPES[c.type]() : <select aria-label={t(`Type of ${name}`, `Tipus de ${name}`)} value={c.type} onChange={e => onSet(key, { type: e.target.value as LayerType })}>
            {WEIGHTED.map(x => <option key={x} value={x}>{TYPES[x]()}</option>)}</select>}</td>
          <td data-label={t('Size', 'Mida')}>{l ? <>{l.inputs && l.outputs ? `${l.inputs} → ${l.outputs}` : l.params[0]?.shape.join(' × ')}
            <small>{t(`${grouped(l.size)} weights`, `${grouped(l.size)} pesos`)}</small></> : '—'}</td>
          <td data-label={t('Activation', 'Activació')}>{c.type === 'dropout' || (c.type === 'normalization' || c.type === 'embedding') && !c.activation ? '—'
            : <input list="activations" aria-label={t(`Activation of ${name}`, `Activació de ${name}`)} value={c.activation ?? ''} placeholder={none} spellCheck={false}
              onKeyDown={noSubmit} onChange={e => onSet(key, { activation: e.target.value })} />}</td>
          <td data-label={t('Origin', 'Origen')}><span className="source" data-source={c.source}>{c.source === 'assumed' && <TriangleAlert size={14} aria-hidden />}{sourceName(c.source)}</span></td>
        </tr>
      })}</tbody>
    </table>
    {rows.length > most && <button type="button" className="link" onClick={() => setMost(most + PAGE)}>{t(`Show ${Math.min(PAGE, rows.length - most)} more of ${rows.length - most}`, `Mostra'n ${Math.min(PAGE, rows.length - most)} més de ${rows.length - most}`)}</button>}
  </>
}

/** A modal dialog with its title. Closing it, also with Escape, calls `onClose`. */
export function Sheet({ title, onClose, children }: { title: string; onClose: () => void; children: (close: () => void) => React.ReactNode }) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    if (!dialog.current!.open) dialog.current!.showModal()
    // Where the focus starts, when it is not the button that closes.
    dialog.current!.querySelector<HTMLElement>('[data-first]')?.focus()
  }, [])
  const close = () => dialog.current?.close()
  return (
    <dialog ref={dialog} className="card-dialog" aria-labelledby="sheet-title" onClose={onClose}>
      <div className="dialog-head"><h2 id="sheet-title">{title}</h2>
        <button type="button" className="icon" aria-label={t('Close', 'Tanca')} onClick={close}><X size={18} aria-hidden /></button></div>
      {children(close)}
    </dialog>
  )
}

/** The card of an open model. */
export function CardDialog({ model, onSaved, onClose }: { model: Model; onSaved: (m: Model) => void; onClose: () => void }) {
  const [card, setCard] = useState(model.card!)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  return (
    <Sheet title={t(`Card of ${model.name}`, `Fitxa de ${model.name}`)} onClose={onClose}>{close =>
      <form className="sheet" onSubmit={async e => {
        e.preventDefault()
        setBusy(true); setError('')
        try { onSaved(await call<Model>(`/models/${model.name}/card`, { card }, 'PUT')); close() } catch (x) { setError((x as Error).message); setBusy(false) }
      }}>
        <CardForm card={card} onChange={c => { setCard(c); setError('') }} structure={model.structure} notes={model.notes} />
        <div className="sheet-bar">
          {error && <p className="error" role="alert">{error}</p>}
          <button type="button" className="btn" onClick={close}>{t('Cancel', 'Cancel·la')}</button>
          <button className="btn primary" disabled={busy || card === model.card}>{busy ? t('Saving…', 'Desant…') : t('Save the card', 'Desa la fitxa')}</button>
        </div>
      </form>}
    </Sheet>
  )
}
