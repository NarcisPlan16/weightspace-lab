import { ArrowLeft, Download, Lock, Trash2 } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { call } from './api'
import { grouped, lang, quoted, t } from './i18n'
import { size } from './Settings'

type Kind = 'log' | 'versions' | 'matrices'
type Locked = 'draft' | 'running' | 'new' | null
interface Item {
  id: string; model: string; bytes: number; locked: Locked; created?: string | null; time?: number | null
  /** Of the log. */
  llm?: string; goal?: string; error?: boolean; used?: string[]; mode?: string
  /** Of the versions. */
  name?: string; version?: string; parent?: { name: string; deleted: boolean } | null
  /** Of the matrices. */
  param?: string; shape?: number[] | null; memory?: boolean; last_run?: boolean
}
interface Plan { count: number; bytes: number; kept_bytes?: number; children?: string[]; failed?: string[] }

const KINDS: Kind[] = ['log', 'versions', 'matrices']
const SHOWN = 100
const title = (k: Kind) => k === 'log' ? t('Log', 'Registre') : k === 'versions' ? 'Versions' : t('Unsaved matrices', 'Matrius sense desar')
const count = (k: Kind, n: number) => k === 'log' ? t(`${grouped(n)} ${n === 1 ? 'entry' : 'entries'}`, `${grouped(n)} ${n === 1 ? 'entrada' : 'entrades'}`)
  : k === 'versions' ? t(`${grouped(n)} ${n === 1 ? 'version' : 'versions'}`, `${grouped(n)} ${n === 1 ? 'versió' : 'versions'}`)
  : t(`${grouped(n)} ${n === 1 ? 'matrix' : 'matrices'}`, `${grouped(n)} ${n === 1 ? 'matriu' : 'matrius'}`)
const why = (l: Locked) => l === 'draft' ? t('In a draft', 'En un esborrany') : l === 'running' ? t('Request or iteration in progress', 'Petició o iteració en marxa') : t('Just arrived', 'Acabada d\'arribar')
const when = (x: Item) => x.created ? Date.parse(x.created) : (x.time ?? 0) * 1000
const date = (x: Item) => when(x) ? new Date(when(x)).toLocaleString(lang, { dateStyle: 'medium', timeStyle: 'short' }) : t('No date', 'Sense data')

function words(kind: Kind, x: Item): [string, string[]] {
  if (kind === 'versions') return [x.name!, [x.model, date(x), ...(x.parent ? [t('from ', 'filla de ') + x.parent.name + (x.parent.deleted ? t(' (deleted)', ' (esborrada)') : '')] : [])]]
  if (kind === 'matrices') return [x.param || t('Matrix', 'Matriu'), [x.shape?.join(' × ') ?? '', x.model, x.memory ? t('In memory', 'A la memòria') : date(x), x.last_run ? t('Best or last of an iteration', "Millor o última d'una iteració") : '']]
  return [x.goal || t('No goal', 'Sense objectiu'), [x.llm ?? '', x.model, date(x), x.error ? t('Not valid', 'No vàlida') : '',
    x.used!.length ? t('Copied in ', 'Copiada a ') + new Intl.ListFormat(lang).format(x.used!.map(quoted)) : '']]
}

/** What is stored, to delete it one by one or all at once. */
export default function Manage({ onBack, onVersions }: { onBack: () => void; onVersions: (models: string[]) => void }) {
  const [kind, setKind] = useState<Kind>('log')
  const [all, setAll] = useState<Partial<Record<Kind, Item[]>>>({})
  const [model, setModel] = useState('')
  const [order, setOrder] = useState<'new' | 'old' | 'big'>('new')
  const [picked, setPicked] = useState<ReadonlySet<string>>(new Set())
  const [most, setMost] = useState(SHOWN)
  const [plan, setPlan] = useState<Plan | null>(null)
  const [busy, setBusy] = useState(false)
  const [said, setSaid] = useState('')
  const [error, setError] = useState('')
  const head = useRef<HTMLHeadingElement>(null), cancel = useRef<HTMLButtonElement>(null), status = useRef<HTMLParagraphElement>(null), erase = useRef<HTMLButtonElement>(null)
  const load = async () => {
    const found = await Promise.all(KINDS.map(k => call<Item[]>(`/storage/${k}`)))
    setAll(Object.fromEntries(KINDS.map((k, i) => [k, found[i]])))
  }
  useEffect(() => { head.current?.focus(); load().catch(e => setError(e.message)) }, [])
  useEffect(() => { if (plan && !busy) cancel.current?.focus() }, [plan, busy])
  const clean = () => { setPicked(new Set()); setPlan(null); setSaid(''); setError(''); setMost(SHOWN) }
  const items = all[kind]
  const models = useMemo(() => [...new Set((items ?? []).map(x => x.model).filter(Boolean))].sort(), [items])
  const listed = useMemo(() => (items ?? []).filter(x => !model || x.model === model)
    .sort((a, b) => order === 'big' ? b.bytes - a.bytes : order === 'new' ? when(b) - when(a) : when(a) - when(b)), [items, model, order])
  const free = listed.filter(x => !x.locked), chosen = free.filter(x => picked.has(x.id))
  const pick = (ids: string[], on: boolean) => { setPlan(null); setSaid(''); setPicked(p => { const n = new Set(p); for (const i of ids) on ? n.add(i) : n.delete(i); return n }) }
  const act = async (f: () => Promise<void>) => { setBusy(true); setError(''); setSaid(''); try { await f() } catch (e) { setError((e as Error).message) } setBusy(false) }
  const ids = chosen.map(x => x.id)
  const ask = () => act(async () => setPlan(await call<Plan>(`/storage/${kind}/delete`, { ids, dry: true })))
  const remove = () => act(async () => {
    const touched = [...new Set(chosen.map(x => x.model))]
    try {
      const done = await call<Plan>(`/storage/${kind}/delete`, { ids })
      setSaid(t(`${count(kind, done.count)} deleted: ${size(done.bytes)} freed.`, `${count(kind, done.count)} ${done.count === 1 ? 'esborrada' : 'esborrades'}: ${size(done.bytes)} alliberats.`))
      if (done.failed?.length) setError(done.failed.join(' '))
      setTimeout(() => status.current?.focus())
    } finally {
      // Also after an error, as some may have gone.
      setPlan(null); setPicked(new Set())
      if (kind === 'versions') onVersions(touched)
      await load()
    }
  })
  const lost = (p: Plan) => kind === 'log' ? t('Saved versions keep their own copy. Unsaved rounds lose the record of what was sent and replied.', 'Les versions desades en conserven la seva còpia. Les rondes sense desar perden el registre del que es va enviar i respondre.')
    : kind === 'matrices' ? t('The rounds that used them cannot be restored.', 'Les rondes que les feien servir no es podran recuperar.')
    : [t('They are lost with their evaluation and the record of how they were made. Export them first if you may need them.', "Es perden amb la seva avaluació i el registre de com es van fer. Exporta-les abans si les pots necessitar."),
      p.children!.length ? t(`${new Intl.ListFormat('en').format(p.children!.map(quoted))} will still work: ${p.children!.length === 1 ? 'it keeps' : 'they keep'} the changes inherited from them.`,
        `${new Intl.ListFormat('ca').format(p.children!.map(quoted))} ${p.children!.length === 1 ? 'continuarà funcionant: conserva' : 'continuaran funcionant: conserven'} els canvis que n'hereta${p.children!.length === 1 ? '' : 'ven'}.`) : '',
      p.kept_bytes ? t(`${size(p.kept_bytes)} of matrices stay, because other versions use them.`, `Es queden ${size(p.kept_bytes)} de matrius, perquè les fan servir altres versions.`) : ''].filter(Boolean).join(' ')
  return (
    <div className="storage manage">
      <button type="button" className="link back" onClick={onBack}><ArrowLeft size={14} aria-hidden />{t('Storage', 'Emmagatzematge')}</button>
      <h3 ref={head} tabIndex={-1}>{t('What is stored', 'Què hi ha desat')}</h3>
      <div className="segmented" role="group" aria-label={t('What is shown', 'Què es mostra')}>
        {KINDS.map(k => <button key={k} type="button" aria-pressed={k === kind} disabled={busy} onClick={() => { setKind(k); setModel(''); clean() }}>{title(k)}{all[k] && ` (${grouped(all[k].length)})`}</button>)}
      </div>
      {!items ? !error && <p className="muted" role="status">{t('Loading…', 'Carregant…')}</p> : !items.length ? <p className="muted">{t('There is nothing here.', 'Aquí no hi ha res.')}</p> : <>
        <div className="ask-row fields">
          <label>{t('Model', 'Model')}<select value={model} disabled={busy} onChange={e => { setModel(e.target.value); clean() }}><option value="">{t('All', 'Tots')}</option>{models.map(m => <option key={m}>{m}</option>)}</select></label>
          <label>{t('Order', 'Ordre')}<select value={order} onChange={e => setOrder(e.target.value as typeof order)}>
            <option value="new">{t('Newest first', 'Més noves primer')}</option><option value="old">{t('Oldest first', 'Més antigues primer')}</option><option value="big">{t('Largest first', 'Més grans primer')}</option></select></label>
        </div>
        <label className="check"><input type="checkbox" disabled={busy || !free.length} checked={!!free.length && chosen.length === free.length} ref={e => { if (e) e.indeterminate = chosen.length > 0 && chosen.length < free.length }}
          onChange={e => pick(free.map(x => x.id), e.target.checked)} />{t(`All that can be deleted (${grouped(free.length)})`, `Totes les que es poden esborrar (${grouped(free.length)})`)}</label>
        <ul className="stored">
          {listed.slice(0, most).map(x => {
            const [name, more] = words(kind, x)
            return <li key={x.id} data-locked={!!x.locked}>
              <label><input type="checkbox" disabled={busy || !!x.locked} checked={!x.locked && picked.has(x.id)} onChange={e => pick([x.id], e.target.checked)} />
                <span><strong>{name}</strong><span className="muted small">{more.filter(Boolean).join(' · ')}</span>{x.locked && <span className="small why"><Lock size={12} aria-hidden />{why(x.locked)}</span>}</span></label>
              {kind === 'versions' && <a className="icon" aria-label={t(`Export ${x.name}`, `Exporta ${x.name}`)} title={t('Export', 'Exporta')} href={`/api/models/${encodeURIComponent(x.model)}/versions/${x.version}/export?lang=${lang}`} download><Download size={16} aria-hidden /></a>}
              <span className="bytes">{size(x.bytes)}</span>
            </li>
          })}
        </ul>
        {listed.length > most && <button type="button" className="link more" onClick={() => setMost(most + SHOWN)}>{t(`Show more (${grouped(listed.length - most)} left)`, `Mostra'n més (en queden ${grouped(listed.length - most)})`)}</button>}
      </>}
      {plan && <div className="sure" role="group" aria-label={t('Confirm', 'Confirma')}>
        <p>{t(`${count(kind, plan.count)} will be deleted and ${size(plan.bytes)} freed.`, `S'${plan.count === 1 ? 'esborrarà' : 'esborraran'} ${count(kind, plan.count)} i s'alliberaran ${size(plan.bytes)}.`)} {lost(plan)} {plan.failed?.join(' ')} {t('This cannot be undone.', 'No es pot desfer.')}</p>
        <div className="actions"><button type="button" className="btn" disabled={busy || !plan.count} onClick={() => void remove()}><Trash2 size={16} aria-hidden />{t('Delete them', 'Esborra-les')}</button>
          <button ref={cancel} type="button" className="btn" disabled={busy} onClick={() => { setPlan(null); setTimeout(() => erase.current?.focus()) }}>{t('Cancel', 'Cancel·la')}</button></div>
      </div>}
      <p className="error" role="alert">{error}</p>
      <p ref={status} role="status" tabIndex={-1} className="muted">{said}</p>
      {!!items?.length && <div className="manage-bar" hidden={!!plan}><span className="muted">{t(`${count(kind, chosen.length)} selected`, `${count(kind, chosen.length)} ${chosen.length === 1 ? 'seleccionada' : 'seleccionades'}`)}{chosen.length > 0 && `, ${size(chosen.reduce((n, x) => n + x.bytes, 0))}`}</span>
        <button ref={erase} type="button" className="btn" disabled={busy || !chosen.length} onClick={() => void ask()}><Trash2 size={16} aria-hidden />{t('Delete', 'Esborra')}</button></div>}
    </div>
  )
}
