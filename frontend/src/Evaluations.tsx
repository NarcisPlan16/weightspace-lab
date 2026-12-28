import { ArrowLeft, Copy, Download, FileText, Pencil, Plus, Trash2 } from 'lucide-react'
import { useEffect, useRef, useState, type DragEvent, type FormEvent } from 'react'
import { call, type EvaluationFiles, type EvaluationItem, type EvaluationSpec, type Model } from './api'
import { Sheet } from './Card'
import { grouped, lang, quoted, t } from './i18n'
import { CodeReview, Progress, useSending } from './Import'
import { size } from './Settings'

const TASKS: [string, () => string][] = [['classification', () => t('Classification', 'Classificació')], ['regression', () => t('Regression', 'Regressió')],
  ['reconstruction', () => t('Reconstruction', 'Reconstrucció')]]
const taskName = (id: string) => TASKS.find(([x]) => x === id)?.[1]() ?? id
const kindName = (x: EvaluationItem) => x.kind === 'endpoint' ? t('Server', 'Servidor') : x.kind === 'python' ? t('Python code', 'Codi Python') : t('Built-in task', 'Tasca incorporada')
const DATA = /\.(npz|csv|pt)$/i
const ACCEPTED = /\.(npz|csv|pt|py|zip)$|^evaluation\.toml$/i

type View = { at: 'list'; focus?: string } | { at: 'new' } | { at: 'edit'; item: EvaluationItem }

/** The evaluations there are: which one this model uses, and how to make, change and delete them. */
export default function Evaluations({ model, onModel, onClose }: { model: Model; onModel: (m: Model) => void; onClose: () => void }) {
  const [items, setItems] = useState<EvaluationItem[] | null>(null)
  const [view, setView] = useState<View>({ at: 'list' })
  const [error, setError] = useState('')
  const load = async () => { setItems(await call<EvaluationItem[]>('/evaluations')); setError('') }
  const loaded = () => load().catch(e => setError(e.message))
  useEffect(() => { void loaded() }, [lang])
  const back = (focus = '') => { setView({ at: 'list', focus }); void loaded() }
  return (
    <Sheet title={t('Evaluations', 'Avaluacions')} onClose={onClose}>{close =>
      view.at === 'new' ? <New onBack={back} />
        : view.at === 'edit' ? <Edit item={view.item} onBack={() => back(view.item.id)} />
        : <List model={model} items={items} error={error} focus={view.focus} onRetry={() => void loaded()} onReload={load} onNew={() => setView({ at: 'new' })}
          onEdit={item => setView({ at: 'edit', item })} onUse={m => { onModel(m); close() }} />}
    </Sheet>
  )
}

interface ListProps {
  model: Model; items: EvaluationItem[] | null; error: string; focus?: string
  onRetry: () => void; onReload: () => Promise<void>; onNew: () => void; onEdit: (x: EvaluationItem) => void; onUse: (m: Model) => void
}

function List({ model, items, error, focus, onRetry, onReload, onNew, onEdit, onUse }: ListProps) {
  const [busy, setBusy] = useState(false)
  const [failed, setFailed] = useState({ id: '', error: '' })
  const [sure, setSure] = useState('')
  /** What gets the focus once it is on screen. */
  const [next, setNext] = useState(focus ? `[data-item="${focus}"]` : '')
  const root = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const el = next && root.current?.querySelector<HTMLElement>(next)
    if (el) { el.focus(); setNext('') }
  })
  const act = async (id: string, f: () => Promise<void>) => {
    setBusy(true); setFailed({ id: '', error: '' })
    try { await f() } catch (e) { setFailed({ id, error: (e as Error).message }) }
    setBusy(false)
  }
  const use = (id: string, evaluation: string) => act(id, async () => onUse(await call<Model>(`/models/${model.name}/card`, { card: { ...model.card, evaluation } }, 'PUT')))
  const duplicate = (id: string) => act(id, async () => {
    const made = await call<EvaluationItem>(`/evaluations/${id}/duplicate`, undefined, 'POST')
    await onReload(); setNext(`[data-item="${made.id}"]`)
  })
  const remove = (id: string) => act(id, async () => {
    await call(`/evaluations/${id}`, undefined, 'DELETE')
    setSure(''); await onReload(); setNext('[data-new]')
  })
  const current = model.card?.evaluation
  return (
    <div className="sheet" ref={root}>
      <p className="muted">{t('An evaluation says what a network should give: a task and its data, or a server that measures it.', 'Una avaluació diu què ha de donar una xarxa: una tasca i les seves dades, o un servidor que la mesura.')}</p>
      <div className="actions"><button className="btn primary" data-new data-first onClick={onNew}><Plus size={16} aria-hidden />{t('New evaluation', 'Avaluació nova')}</button></div>
      {error && <><p className="error" role="alert">{error}</p><div className="actions"><button className="btn" onClick={onRetry}>{t('Try again', 'Torna-ho a provar')}</button></div></>}
      {!items ? !error && <p className="muted" role="status">{t('Loading…', 'Carregant…')}</p> : !items.length ? <p className="muted">{t('There is no evaluation yet.', 'Encara no hi ha cap avaluació.')}</p> : <ul className="evaluations">
        {items.map(x => <li key={x.id} data-used={x.id === current || undefined}>
          <h3 tabIndex={-1} data-item={x.id}>{x.name}</h3>
          <p className="muted small">{[kindName(x), x.kind === 'builtin' && taskName(x.task), x.data, x.data && x.bytes ? size(x.bytes) : ''].filter(Boolean).join(' · ')}</p>
          {x.id === current && <p><span className="badge">{t('Used by this model', 'La fa servir aquest model')}</span></p>}
          {x.description && <p>{x.description}</p>}
          {x.error && <p className="error">{x.error}</p>}
          <div className="actions">
            {x.id === current ? <button className="btn" disabled={busy} onClick={() => void use(x.id, '')}>{t('Stop using it', 'Deixa de fer-la servir')}</button>
              : <button className="btn" disabled={busy} aria-label={t(`Use ${x.name} for this model`, `Fes servir ${x.name} en aquest model`)} onClick={() => void use(x.id, x.id)}>{t('Use for this model', 'Fes-la servir')}</button>}
            <button className="btn quiet" aria-label={t(`Edit ${x.name}`, `Edita ${x.name}`)} onClick={() => onEdit(x)}><Pencil size={16} aria-hidden />{t('Edit', 'Edita')}</button>
            <button className="btn quiet" disabled={busy} aria-label={t(`Duplicate ${x.name}`, `Duplica ${x.name}`)} onClick={() => void duplicate(x.id)}><Copy size={16} aria-hidden />{t('Duplicate', 'Duplica')}</button>
            <a className="btn quiet" aria-label={x.data ? t(`Download ${x.name} without its data`, `Descarrega ${x.name} sense les dades`) : t(`Download ${x.name}`, `Descarrega ${x.name}`)} href={`/api/evaluations/${x.id}/download?data=0`} download><Download size={16} aria-hidden />{t('Download', 'Descarrega')}</a>
            {x.data && <a className="btn quiet" aria-label={t(`Download ${x.name} with its data`, `Descarrega ${x.name} amb les dades`)} href={`/api/evaluations/${x.id}/download?data=1`} download><Download size={16} aria-hidden />{t('With data', 'Amb dades')}</a>}
            <button className="btn quiet" data-delete={x.id} aria-label={t(`Delete ${x.name}`, `Esborra ${x.name}`)} disabled={busy} onClick={() => { setSure(x.id); setFailed({ id: '', error: '' }); setNext('[data-cancel]') }}><Trash2 size={16} aria-hidden />{t('Delete', 'Esborra')}</button>
          </div>
          {sure === x.id && <div className="sure" role="group" aria-label={t('Confirm', 'Confirma')}>
            <p>{t(`${quoted(x.name)} will be deleted, with the data in its folder. This cannot be undone.`, `S'esborrarà ${quoted(x.name)}, amb les dades de la seva carpeta. No es pot desfer.`)}</p>
            <div className="actions"><button className="btn" disabled={busy} onClick={() => void remove(x.id)}><Trash2 size={16} aria-hidden />{t('Delete it', 'Esborra-la')}</button>
              <button className="btn" data-cancel disabled={busy} onClick={() => { setSure(''); setNext(`[data-delete="${x.id}"]`) }}>{t('Cancel', 'Cancel·la')}</button></div>
          </div>}
          {failed.id === x.id && <p className="error" role="alert">{failed.error}</p>}
          <p className="muted small path"><FileText size={14} aria-hidden /><code>{x.path}</code></p>
        </li>)}
      </ul>}
    </div>
  )
}

function Head({ title, onBack }: { title: string; onBack: () => void }) {
  const head = useRef<HTMLHeadingElement>(null)
  useEffect(() => head.current?.focus(), [])
  return <>
    <button type="button" className="link back" onClick={onBack}><ArrowLeft size={14} aria-hidden />{t('All evaluations', 'Totes les avaluacions')}</button>
    <h3 ref={head} tabIndex={-1}>{title}</h3>
  </>
}

/** What is written in the fields, apart from what the files say. */
interface Form { name: string; description: string; task: string; targets: string; threshold: string; seconds: string; url: string; key: string; data: string; labels: boolean }

const formOf = (s: EvaluationSpec, name = s.name ?? ''): Form => ({
  name, description: s.description ?? '', task: s.task || 'classification', targets: s.targets?.join(', ') ?? '', threshold: s.options?.threshold === undefined ? '' : String(s.options.threshold),
  seconds: String(s.seconds ?? 600), url: s.endpoint?.url ?? '', key: s.endpoint?.key_env ?? '', data: s.data ?? '', labels: s.options?.labels === true,
})

/** What the fields add to what there was: keys the form does not show are kept. */
function specOf(f: Form, base: EvaluationSpec, shows: Shows): EvaluationSpec {
  const spec: EvaluationSpec = { ...base, name: f.name.trim(), seconds: Number(f.seconds) }
  if (f.description.trim()) spec.description = f.description.trim(); else delete spec.description
  if (shows.endpoint) return { ...spec, endpoint: { url: f.url.trim(), ...(f.key.trim() && { key_env: f.key.trim() }) } }
  if (shows.task) spec.task = f.task
  if (shows.targets) spec.targets = f.targets.split(',').map(x => x.trim()).filter(Boolean)
  if (shows.path) spec.data = f.data.trim()
  if (shows.task) {
    const options = { ...spec.options }
    if (f.threshold.trim() && f.task !== 'regression') options.threshold = Number(f.threshold.replace(',', '.')); else delete options.threshold
    if (f.labels && f.task === 'reconstruction') options.labels = true; else delete options.labels
    spec.options = options
  }
  return spec
}

interface Shows { endpoint: boolean; task: boolean; targets: boolean; path: boolean }

function Fields({ f, set, shows, columns }: { f: Form; set: (f: Form) => void; shows: Shows; columns?: string[] | null }) {
  const field = (k: Exclude<keyof Form, 'labels'>) => (e: { target: { value: string } }) => set({ ...f, [k]: e.target.value })
  return <>
    <label className="stacked">{t('Name', 'Nom')}<input required maxLength={80} value={f.name} onChange={field('name')} /></label>
    <label className="stacked">{t('Description (optional)', 'Descripció (opcional)')}<input maxLength={300} value={f.description} onChange={field('description')} /></label>
    {shows.endpoint && <>
      <label className="stacked">{t('Address of the server', 'Adreça del servidor')}<input type="url" required value={f.url} placeholder="http://localhost:9000" spellCheck={false} onChange={field('url')} /></label>
      <label className="stacked">{t('Name of the key (optional)', 'Nom de la clau (opcional)')}<input value={f.key} placeholder="MY_SERVER_KEY" spellCheck={false} onChange={field('key')} />
        <small className="muted">{t('The name under which the key is in the file .secrets, not the key itself.', 'El nom amb què la clau és al fitxer .secrets, no la clau.')}</small></label>
    </>}
    {shows.path && <label className="stacked">{t('Full path of the data file', 'Ruta completa del fitxer de dades')}<input required value={f.data} placeholder={t('.npz, .csv or .pt', '.npz, .csv o .pt')} spellCheck={false} onChange={field('data')} /></label>}
    {shows.task && <label className="stacked">{t('Task', 'Tasca')}<select value={f.task} onChange={field('task')}>{TASKS.map(([id, name]) => <option key={id} value={id}>{name()}</option>)}</select></label>}
    {shows.targets && <label className="stacked">{t('Target columns', 'Columnes objectiu')}<input value={f.targets} placeholder="class" spellCheck={false} onChange={field('targets')} />
      <small className="muted">{t('Columns that are not inputs, separated by commas.', 'Les columnes que no són entrades, separades per comes.')}
        {columns?.length ? t(` The file has: ${columns.join(', ')}.`, ` El fitxer té: ${columns.join(', ')}.`) : ''}</small></label>}
    {shows.task && f.task !== 'regression' && <label className="stacked">{t('Threshold (optional)', 'Llindar (opcional)')}<input inputMode="decimal" pattern={String.raw`\s*(-?\d+([.,]\d+)?\s*)?`} title={t('A number', 'Un número')} value={f.threshold} onChange={field('threshold')} />
      <small className="muted">{f.task === 'reconstruction' ? t('An example whose error is above it raises an alarm.', "Un exemple amb un error per sobre fa saltar l'alarma.") : t('Probability from which it counts as class 1.', 'Probabilitat a partir de la qual es compta com a classe 1.')}</small></label>}
    {shows.task && f.task === 'reconstruction' && <label className="check"><input type="checkbox" checked={f.labels} onChange={e => set({ ...f, labels: e.target.checked })} />
      {t('The targets say which examples are faulty (0 is normal)', 'Els objectius diuen quins exemples són defectuosos (0 és normal)')}</label>}
    <label className="stacked">{t('Time limit of one measurement', "Temps màxim d'una mesura")}<span className="unit"><input type="number" min={1} step="any" required value={f.seconds} onChange={field('seconds')} />s</span></label>
  </>
}

type Source = 'files' | 'path' | 'endpoint'

function New({ onBack }: { onBack: (id?: string) => void }) {
  const [source, setSource] = useState<Source>('files')
  const [got, setGot] = useState<EvaluationFiles | null>(null)
  const [f, setF] = useState(formOf({}))
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const input = useRef<HTMLInputElement>(null), choose = useRef<HTMLButtonElement>(null), review = useRef<HTMLDivElement>(null)
  const { sending, send: upload, id, stop, done } = useSending()
  useEffect(() => () => stop(), [])
  useEffect(() => { if (got) review.current?.focus() }, [got])
  const send = async (files: File[]) => {
    setError(''); setGot(null)
    if (!files.length) return
    const wrong = files.find(x => !ACCEPTED.test(x.name))
    if (wrong) return setError(t(`${quoted(wrong.name)} cannot be used. Choose a data file (.npz, .csv, .pt), evaluation.py, evaluation.toml or a .zip.`,
      `${quoted(wrong.name)} no serveix. Tria un fitxer de dades (.npz, .csv, .pt), evaluation.py, evaluation.toml o un .zip.`))
    try {
      const r = await upload(files, iid => call<EvaluationFiles>('/evaluations/inspect', { import: iid }))
      if (r) { setGot(r); setF(formOf(r.spec, r.name)) }
    } catch (e) { setError((e as Error).message) }
  }
  const code = got?.code && Object.keys(got.code).length ? got.code : null
  const python = !!code && Object.keys(code).some(n => n.endsWith('evaluation.py'))
  const data = got?.spec.data || got?.files.find(n => DATA.test(n))
  const shows: Shows = { endpoint: source === 'endpoint' || !!got?.spec.endpoint, task: source !== 'endpoint' && !got?.spec.endpoint && !python,
    targets: source === 'path' ? /\.csv$/i.test(f.data.trim()) : !!data && /\.csv$/i.test(data), path: source === 'path' }
  const ready = source !== 'files' || !!got
  const save = async (e: FormEvent) => {
    e.preventDefault()
    setBusy(true); setError('')
    try {
      const base: EvaluationSpec = source === 'files' ? got!.spec : {}
      const made = await call<EvaluationItem>('/evaluations', { import: source === 'files' ? id() : null, spec: specOf(f, base, shows), allow_code: !!code })
      done()
      onBack(made.id)
    } catch (x) { setError((x as Error).message); setBusy(false) }
  }
  const pick = (s: Source) => { stop(); setGot(null); setError(''); setSource(s); setF(formOf({})) }
  const drop = (e: DragEvent) => { e.preventDefault(); if (!sending) void send([...e.dataTransfer.files]) }
  const { summary } = got ?? {}
  return (
    <form className="sheet" onSubmit={e => void save(e)}>
      <Head title={t('New evaluation', 'Avaluació nova')} onBack={() => onBack()} />
      <div className="segmented" role="group" aria-label={t('What it is made of', 'De què es fa')}>
        {([['files', t('Files', 'Fitxers')], ['path', t('Data by path', 'Dades per ruta')], ['endpoint', t('Server', 'Servidor')]] as const).map(([s, name]) =>
          <button key={s} type="button" aria-pressed={source === s} disabled={busy} onClick={() => pick(s)}>{name}</button>)}
      </div>
      {source === 'files' && (sending ? <Progress sending={sending} reading={t('Reading the files…', 'Llegint els fitxers…')} onStop={() => { stop(); setTimeout(() => choose.current?.focus()) }} />
        : <div className="drop" onDragOver={e => e.preventDefault()} onDrop={drop}>
          <div><strong>{got ? new Intl.ListFormat(lang).format(got.files) : t('A data file, your evaluation.py or a .zip', 'Un fitxer de dades, el teu evaluation.py o un .zip')}</strong>
            <p className="muted small">{t('.npz, .csv or .pt. Nothing is saved until you confirm it.', '.npz, .csv o .pt. No es desa res fins que ho confirmis.')}</p></div>
          <input ref={input} type="file" multiple accept=".npz,.csv,.pt,.py,.toml,.zip" hidden onChange={e => { const files = [...e.target.files!]; e.target.value = ''; void send(files) }} />
          <button ref={choose} type="button" className="btn" disabled={busy} onClick={() => input.current!.click()}>{got ? t('Choose other files', 'Tria uns altres fitxers') : t('Choose files', 'Tria fitxers')}</button>
        </div>)}
      {got && <div className="review" ref={review} tabIndex={-1} role="group" aria-label={t('What the files have', 'Què contenen els fitxers')}>
        {got.exists && <p className="note">{t(`There is already an evaluation called ${quoted(got.name)}: write another name.`, `Ja hi ha una avaluació que es diu ${quoted(got.name)}: escriu un altre nom.`)}</p>}
        {summary?.sizes && <dl className="facts-list">
          <div><dt>{t('Validation examples', 'Exemples de validació')}</dt><dd>{grouped(summary.sizes.val ?? 0)}</dd></div>
          <div><dt>{t('Test examples', 'Exemples de prova')}</dt><dd>{grouped(summary.sizes.test ?? 0)}</dd></div>
          {summary.inputs && <div><dt>{t('Shape of one input', "Forma d'una entrada")}</dt><dd>{shape(summary.inputs)}</dd></div>}
          {summary.targets && <div><dt>{t('Shape of one target', "Forma d'un objectiu")}</dt><dd>{shape(summary.targets)}</dd></div>}
        </dl>}
        {got.notes.length > 0 && <ul className="notes">{got.notes.map((n, i) => <li key={i} data-level={n.level}><span><strong>{n.level === 'warning' ? t('Warning', 'Avís') : t('Note', 'Nota')}:</strong> {n.text}</span></li>)}</ul>}
      </div>}
      {ready && <Fields f={f} set={x => { setF(x); setError('') }} shows={shows} columns={summary?.columns} />}
      {code && <CodeReview code={code} />}
      {error && <p className="error" role="alert">{error}</p>}
      <div className="actions">
        <button className="btn primary" disabled={!ready || busy}>{busy ? t('Saving…', 'Desant…') : code ? t('Save and allow the code', 'Desa i permet el codi') : t('Save the evaluation', "Desa l'avaluació")}</button>
        <button type="button" className="btn" onClick={() => onBack()}>{t('Cancel', 'Cancel·la')}</button>
      </div>
    </form>
  )
}

/** The shape of one example, without the batch. */
const shape = (x: number[]) => x.length ? x.join(' × ') : t('one number', 'un número')

function Edit({ item, onBack }: { item: EvaluationItem; onBack: () => void }) {
  const [f, setF] = useState(formOf(item.spec, item.name))
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const data = item.spec.data ?? item.data
  const shows: Shows = { endpoint: item.kind === 'endpoint', task: item.kind === 'builtin', targets: !!data && /\.csv$/i.test(data), path: false }
  const save = async (e: FormEvent) => {
    e.preventDefault()
    setBusy(true); setError('')
    try { await call(`/evaluations/${item.id}`, { spec: specOf(f, item.spec, shows) }, 'PUT'); onBack() } catch (x) { setError((x as Error).message); setBusy(false) }
  }
  return (
    <form className="sheet" onSubmit={e => void save(e)}>
      <Head title={t(`Edit ${item.name}`, `Edita ${item.name}`)} onBack={onBack} />
      {item.error && <p className="error">{item.error}</p>}
      <Fields f={f} set={x => { setF(x); setError('') }} shows={shows} />
      <p className="muted small">{t('Results measured before a change that affects the figures are kept apart, and are not compared with the new ones.',
        'Els resultats mesurats abans d’un canvi que afecti les xifres es conserven a part i no es comparen amb els nous.')}</p>
      {error && <p className="error" role="alert">{error}</p>}
      <div className="actions">
        <button className="btn primary" disabled={busy}>{busy ? t('Saving…', 'Desant…') : t('Save the changes', 'Desa els canvis')}</button>
        <button type="button" className="btn" onClick={onBack}>{t('Cancel', 'Cancel·la')}</button>
      </div>
    </form>
  )
}
