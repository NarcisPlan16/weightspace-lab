import { ChevronRight, Copy, Download, RefreshCw, Upload } from 'lucide-react'
import { useEffect, useRef, useState, type DragEvent, type ReactNode } from 'react'
import { call, type Protocol } from './api'
import { grouped, lang, quoted, t } from './i18n'

export const DEFAULT = 'default'
export const kindOf = (p: Protocol) => p.builtin ? t('Comes with the app', "Ve amb l'app") : p.code ? t('Template and Python', 'Plantilla i Python') : t('Template', 'Plantilla')
const weights = (n: number) => t(`${grouped(n)} ${n === 1 ? 'weight' : 'weights'}`, `${grouped(n)} ${n === 1 ? 'pes' : 'pesos'}`)

interface Props {
  model: string; base: string; baseName: string; goal: string
  list: Protocol[]; failed: string
  /** The one shown on opening. */
  first: string
  onLoad: () => Promise<void>; onUse: (id: string) => void; onClose: () => void
}

/** The protocols: which there are, what each one sends and how it reads a reply. */
export default function Protocols({ model, base, baseName, goal, list, failed, first, onLoad, onUse, onClose }: Props) {
  const [id, setId] = useState(first)
  const [uploading, setUploading] = useState(false)
  /** What gets the focus once it is on screen. */
  const [focus, setFocus] = useState('[data-level]')
  const root = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const el = focus && root.current?.querySelector<HTMLElement>(focus)
    if (el) { el.focus(); setFocus('') }
  })
  const cur = list.find(p => p.id === id) ?? list[0]
  /** A protocol just made: it is shown once it is in the list. */
  const made = async (p: Protocol) => { await onLoad(); setId(p.id); setUploading(false); setFocus('[data-name]') }
  const back = () => { setUploading(false); setFocus('[data-upload]') }
  const crumbs: [string, () => void][] = [[t('Proposal', 'Proposta'), onClose], ['Protocols', back], ...(uploading ? [[t('Upload', 'Puja'), () => {}] as [string, () => void]] : [])]
  return (
    <div className="pane managing" ref={root}>
      <div className="pane-head">
        <nav className="crumbs" aria-label={t('Path', 'Ruta')}><ol>
          {crumbs.map(([name, go], i) => <li key={name}>
            {i > 0 && <ChevronRight size={14} aria-hidden />}
            {i === crumbs.length - 1 ? <h2 key={name} aria-current="page" tabIndex={-1} data-level>{name}</h2> : <button className="link" onClick={go}>{name}</button>}
          </li>)}
        </ol></nav>
        {!uploading && <button className="btn" data-upload onClick={() => { setUploading(true); setFocus('[data-level]') }}><Upload size={16} aria-hidden />{t('Upload a protocol', 'Puja un protocol')}</button>}
      </div>
      {failed && <p className="error" role="alert">{failed}</p>}
      {uploading ? <UploadForm onDone={made} onCancel={back} /> : <div className="protocols">
        <nav aria-label="Protocols"><ul>
          {list.map(p => <li key={p.id}><button aria-current={p.id === cur.id || undefined} onClick={() => setId(p.id)}>
            <strong>{p.name}</strong><span className="muted small">{kindOf(p)}{p.error && <span className="error">{t(', with an error', ', amb un error')}</span>}</span>
          </button></li>)}
        </ul></nav>
        <Detail key={cur.id} {...{ model, base, baseName, goal, onLoad, onUse }} p={cur} onMade={made} />
      </div>}
    </div>
  )
}

function Detail({ p, model, base, baseName, goal, onLoad, onUse, onMade }: Pick<Props, 'model' | 'base' | 'baseName' | 'goal' | 'onLoad' | 'onUse'> & { p: Protocol; onMade: (p: Protocol) => Promise<void> }) {
  const [tab, setTab] = useState<'request' | 'read'>('request')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const duplicate = async () => {
    setBusy(true); setError('')
    try { await onMade(await call<Protocol>(`/protocols/${p.id}/duplicate`, {})) } catch (e) { setError((e as Error).message); setBusy(false) }
  }
  const common = { p, base, url: `/models/${model}/protocols/${p.id}` }
  return (
    <section>
      <div><h3 tabIndex={-1} data-name>{p.name}</h3><p className="muted">{p.description}</p></div>
      <div className="actions">
        <button className="btn primary" disabled={!!p.error} onClick={() => onUse(p.id)}>{t('Use this one', 'Fes servir aquest')}</button>
        <button className="btn" disabled={busy} onClick={() => void duplicate()}><Copy size={16} aria-hidden />{t('Duplicate', 'Duplica')}</button>
        <a className="btn" href={`/api/protocols/${p.id}/download`} download><Download size={16} aria-hidden />{t('Download', 'Descarrega')} {p.ext}</a>
      </div>
      {error && <p className="error" role="alert">{error}</p>}
      <p className="muted small">{p.path ? <>{t('To edit it without uploading it, open this folder in VS Code:', 'Per editar-lo sense pujar-lo, obre aquesta carpeta a VS Code:')} <code>{p.path}</code></>
        : p.builtin && t('It comes with the app and cannot be modified. Duplicate it to make your own.', "Ve amb l'app i no es pot modificar. Duplica'l per fer-ne un de propi.")}</p>
      <div className="segmented" role="group" aria-label={t('What is shown', 'Què es mostra')}>
        <button aria-pressed={tab === 'request'} onClick={() => setTab('request')}>{t('Exact request', 'Petició exacta')}</button>
        <button aria-pressed={tab === 'read'} onClick={() => setTab('read')}>{t('Reading test', 'Prova de lectura')}</button>
      </div>
      <div hidden={tab !== 'request'}><Request {...common} place={`${model}, ${baseName}`} goal={goal} onLoad={onLoad} /></div>
      <div hidden={tab !== 'read'}><Reading {...common} /></div>
    </section>
  )
}

interface PartProps { p: Protocol; base: string; url: string }

function Request({ p, base, url, place, goal, onLoad }: PartProps & { place: string; goal: string; onLoad: () => Promise<void> }) {
  const [got, setGot] = useState<{ of: string; text: string; tokens: number; error: string } | null>(null)
  const [turn, setTurn] = useState(0)
  const wanted = JSON.stringify([url, base, goal, lang])
  useEffect(() => {
    let live = true
    call<{ text: string; tokens: number }>(`${url}/preview`, { base, goal })
      .then(r => live && setGot({ of: wanted, ...r, error: '' }), e => live && setGot({ of: wanted, text: '', tokens: 0, error: e.message }))
    return () => { live = false }
  }, [wanted, turn])
  const now = got?.of === wanted ? got : null
  // The file may have been edited outside, so its data and its error are asked for again too.
  const reload = (text: string) => <button className="btn" onClick={() => { setTurn(turn + 1); void onLoad() }}><RefreshCw size={16} aria-hidden />{text}</button>
  if (now?.error || p.error) return <><p className="refused" role="alert">{now?.error || p.error}</p>{reload(t('Check again', 'Torna-ho a comprovar'))}</>
  if (!now) return <p className="muted" role="status">{t('Loading…', 'Carregant…')}</p>
  return <>
    <div className="with-action">
      <p>{t('With', 'Amb')} <strong>{place}</strong>: {t(`about ${grouped(now.tokens)} tokens.`, `uns ${grouped(now.tokens)} tokens.`)} <span className="muted">{t('It is that of a first round, without a patch or earlier rounds. Nothing has been sent.', "És la d'una primera ronda, sense millora ni rondes anteriors. No s'ha enviat res.")}</span></p>
      {reload(t('Reload', 'Recarrega'))}
    </div>
    <pre tabIndex={0} aria-label={t('Exact request', 'Petició exacta')}>{now.text}</pre>
  </>
}

function Reading({ base, url }: PartProps) {
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const [got, setGot] = useState<{ summary: string; weights: number; params: { param: string; count: number }[] } | null>(null)
  const [error, setError] = useState('')
  const turn = useRef(0)
  const clear = () => { turn.current++; setBusy(false); setGot(null); setError('') }
  useEffect(clear, [base, lang])
  const read = async () => {
    clear()
    if (!text.trim()) { setError(t('Paste a reply first.', 'Enganxa una resposta abans.')); return }
    const mine = turn.current
    setBusy(true)
    try { const r = await call<NonNullable<typeof got>>(`${url}/read`, { base, text }); if (mine === turn.current) setGot(r) }
    catch (e) { if (mine === turn.current) setError((e as Error).message) }
    if (mine === turn.current) setBusy(false)
  }
  const where = got && (got.params.length === 1 ? t(`, all in ${got.params[0].param}`, `, tots a ${got.params[0].param}`) : `: ${got.params.map(x => `${x.param} (${grouped(x.count)})`).join(', ')}`)
  const untouched = t('Nothing has been sent or evaluated, and the patch has not changed.', "No s'ha enviat ni avaluat res, i la millora no ha canviat.")
  return <form className="ask" onSubmit={e => { e.preventDefault(); void read() }}>
    <label htmlFor="reply">{t('Paste a reply to see how it is read', 'Enganxa una resposta per veure com es llegeix')}</label>
    <textarea id="reply" rows={8} spellCheck={false} value={text} onChange={e => { setText(e.target.value); clear() }} />
    <div className="actions"><button className="btn" disabled={busy}>{t('Check the reading', 'Comprova la lectura')}</button></div>
    {got && <div className="read" role="status">
      <strong className="good">✓ {t('The reply is read well', 'La resposta es llegeix bé')}</strong>
      <p>{got.weights ? <>{t('It would change', 'Canviaria')} {weights(got.weights)}{where}.</> : t('It would not change any weight.', 'No canviaria cap pes.')}</p>
      {got.summary && <p>{t('Summary', 'Resum')}: {got.summary}</p>}
      <p className="muted small">{untouched}</p>
    </div>}
    {error && <div className="refused" role="alert"><p>{error}</p><p className="muted small">{untouched}</p></div>}
  </form>
}

interface Inspected { name: string; files: string[]; code: string | null; exists: string | null; loses_code: boolean; copy_name: string }

const base64 = (f: File) => new Promise<string>((ok, no) => {
  const r = new FileReader()
  r.onload = () => ok(String(r.result).split(',')[1] ?? '')
  r.onerror = () => no(new Error(t('The file could not be read.', "No s'ha pogut llegir el fitxer.")))
  r.readAsDataURL(f)
})

function UploadForm({ onDone, onCancel }: { onDone: (p: Protocol) => Promise<void>; onCancel: () => void }) {
  const [file, setFile] = useState<{ filename: string; content: string } | null>(null)
  const [got, setGot] = useState<Inspected | null>(null)
  const [mode, setMode] = useState<'replace' | 'copy'>('replace')
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const input = useRef<HTMLInputElement>(null)
  const turn = useRef(0)
  /** Reads what the file has. Nothing is saved yet. */
  const inspect = async (f?: File) => {
    if (!f) return
    const mine = ++turn.current
    setFile(null); setGot(null); setError('')
    try {
      const next = { filename: f.name, content: await base64(f) }
      const r = await call<Inspected>('/protocols/inspect', next)
      if (mine !== turn.current) return
      setFile(next); setGot(r); setMode('replace'); setName(r.copy_name)
    } catch (e) { if (mine === turn.current) setError((e as Error).message) }
  }
  const save = async () => {
    setBusy(true); setError('')
    const as = got!.exists === null ? 'new' : mode
    try { await onDone(await call<Protocol>('/protocols', { ...file, mode: as, ...(as === 'copy' ? { name: name.trim() } : as === 'replace' ? { target: got!.exists } : {}), allow_code: got!.code !== null })) }
    catch (e) { setError((e as Error).message); setBusy(false) }
  }
  const drop = (e: DragEvent) => { e.preventDefault(); if (!busy) void inspect(e.dataTransfer.files[0]) }
  const code = got?.code != null
  const action = !got || got.exists === null ? code ? t('Save and allow the code', 'Desa i permet el codi') : t('Save', 'Desa')
    : mode === 'copy' ? code ? t('Save the copy and allow the code', 'Desa la còpia i permet el codi') : t('Save the copy', 'Desa la còpia')
    : code ? t('Replace and allow the code', 'Substitueix i permet el codi') : t('Replace', 'Substitueix')
  const option = (m: typeof mode, text: string): ReactNode => <label className="check"><input type="radio" name="same" checked={mode === m} onChange={() => setMode(m)} />{text}</label>
  return (
    <form className="ask upload" onSubmit={e => { e.preventDefault(); void save() }}>
      <div className="drop" onDragOver={e => e.preventDefault()} onDrop={drop}>
        <div role="status"><strong>{file ? file.filename : t('A .md or .zip file', 'Un fitxer .md o .zip')}</strong>
          <p className="muted small">{got ? new Intl.ListFormat(lang).format(got.files) : t('You will see what it has before saving it.', 'Veuràs què conté abans de desar-lo.')}</p></div>
        <input ref={input} type="file" accept=".md,.zip" hidden onChange={e => { void inspect(e.target.files?.[0]); e.target.value = '' }} />
        <button type="button" className="btn" disabled={busy} onClick={() => input.current!.click()}>{file ? t('Choose another file', 'Tria un altre fitxer') : t('Choose a file', 'Tria un fitxer')}</button>
      </div>
      {got && got.exists === null && <p>{t('It will be saved as', 'Es desarà com a')} <strong>{quoted(got.name)}</strong>.</p>}
      {got && got.exists !== null && <fieldset disabled={busy}>
        <legend>{t(`You already have a protocol called ${quoted(got.name)}`, `Ja tens un protocol que es diu ${quoted(got.name)}`)}</legend>
        {option('replace', t('Replace it', 'Substitueix-lo'))}
        {option('copy', t('Save a copy', "Desa'n una còpia"))}
        {mode === 'copy' && <label className="copy-name">{t('Name of the copy', 'Nom de la còpia')}<input required maxLength={80} value={name} onChange={e => { setName(e.target.value); setError('') }} /></label>}
        {mode === 'replace' && got.loses_code && <p className="warn">{t('The current one has a protocol.py and this file does not: it will be deleted.', "L'actual té un protocol.py i aquest fitxer no en porta: s'esborrarà.")}</p>}
        <p className="muted small">{t('Versions made with the old protocol keep their own copy of it.', 'Les versions fetes amb el protocol antic en conserven la seva còpia.')}</p>
      </fieldset>}
      {code && <>
        <h3>{t('Code that will run', "Codi que s'executarà")}: protocol.py</h3>
        <pre tabIndex={0} aria-label={t('Contents of protocol.py', 'Contingut de protocol.py')}>{got!.code}</pre>
        <p className="warn">{t('This code will run on your computer, without isolation. It will be able to read files and access the internet. Upload it only if you trust it.', "Aquest codi s'executarà al teu ordinador, sense aïllament. Podrà llegir fitxers i accedir a internet. Puja'l només si te'n refies.")}</p>
      </>}
      {error && <p className="error" role="alert">{error}</p>}
      <div className="actions">
        <button className="btn primary" disabled={!got || busy || (got.exists !== null && mode === 'copy' && !name.trim())}>{action}</button>
        <button type="button" className="btn" onClick={onCancel}>{t('Cancel', 'Cancel·la')}</button>
      </div>
    </form>
  )
}
