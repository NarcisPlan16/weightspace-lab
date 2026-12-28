import { Download, File as FileIcon, Folder, Square, TriangleAlert } from 'lucide-react'
import { useEffect, useRef, useState, type DragEvent } from 'react'
import { call, upload, type Card, type EvaluationItem, type Inspection, type Model, type Version } from './api'
import { CardForm, Sheet } from './Card'
import { lang, quoted, t } from './i18n'
import { size } from './Settings'

const WEIGHTS = /\.(pt|pth|safetensors)$/i
const listed = (names: string[]) => new Intl.ListFormat(lang).format(names)

/** What is sent of what was chosen. From a folder, only the card, the weights and the code: it may hold much else. */
function relevant(files: File[], folder: boolean): File[] {
  const found = files.filter(f => f.name === 'model.toml' || WEIGHTS.test(f.name) || /\.py$/i.test(f.name) || !folder && /\.zip$/i.test(f.name))
  if (!folder && found.length < files.length) throw new Error(t(`${quoted(files.find(f => !found.includes(f))!.name)} cannot be imported. Choose a .pt, .pth, .safetensors, .zip or .py file, or a folder.`,
    `${quoted(files.find(f => !found.includes(f))!.name)} no es pot importar. Tria un fitxer .pt, .pth, .safetensors, .zip o .py, o una carpeta.`))
  const weights = found.filter(f => WEIGHTS.test(f.name)).map(f => f.name)
  if (folder && !weights.length) throw new Error(t('There is no file of weights in the folder: .pt, .pth or .safetensors.', "A la carpeta no hi ha cap fitxer de pesos: .pt, .pth o .safetensors."))
  if (weights.length > 1) throw new Error(t(`A model has one file of weights, and there are ${weights.length}: ${listed(weights)}.`, `Un model té un sol fitxer de pesos, i n'hi ha ${weights.length}: ${listed(weights)}.`))
  return found
}

/** The files of what is dropped. Of a folder, those directly in it. */
async function dropped(data: DataTransfer): Promise<{ files: File[]; folder: boolean }> {
  // They have to be asked for before anything is awaited.
  const loose = [...data.files]
  const dir = [...data.items].map(i => i.webkitGetAsEntry?.()).find(e => e?.isDirectory) as FileSystemDirectoryEntry | undefined
  if (!dir) return { files: loose, folder: false }
  const reader = dir.createReader(), files: File[] = []
  for (;;) {
    const some = await new Promise<FileSystemEntry[]>((ok, no) => reader.readEntries(ok, no))
    if (!some.length) return { files, folder: true }
    for (const e of some) if (e.isFile) files.push(await new Promise<File>((ok, no) => (e as FileSystemFileEntry).file(ok, no)))
  }
}

interface Sending { sent: number; total: number }

/** Sends files to an import session of the backend, with progress, and deletes what it has if it is left. */
export function useSending() {
  const [sending, setSending] = useState<Sending | null>(null)
  /** The import in progress in the backend, and what stops sending it. */
  const current = useRef<{ id: string | null; stop: AbortController } | null>(null)

  /** Stops what is being sent and deletes what the backend has of it. */
  const drop = (keepalive = false) => {
    const { id, stop } = current.current ?? {}
    current.current = null
    stop?.abort()
    if (id) void fetch(`/api/imports/${id}`, { method: 'DELETE', keepalive }).catch(() => { /* the backend will drop it */ })
  }
  useEffect(() => {
    const leave = () => drop(true)
    window.addEventListener('pagehide', leave)
    return () => window.removeEventListener('pagehide', leave)
  }, [])

  /** What `inspect` says of the files once they are there. Null if it was cancelled or replaced by another. */
  const send = async <T,>(files: File[], inspect: (id: string) => Promise<T>): Promise<T | null> => {
    drop()
    const mine: NonNullable<typeof current.current> = { id: null, stop: new AbortController() }
    try {
      const total = files.reduce((sum, f) => sum + f.size, 0)
      current.current = mine
      setSending({ sent: 0, total })
      const { id } = await call<{ id: string }>('/imports', undefined, 'POST')
      mine.id = id
      // Left while it was being created.
      if (current.current !== mine) { current.current = mine; drop(); return null }
      let done = 0
      for (const f of files) {
        await upload(`/imports/${id}/files/${encodeURIComponent(f.name)}`, f, mine.stop.signal, sent => setSending({ sent: done + sent, total }))
        done += f.size
        setSending({ sent: done, total })
      }
      const r = await inspect(id)
      if (current.current !== mine) return null
      setSending(null)
      return r
    } catch (e) {
      if (current.current && current.current !== mine) return null
      if (current.current) drop()
      setSending(null)
      if ((e as Error).name === 'AbortError') return null
      throw e
    }
  }
  return {
    sending, send, id: () => current.current?.id ?? null,
    stop: () => { drop(); setSending(null) },
    /** The backend has used it up: there is nothing left to delete. */
    done: () => { current.current = null },
  }
}

export function Progress({ sending, reading, onStop }: { sending: Sending; reading: string; onStop: () => void }) {
  return <div className="sending">
    <p role="status">{sending.sent < sending.total ? t('Sending the files…', 'Enviant els fitxers…') : reading}</p>
    <progress max={sending.total || 1} value={sending.sent < sending.total ? sending.sent : undefined} aria-label={t('Upload progress', "Progrés de l'enviament")} />
    <p className="muted small">{t(`${size(sending.sent)} of ${size(sending.total)}`, `${size(sending.sent)} de ${size(sending.total)}`)}</p>
    <button type="button" className="btn" autoFocus onClick={onStop}><Square size={14} aria-hidden />{t('Cancel', 'Cancel·la')}</button>
  </div>
}

/** The code that will run if it is allowed, to be read first. */
export function CodeReview({ code }: { code: Record<string, string> }) {
  return <>
    {Object.entries(code).map(([name, text]) => <div key={name} className="code">
      <h3>{t('Code that will run', "Codi que s'executarà")}: {name}</h3>
      <pre tabIndex={0} aria-label={t(`Contents of ${name}`, `Contingut de ${name}`)}>{text}</pre>
    </div>)}
    <p className="warn"><TriangleAlert size={16} aria-hidden />{t('This code will run on your computer, without isolation. It will be able to read files and access the internet. Allow it only if you trust it.',
      "Aquest codi s'executarà al teu ordinador, sense aïllament. Podrà llegir fitxers i accedir a internet. Permet-ho només si te'n refies.")}</p>
  </>
}

/** Choosing the files of a model, sending them and reviewing what was recognised before saving it. */
export default function ImportDialog({ onClose, onImported }: { onClose: () => void; onImported: (name: string) => void }) {
  const { sending, send: upload_, id, stop: cancel, done } = useSending()
  const [got, setGot] = useState<Inspection | null>(null)
  const [name, setName] = useState('')
  const [card, setCard] = useState<Card | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const file = useRef<HTMLInputElement>(null), folder = useRef<HTMLInputElement>(null), field = useRef<HTMLInputElement>(null), choose = useRef<HTMLButtonElement>(null)
  useEffect(() => { if (got) field.current?.focus() }, [got])

  const send = async (chosen: File[], isFolder: boolean) => {
    setError('')
    if (!chosen.length) return cancel()
    try {
      const r = await upload_(relevant(chosen, isFolder), i => call<Inspection>(`/imports/${i}/inspect`, undefined, 'POST'))
      if (r) { setGot(r); setCard(r.card); setName(r.exists ? r.free_name : r.name) }
    } catch (e) { setError((e as Error).message) }
  }
  const stop = () => { cancel(); setTimeout(() => choose.current?.focus()) }
  const onDrop = (e: DragEvent) => { e.preventDefault(); if (!sending && !got) void dropped(e.dataTransfer).then(d => send(d.files, d.folder), x => setError(x.message)) }
  const code = got?.code && Object.keys(got.code).length ? got.code : null
  const save = async (close: () => void) => {
    setBusy(true); setError('')
    try {
      const r = await call<{ name: string }>(`/imports/${id()}`, { name: name.trim(), card, ...(code && { allow_code: true }) })
      done()
      close()
      onImported(r.name)
    } catch (e) { setError((e as Error).message); setBusy(false) }
  }
  const pick = (isFolder: boolean) => (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = [...e.target.files!].filter(f => !isFolder || f.webkitRelativePath.split('/').length === 2)
    e.target.value = ''
    void send(files, isFolder)
  }

  return (
    <Sheet title={t('Import a model', 'Importa un model')} onClose={() => { cancel(); onClose() }}>{close =>
      got ? <form className="sheet" onSubmit={e => { e.preventDefault(); void save(close) }}>
        <p className="muted">{t('Nothing has been saved yet.', 'Encara no s’ha desat res.')} {listed(got.files)} ({size(got.bytes)})</p>
        <label className="stacked">{t('Name', 'Nom')}
          <input ref={field} required maxLength={80} value={name} aria-describedby={got.exists ? 'taken' : undefined} onChange={e => { setName(e.target.value); setError('') }} /></label>
        {got.exists && <p className="note" id="taken">{t(`There is already a model called ${quoted(got.name)}, so another name is proposed.`, `Ja hi ha un model que es diu ${quoted(got.name)}: es proposa un altre nom.`)}</p>}
        {got.evaluation && <p className="note">{t(`It brings an evaluation, ${quoted(got.evaluation.name)}, `, `Porta una avaluació, ${quoted(got.evaluation.name)}, `)}
          {got.evaluation.data ? t('with its data. It will be saved with the model.', 'amb les dades. Es desarà amb el model.') : t('without data. It will be saved with the model.', 'sense les dades. Es desarà amb el model.')}</p>}
        {card ? <CardForm card={card} onChange={c => { setCard(c); setError('') }} structure={got.structure} notes={got.notes} />
          : <p>{t('It is a 2D MLP saved by WeightSpace Lab: it opens as it is, and only needs a name.', "És un MLP 2D desat per WeightSpace Lab: s'obre tal com és i només li cal un nom.")}</p>}
        {code && <CodeReview code={code} />}
        <div className="sheet-bar">
          {error && <p className="error" role="alert">{error}</p>}
          <button type="button" className="btn" onClick={close}>{t('Cancel', 'Cancel·la')}</button>
          <button className="btn primary" disabled={busy || !name.trim()}>{busy ? t('Saving…', 'Desant…') : code ? t('Save and allow the code', 'Desa i permet el codi') : t('Save the model', 'Desa el model')}</button>
        </div>
      </form>
      : <div className="sheet" onDragOver={e => e.preventDefault()} onDrop={onDrop}>
        {sending ? <Progress sending={sending} reading={t('Reading the model…', 'Llegint el model…')} onStop={stop} /> : <>
          <div className="drop">
            <div><strong>{t('Drop a file or a folder here', 'Deixa anar aquí un fitxer o una carpeta')}</strong>
              <p className="muted small">{t('A .pt, .pth, .safetensors or .zip file, with the .py files of its network if it has any, or a folder with model.toml and the weights.',
                'Un fitxer .pt, .pth, .safetensors o .zip, amb els fitxers .py de la xarxa si en té, o una carpeta amb model.toml i els pesos.')}</p></div>
            <div className="actions">
              <button type="button" className="btn primary" ref={choose} data-first autoFocus onClick={() => file.current!.click()}><FileIcon size={16} aria-hidden />{t('Choose a file', 'Tria un fitxer')}</button>
              <button type="button" className="btn" onClick={() => folder.current!.click()}><Folder size={16} aria-hidden />{t('Choose a folder', 'Tria una carpeta')}</button>
            </div>
            <input ref={file} type="file" multiple accept=".pt,.pth,.safetensors,.zip,.py,.toml" hidden onChange={pick(false)} />
            <input ref={folder} type="file" webkitdirectory="" hidden onChange={pick(true)} />
          </div>
          <p className="muted small">{t('The files stay on this computer. Code in them is shown first, and only runs if you allow it.', "Els fitxers es queden en aquest ordinador. El codi que hi hagi es mostra abans, i només s'executa si ho permets.")}</p>
        </>}
        {error && <p className="error" role="alert">{error}</p>}
      </div>}
    </Sheet>
  )
}

/** Export as a link, or, when the package can carry the data of its evaluation, as a choice: by default without them. */
export function ExportButton({ model, version }: { model: Model; version: Version }) {
  const [open, setOpen] = useState(false)
  const [item, setItem] = useState<EvaluationItem | null>(null)
  const [data, setData] = useState(false)
  const [error, setError] = useState('')
  const url = `/api/models/${encodeURIComponent(model.name)}/versions/${version.id}/export?lang=${lang}`
  const label = <><Download size={16} aria-hidden /><span>{t('Export', 'Exporta')}<span className="export-name"> {version.name}</span></span></>
  const { evaluating } = model
  if (!model.card || !evaluating?.id || evaluating.kind === 'endpoint') return <a className="btn" href={url} download>{label}</a>
  const show = () => {
    setOpen(true); setData(false); setItem(null); setError('')
    call<EvaluationItem[]>('/evaluations').then(all => setItem(all.find(x => x.id === evaluating.id) ?? null), e => setError(e.message))
  }
  return <>
    <button type="button" className="btn" aria-haspopup="dialog" onClick={show}>{label}</button>
    {open && <Sheet title={t(`Export ${version.name}`, `Exporta ${version.name}`)} onClose={() => setOpen(false)}>{close =>
      <div className="sheet">
        <p>{t(`The package carries the model, its card and the evaluation ${quoted(evaluating.name)}.`, `El paquet porta el model, la fitxa i l'avaluació ${quoted(evaluating.name)}.`)}</p>
        {item?.data && <label className="check"><input type="checkbox" checked={data} onChange={e => setData(e.target.checked)} />{t(`Include the data of the evaluation (${item.data})`, `Inclou les dades de l'avaluació (${item.data})`)}</label>}
        {item?.data && <p className="muted small">{t('Without them, whoever imports it needs their own copy of the data.', "Sense les dades, qui l'importi necessitarà la seva pròpia còpia.")}</p>}
        {error && <p className="error" role="alert">{error}</p>}
        <div className="sheet-bar">
          <button type="button" className="btn" onClick={close}>{t('Cancel', 'Cancel·la')}</button>
          <a className="btn primary" data-first href={data ? `${url}&data=1` : url} download onClick={() => setTimeout(close)}><Download size={16} aria-hidden />{t('Download the package', 'Descarrega el paquet')}</a>
        </div>
      </div>}
    </Sheet>}
  </>
}
