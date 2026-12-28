import { File as FileIcon, Folder, Square } from 'lucide-react'
import { useEffect, useRef, useState, type DragEvent } from 'react'
import { call, upload, type Card, type Inspection } from './api'
import { CardForm, Sheet } from './Card'
import { lang, quoted, t } from './i18n'
import { size } from './Settings'

const WEIGHTS = /\.(pt|pth|safetensors)$/i
const listed = (names: string[]) => new Intl.ListFormat(lang).format(names)

/** What is sent of what was chosen. From a folder, only the card and the weights: it may hold much else. */
function relevant(files: File[], folder: boolean): File[] {
  const found = files.filter(f => f.name === 'model.toml' || WEIGHTS.test(f.name) || !folder && /\.zip$/i.test(f.name))
  if (!folder && found.length < files.length) throw new Error(t(`${quoted(files.find(f => !found.includes(f))!.name)} cannot be imported. Choose a .pt, .pth, .safetensors or .zip file, or a folder.`,
    `${quoted(files.find(f => !found.includes(f))!.name)} no es pot importar. Tria un fitxer .pt, .pth, .safetensors o .zip, o una carpeta.`))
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

/** Choosing the files of a model, sending them and reviewing what was recognised before saving it. */
export default function ImportDialog({ onClose, onImported }: { onClose: () => void; onImported: (name: string) => void }) {
  const [sending, setSending] = useState<Sending | null>(null)
  const [got, setGot] = useState<Inspection | null>(null)
  const [name, setName] = useState('')
  const [card, setCard] = useState<Card | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const file = useRef<HTMLInputElement>(null), folder = useRef<HTMLInputElement>(null), field = useRef<HTMLInputElement>(null), choose = useRef<HTMLButtonElement>(null)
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
  useEffect(() => { if (got) field.current?.focus() }, [got])

  const send = async (chosen: File[], isFolder: boolean) => {
    drop()
    setError('')
    if (!chosen.length) return
    const mine: NonNullable<typeof current.current> = { id: null, stop: new AbortController() }
    try {
      const files = relevant(chosen, isFolder)
      const total = files.reduce((sum, f) => sum + f.size, 0)
      current.current = mine
      setSending({ sent: 0, total })
      const { id } = await call<{ id: string }>('/imports', undefined, 'POST')
      mine.id = id
      // Left while it was being created.
      if (current.current !== mine) { current.current = mine; return drop() }
      let done = 0
      for (const f of files) {
        await upload(`/imports/${id}/files/${encodeURIComponent(f.name)}`, f, mine.stop.signal, sent => setSending({ sent: done + sent, total }))
        done += f.size
        setSending({ sent: done, total })
      }
      const r = await call<Inspection>(`/imports/${id}/inspect`, undefined, 'POST')
      if (current.current !== mine) return
      setGot(r); setCard(r.card); setName(r.exists ? r.free_name : r.name); setSending(null)
    } catch (e) {
      if (current.current && current.current !== mine) return
      if (current.current) drop()
      setSending(null)
      if ((e as Error).name !== 'AbortError') setError((e as Error).message)
    }
  }
  const stop = () => { drop(); setSending(null); setTimeout(() => choose.current?.focus()) }
  const onDrop = (e: DragEvent) => { e.preventDefault(); if (!sending && !got) void dropped(e.dataTransfer).then(d => send(d.files, d.folder), x => setError(x.message)) }
  const save = async (close: () => void) => {
    setBusy(true); setError('')
    try {
      const r = await call<{ name: string }>(`/imports/${current.current!.id}`, { name: name.trim(), card })
      current.current = null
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
    <Sheet title={t('Import a model', 'Importa un model')} onClose={() => { drop(); onClose() }}>{close =>
      got ? <form className="sheet" onSubmit={e => { e.preventDefault(); void save(close) }}>
        <p className="muted">{t('Nothing has been saved yet.', 'Encara no s’ha desat res.')} {listed(got.files)} ({size(got.bytes)})</p>
        <label className="stacked">{t('Name', 'Nom')}
          <input ref={field} required maxLength={80} value={name} aria-describedby={got.exists ? 'taken' : undefined} onChange={e => { setName(e.target.value); setError('') }} /></label>
        {got.exists && <p className="note" id="taken">{t(`There is already a model called ${quoted(got.name)}, so another name is proposed.`, `Ja hi ha un model que es diu ${quoted(got.name)}: es proposa un altre nom.`)}</p>}
        {card ? <CardForm card={card} onChange={c => { setCard(c); setError('') }} structure={got.structure} notes={got.notes} />
          : <p>{t('It is a 2D MLP saved by WeightSpace Lab: it opens as it is, and only needs a name.', "És un MLP 2D desat per WeightSpace Lab: s'obre tal com és i només li cal un nom.")}</p>}
        <div className="sheet-bar">
          {error && <p className="error" role="alert">{error}</p>}
          <button type="button" className="btn" onClick={close}>{t('Cancel', 'Cancel·la')}</button>
          <button className="btn primary" disabled={busy || !name.trim()}>{busy ? t('Saving…', 'Desant…') : t('Save the model', 'Desa el model')}</button>
        </div>
      </form>
      : <div className="sheet" onDragOver={e => e.preventDefault()} onDrop={onDrop}>
        {sending ? <div className="sending">
          <p role="status">{sending.sent < sending.total ? t('Sending the files…', 'Enviant els fitxers…') : t('Reading the model…', 'Llegint el model…')}</p>
          <progress max={sending.total || 1} value={sending.sent < sending.total ? sending.sent : undefined} aria-label={t('Upload progress', "Progrés de l'enviament")} />
          <p className="muted small">{t(`${size(sending.sent)} of ${size(sending.total)}`, `${size(sending.sent)} de ${size(sending.total)}`)}</p>
          <button type="button" className="btn" autoFocus onClick={stop}><Square size={14} aria-hidden />{t('Cancel', 'Cancel·la')}</button>
        </div> : <>
          <div className="drop">
            <div><strong>{t('Drop a file or a folder here', 'Deixa anar aquí un fitxer o una carpeta')}</strong>
              <p className="muted small">{t('A .pt, .pth, .safetensors or .zip file, or a folder with model.toml and the weights.', 'Un fitxer .pt, .pth, .safetensors o .zip, o una carpeta amb model.toml i els pesos.')}</p></div>
            <div className="actions">
              <button type="button" className="btn primary" ref={choose} data-first autoFocus onClick={() => file.current!.click()}><FileIcon size={16} aria-hidden />{t('Choose a file', 'Tria un fitxer')}</button>
              <button type="button" className="btn" onClick={() => folder.current!.click()}><Folder size={16} aria-hidden />{t('Choose a folder', 'Tria una carpeta')}</button>
            </div>
            <input ref={file} type="file" accept=".pt,.pth,.safetensors,.zip" hidden onChange={pick(false)} />
            <input ref={folder} type="file" webkitdirectory="" hidden onChange={pick(true)} />
          </div>
          <p className="muted small">{t('The files stay on this computer. An imported network can be read, changed and exported, but it is not run or measured yet.', "Els fitxers es queden en aquest ordinador. Una xarxa importada es pot llegir, canviar i exportar, però encara no s'executa ni es mesura.")}</p>
        </>}
        {error && <p className="error" role="alert">{error}</p>}
      </div>}
    </Sheet>
  )
}
