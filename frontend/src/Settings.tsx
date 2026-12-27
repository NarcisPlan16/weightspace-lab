import { ListChecks, Settings as Gear, Trash2, X } from 'lucide-react'
import { useEffect, useRef, useState, type FormEvent } from 'react'
import { call, type Settings } from './api'
import { decimal, grouped, lang, quoted, t } from './i18n'
import Manage from './Manage'

/** Bytes in the unit that suits them. The disks and the limit count in thousands. */
export const size = (n: number) => {
  const [unit, by] = n >= 1e9 ? ['GB', 1e9] : n >= 1e6 ? ['MB', 1e6] : ['KB', 1e3]
  return `${(n / by).toLocaleString(lang, { maximumFractionDigits: n >= 1e6 ? 1 : 0 })} ${unit}`
}
const matrices = (n: number) => t(`${grouped(n)} ${n === 1 ? 'matrix' : 'matrices'}`, `${grouped(n)} ${n === 1 ? 'matriu' : 'matrius'}`)

/** The button of the header and what it opens. It is a dialog so that nothing behind it is lost. */
export default function SettingsButton({ onVersions }: { onVersions: (models: string[]) => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [open, setOpen] = useState(false)
  const [managing, setManaging] = useState(false)
  /** Coming back from the list, the focus goes to the button that opened it. */
  const [back, setBack] = useState(false)
  const name = t('Settings', 'Configuració')
  return <>
    <button type="button" className="icon gear" aria-label={name} title={name} aria-haspopup="dialog" onClick={() => { setOpen(true); setManaging(false); setBack(false); dialog.current!.showModal() }}><Gear size={18} aria-hidden /></button>
    <dialog ref={dialog} className="settings-dialog" aria-labelledby="settings-title" onClose={() => setOpen(false)}>
      <div className="dialog-head"><h2 id="settings-title">{name}</h2>
        <button type="button" className="icon" aria-label={t('Close', 'Tanca')} onClick={() => dialog.current!.close()}><X size={18} aria-hidden /></button></div>
      {open && (managing ? <Manage onBack={() => { setManaging(false); setBack(true) }} onVersions={onVersions} /> : <Storage focus={back} onManage={() => setManaging(true)} />)}
    </dialog>
  </>
}

function Storage({ focus, onManage }: { focus: boolean; onManage: () => void }) {
  const [now, setNow] = useState<Settings | null>(null)
  const [where, setWhere] = useState<Settings['matrices']>('disk')
  const [limit, setLimit] = useState('')
  const [logLimit, setLogLimit] = useState('')
  const [busy, setBusy] = useState(false)
  const [sure, setSure] = useState(false)
  const [said, setSaid] = useState('')
  const [error, setError] = useState('')
  const cancel = useRef<HTMLButtonElement>(null), free = useRef<HTMLButtonElement>(null), status = useRef<HTMLParagraphElement>(null), manage = useRef<HTMLButtonElement>(null)
  const field = (n: number | null) => n === null ? '' : decimal(String(n))
  const show = (s: Settings) => { setNow(s); setWhere(s.matrices); setLimit(field(s.limit_gb)); setLogLimit(field(s.log_limit_gb)) }
  useEffect(() => { call<Settings>('/settings').then(show, e => setError(e.message)) }, [])
  useEffect(() => { if (now && focus) manage.current?.focus() }, [!now])
  useEffect(() => { if (sure && !busy) cancel.current?.focus() }, [sure, busy])
  const act = async (f: () => Promise<string>) => {
    setBusy(true); setError(''); setSaid('')
    try { setSaid(await f()) } catch (e) { setError((e as Error).message) }
    setBusy(false)
  }
  if (!now) return error ? <p className="error" role="alert">{error}</p> : <p className="muted" role="status">{t('Loading…', 'Carregant…')}</p>
  const read = (s: string) => s.trim() ? Number(s.trim().replace(',', '.')) : null
  const bad = (n: number | null) => n !== null && !(n >= 0.001 && n <= 100000)
  const gb = read(limit), logGb = read(logLimit)
  const wrong = bad(gb), logWrong = bad(logGb)
  const over = gb !== null && !wrong && gb !== now.limit_gb && now.drafts.bytes > gb * 1e9 && now.drafts.free_count > 0
  const logOver = logGb !== null && !logWrong && logGb !== now.log_limit_gb && now.log > logGb * 1e9
  const same = where === now.matrices && gb === now.limit_gb && logGb === now.log_limit_gb
  const save = (e: FormEvent) => {
    e.preventDefault()
    if (wrong || logWrong) { setSaid(''); setError(t(`${quoted('Limit')}: enter a number greater than 0, or leave it empty.`, `${quoted('Límit')}: escriu un número més gran que 0, o deixa-ho buit.`)); return }
    setSure(false)
    void act(async () => { show(await call<Settings>('/settings', { matrices: where, limit_gb: gb, log_limit_gb: logGb }, 'PUT')); return t('Settings saved.', 'Configuració desada.') })
  }
  /** An iteration may have added some since the dialog was opened. */
  const ask = () => act(async () => { setNow(await call<Settings>('/settings')); setSure(true); return '' })
  const clear = () => act(async () => {
    const s = await call<Settings & { freed: { count: number; bytes: number } }>('/drafts/free', undefined, 'POST')
    // Only what is stored changes: what is being written in the form stays.
    setNow(s); setSure(false); setTimeout(() => status.current?.focus())
    return t(`${matrices(s.freed.count)} deleted: ${size(s.freed.bytes)} freed.`, `${matrices(s.freed.count)} ${s.freed.count === 1 ? 'esborrada' : 'esborrades'}: ${size(s.freed.bytes)} alliberats.`)
  })
  const option = (id: Settings['matrices'], title: string, text: string) => (
    <label className="choice"><input type="radio" name="where" checked={where === id} onChange={() => { setWhere(id); setSaid('') }} /><span><strong>{title}</strong><span className="muted small">{text}</span></span></label>
  )
  const { drafts } = now
  return (
    <form className="storage" onSubmit={save}>
      <h3>{t('Storage', 'Emmagatzematge')}</h3>
      <p className="muted">{t('Whole matrices proposed by an LLM wait apart until you save them in a version. Those in saved versions are never deleted on their own.',
        "Les matrius senceres que proposa un LLM esperen a part fins que les deses en una versió. Les de les versions desades no s'esborren mai soles.")}</p>
      <fieldset disabled={busy}>
        <legend>{t('Unsaved matrices', 'Matrius sense desar')}</legend>
        {option('disk', t('Keep them on disk', "Guarda-les al disc"), t('They are still there if the application stops.', "Continuen allà si s'atura l'aplicació."))}
        {option('memory', t('Only in memory', 'Només a la memòria'), t('They take no disk space, but are lost when the application stops. The text of each request and reply is still written to the log.',
          "No ocupen disc, però es perden quan s'atura l'aplicació. El text de cada petició i resposta es continua escrivint al registre."))}
        <label className="limit">{t('Limit', 'Límit')}<span className="unit"><input inputMode="decimal" value={limit} placeholder={t('No limit', 'Sense límit')} aria-invalid={wrong} aria-describedby="limit-hint" onChange={e => { setLimit(e.target.value); setError(''); setSaid('') }} />GB</span></label>
        <p id="limit-hint" className="muted small">{t('Above it, those not used for longest are deleted. The ones in your current drafts and the best of each iteration are kept. An empty field is no limit.',
          "Per sobre, s'esborren les que fa més temps que no es fan servir. Es conserven les dels esborranys actuals i la millor de cada iteració. Un camp buit vol dir sense límit.")}</p>
        {over && <p className="warn">{t(`They take ${size(drafts.bytes)} now: saving will delete some.`, `Ara ocupen ${size(drafts.bytes)}: en desar se n'esborraran.`)}</p>}
        {where === 'memory' && now.matrices === 'disk' && drafts.count > 0 && <p className="muted small">{t('Those already on disk stay there until they are deleted.', "Les que ja són al disc hi continuen fins que s'esborrin.")}</p>}
      </fieldset>
      <fieldset disabled={busy}>
        <legend>{t('Log of requests and replies', 'Registre de peticions i respostes')}</legend>
        <label className="limit">{t('Limit of the log', 'Límit del registre')}<span className="unit"><input inputMode="decimal" value={logLimit} placeholder={t('No limit', 'Sense límit')} aria-invalid={logWrong} aria-describedby="log-hint" onChange={e => { setLogLimit(e.target.value); setError(''); setSaid('') }} />GB</span></label>
        <p id="log-hint" className="muted small">{t('Above it, the oldest are deleted. Saved versions keep their own copy. An empty field is no limit.', "Per sobre, s'esborren les entrades més antigues. Les versions desades en conserven la seva còpia. Un camp buit vol dir sense límit.")}</p>
        {logOver && <p className="warn">{t(`It takes ${size(now.log)} now: saving will delete the oldest.`, `Ara ocupa ${size(now.log)}: en desar s'esborraran les entrades més antigues.`)}</p>}
      </fieldset>
      <div className="actions"><button className="btn primary" disabled={busy || same}>{t('Save', 'Desa')}</button></div>
      <h3>{t('Space used', 'Espai ocupat')}</h3>
      <dl className="used">
        <div><dt>{t('Unsaved matrices', 'Matrius sense desar')}</dt><dd>{size(drafts.bytes)} <span className="muted small">{matrices(drafts.count)}{drafts.memory > 0 && t(`, ${size(drafts.memory)} in memory`, `, ${size(drafts.memory)} a la memòria`)}</span></dd></div>
        <div><dt>{t('Matrices of saved versions', 'Matrius de versions desades')}</dt><dd>{size(now.saved)}</dd></div>
        <div><dt>{t('Log of requests and replies', 'Registre de peticions i respostes')}</dt><dd>{size(now.log)}</dd></div>
      </dl>
      <div className="actions"><button ref={manage} type="button" className="btn" disabled={busy} onClick={onManage}><ListChecks size={16} aria-hidden />{t('Manage what is stored', 'Gestiona el que hi ha desat')}</button></div>
      {sure ? <div className="sure" role="group" aria-label={t('Confirm', 'Confirma')}>
        <p>{t(`${matrices(drafts.free_count)} (${size(drafts.free_bytes)}) will be deleted. The rounds that used them cannot be restored. This cannot be undone.`,
          `S'${drafts.free_count === 1 ? 'esborrarà' : 'esborraran'} ${matrices(drafts.free_count)} (${size(drafts.free_bytes)}). Les rondes que les feien servir no es podran recuperar. No es pot desfer.`)}</p>
        <div className="actions"><button type="button" className="btn" disabled={busy} onClick={() => void clear()}><Trash2 size={16} aria-hidden />{t('Delete them', 'Esborra-les')}</button>
          <button ref={cancel} type="button" className="btn" disabled={busy} onClick={() => { setSure(false); setTimeout(() => free.current?.focus()) }}>{t('Cancel', 'Cancel·la')}</button></div>
      </div> : null}
      <div className="actions" hidden={sure}><button ref={free} type="button" className="btn" disabled={busy || !drafts.free_count} onClick={() => void ask()}><Trash2 size={16} aria-hidden />{t('Free up space', 'Allibera espai')}{drafts.free_count > 0 && ` (${size(drafts.free_bytes)})`}</button></div>
      {!drafts.free_count && !said && <p className="muted small">{t('There is nothing to delete.', "No hi ha res per esborrar.")}</p>}
      <p className="error" role="alert">{error}</p>
      <p ref={status} role="status" tabIndex={-1} className="muted">{said}</p>
    </form>
  )
}
