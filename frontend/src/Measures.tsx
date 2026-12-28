import { Check, Play, RefreshCw, TriangleAlert, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { call, type Model, type OutputChange, type Split, type Version } from './api'
import { assumed } from './Card'
import { grouped, lang, quoted, t } from './i18n'
import { fmt, reading } from './model'
import { size } from './Settings'

/** What has to do with measuring the versions of a model: what stops it, the job and what the figures are worth. */

/** A measurement in progress. */
export interface Measuring { id: string; progress: number }
/** One that failed or was cancelled. `saved`: it was asked for on saving, so the version is there anyway. */
export interface Unmeasured { error: string; splits: Split[]; saved: string }

const SPLITS: Split[] = ['val', 'test']
/** The splits there is something to measure on. Unknown sizes are taken as both. */
export const wanted = (model: Model) => SPLITS.filter(s => model.evaluating?.sizes?.[s] !== 0)
/** Those a version lacks. Without sizes, only no result at all says that something is missing. */
export const lacking = (model: Model, v: Version) => !model.evaluating?.sizes && v.evaluation.val ? [] : wanted(model).filter(s => !v.evaluation[s])
/** Whether a version can be measured by a job now. The 2D MLP, without a card, is always measured. */
export const measurable = (model: Model) => !!model.card && model.can.measure && !model.evaluating?.error && !model.evaluating?.allow && !model.running?.error

interface NoticesProps { model: Model; onEvaluations: () => void; onCard: () => void; onAllowed: () => void }

/** Why the network cannot be run or evaluated, and what has to be authorised before anything leaves the computer. */
export function Blocked({ model, onEvaluations, onCard, onAllowed }: NoticesProps) {
  const { running, evaluating } = model
  const allow = evaluating?.allow
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const send = async () => {
    setBusy(true); setError('')
    try { await call(`/models/${model.name}/endpoint/allow`, { url: allow!.url }); onAllowed() } catch (e) { setError((e as Error).message) }
    setBusy(false)
  }
  return <>
    {running?.error && <div className="notice bad" role="alert">
      <p><strong>{t('This network cannot be run', 'Aquesta xarxa no es pot executar')}</strong></p>
      <p>{running.error}</p>
      {model.card && <button className="btn" aria-haspopup="dialog" onClick={onCard}>{t('Open the card', 'Obre la fitxa')}</button>}
    </div>}
    {evaluating?.error && <div className="notice bad" role="alert">
      <p><strong>{evaluating.name ? t(`The evaluation ${quoted(evaluating.name)} cannot be used`, `No es pot fer servir l'avaluació ${quoted(evaluating.name)}`)
        : t('The evaluation cannot be used', "No es pot fer servir l'avaluació")}</strong></p>
      <p>{evaluating.error}</p>
      {model.card && <button className="btn" aria-haspopup="dialog" onClick={onEvaluations}>{t('Fix it in Evaluations', 'Arregla-ho a Avaluacions')}</button>}
    </div>}
    {allow && <div className="notice allow">
      <p><strong>{t('Measuring needs your permission', 'Per mesurar cal el teu permís')}</strong></p>
      <p>{t('To measure, the weights of the version or patch ', 'Per mesurar, els pesos de la versió o de la millora ')}({size(allow.bytes).replace(' ', '\u00a0')}){t(' are sent to ', " s'envien a ")}<code>{allow.url}</code>
        {allow.key_env && <>{t(', with the key named ', ', amb la clau anomenada ')}<code>{allow.key_env}</code></>}.</p>
      <p className="muted small">{t('Nothing has been sent. You authorise it once for this model and this address.', "No s'ha enviat res. Ho autoritzes un sol cop per a aquest model i aquesta adreça.")}</p>
      <button className="btn" disabled={busy} onClick={() => void send()}>{t('Allow sending the weights', "Permet enviar els pesos")}</button>
      {error && <p className="error" role="alert">{error}</p>}
    </div>}
  </>
}

/** The figure the user knew of the original weights, and whether the network computed here gives it. */
export function KnownResult({ model, onCard }: { model: Model; onCard?: () => void }) {
  const k = model.known
  if (!k) return null
  const m = model.metrics.find(x => x.id === k.metric)
  // A figure and its unit do not break apart.
  const figure = (v: number) => m ? reading(m, v).replaceAll(' ', '\u00a0') : fmt(v, 4)
  const where = k.split === 'test' ? t('test', 'prova') : t('validation', 'validació')
  const head = <p><strong>{t('Known figure', 'Xifra coneguda')}</strong>: {k.label || k.metric} {figure(k.value)} ({where})</p>
  if (k.measured === null || k.ok === null) return <div className="known">{head}<p className="muted small">{t('Not measured yet with the original weights.', 'Encara no s’ha mesurat amb els pesos originals.')}</p></div>
  return <div className={k.ok ? 'known' : 'known warn-box'}>{head}
    <p className="verdict">{k.ok ? <Check size={16} aria-hidden /> : <TriangleAlert size={16} aria-hidden />}<span>
      {k.ok ? t(`It matches: the original weights give ${figure(k.measured)} here.`, `Coincideix: els pesos originals donen ${figure(k.measured)} aquí.`)
        : t(`It does not match: the original weights give ${figure(k.measured)} here. Something assumed may be wrong, such as an activation or how the data is prepared.`,
          `No coincideix: els pesos originals donen ${figure(k.measured)} aquí. Potser alguna cosa suposada no és certa, com una activació o com es preparen les dades.`)}</span></p>
    {!k.ok && onCard && <button className="link" aria-haspopup="dialog" onClick={onCard}>{t('Review the card', 'Revisa la fitxa')}</button>}
  </div>
}

export function Assumed({ model, onCard }: { model: Model; onCard: () => void }) {
  if (!model.card || !assumed(model.card, model.notes)) return null
  return <p className="note">{t('Some of this network is assumed, so these figures may not be those of your model.', "Part d'aquesta xarxa és suposada: potser aquestes xifres no són les del teu model.")}
    <button className="link" aria-haspopup="dialog" onClick={onCard}>{t('Review the card', 'Revisa la fitxa')}</button></p>
}

interface BoxProps {
  version: Version; job?: Measuring; failed?: Unmeasured
  /** What the version lacks. */
  lacking: Split[]
  onMeasure: (splits: Split[]) => void; onCancel: () => void; all: Split[]
}

/** The button that measures a version, its progress and, if it fails, why and how to try again. */
export function MeasureBox({ version, job, failed, lacking, all, onMeasure, onCancel }: BoxProps) {
  const box = useRef<HTMLDivElement>(null)
  /** The focus was here when the button it was on went away. */
  const held = useRef(false)
  useEffect(() => {
    if (!held.current) return
    if (document.activeElement && document.activeElement !== document.body && !box.current?.contains(document.activeElement)) { held.current = false; return }
    (box.current?.querySelector<HTMLElement>('button:not(:disabled)') ?? box.current)?.focus()
    if (!job) held.current = false
  }, [!job, job?.id])
  const go = (splits: Split[]) => { held.current = true; onMeasure(splits) }
  const measured = !!(version.evaluation.val || version.evaluation.test)
  return (
    <div className="measure" ref={box} tabIndex={-1}>
      {job ? <>
        <p role="status">{t(`Measuring ${version.name}…`, `Mesurant ${version.name}…`)}</p>
        <div><progress value={job.progress} aria-label={t('Measurement progress', 'Progrés de la mesura')} />
          <button className="btn" disabled={!job.id} onClick={() => { held.current = true; onCancel() }}><X size={16} aria-hidden />{t('Cancel', 'Cancel·la')}</button></div>
      </> : failed ? <>
        <p className="error" role="alert">{failed.saved && t(`${failed.saved} is saved. `, `${failed.saved} està desada. `)}{failed.error}</p>
        <button className="btn" onClick={() => go(failed.splits)}><RefreshCw size={16} aria-hidden />{t('Try again', 'Torna-ho a provar')}</button>
      </> : lacking.length ? <>
        <button className="btn" onClick={() => go(lacking)}><Play size={16} aria-hidden />{measured && lacking.length === 1 && lacking[0] === 'test' ? t('Measure the test', 'Mesura la prova') : t('Measure', 'Mesura')}</button>
      </> : <button className="btn" onClick={() => go(all)}><RefreshCw size={16} aria-hidden />{t('Measure again', 'Torna a mesurar')}</button>}
    </div>
  )
}

/** How much a patch moves the output of a network that has nothing to be measured with. In neutral ink: it is not a score. */
export function Change({ change }: { change: OutputChange }) {
  return <div className="change">
    <h3>{t('Output change from the original', "Canvi de la sortida respecte de l'original")}</h3>
    <dl><div><dt>{t('Relative change', 'Canvi relatiu')}</dt><dd>{fmt(change.relative * 100, change.relative < 0.001 ? 4 : 2)} %</dd></div>
      <div><dt>{t('Mean difference', 'Diferència mitjana')}</dt><dd>{change.mean && Math.abs(change.mean) < 0.001 ? change.mean.toExponential(1).replace('.', lang === 'ca' ? ',' : '.') : fmt(change.mean, 4)}</dd></div>
      <div><dt>{t('Largest difference', 'Diferència més gran')}</dt><dd>{fmt(change.max, 4)}</dd></div></dl>
    <p className="muted small">{t(`With ${grouped(change.inputs)} generated inputs, not your data. It says how much the output changes, not whether it is better or worse.`,
      `Amb ${grouped(change.inputs)} entrades generades, no les teves dades. Diu quant canvia la sortida, no si és millor o pitjor.`)}</p>
  </div>
}
