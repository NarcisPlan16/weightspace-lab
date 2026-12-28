import { ListChecks, TriangleAlert } from 'lucide-react'
import { useRef, useState } from 'react'
import type { Model, Other, OutputChange, Parts, Split, Version } from './api'
import { lang, t } from './i18n'
import { de, keyOf } from './model'
import { Assumed, Blocked, Change, DeleteOutside, KnownResult, lacking, measurable, MeasureBox, OutsideDialog, wanted, type Measuring, type Unmeasured } from './Measures'
import { marginNote, partsText } from './Steps'
import { Panel } from './views'

interface Props {
  model: Model; title: string; version: Version
  /** The results of the version or, if `draft`, of the evaluated patch. */
  now: Version['evaluation']; draft: boolean
  /** The version it is compared with. */
  ref_: Version | null
  options: Version[]; choice: string; auto: string | null; onChoice: (id: string) => void; stale: boolean; pending: boolean; parts?: Parts
  job?: Measuring; failed?: Unmeasured; onMeasure: (splits: Split[]) => void; onCancel: () => void
  /** Of a patch that can be run but not measured. */
  change?: OutputChange; canCompare: boolean; comparing: boolean; onCompare: () => void
  onEvaluations: () => void; onCard: () => void
  /** Reads the model again, after something of it changed here. */
  onRefresh: () => Promise<unknown>
}

const day = (created: string) => Date.parse(created) ? new Date(created).toLocaleDateString(lang, { dateStyle: 'medium' }) : ''
/** Earlier results that were saved with a version have no name. */
const otherName = (o: Other) => [o.kind === 'outside' ? t(`Outside: ${o.name}`, `De fora: ${o.name}`) : o.name ? t(`Earlier: ${o.name}`, `Anterior: ${o.name}`) : t('Earlier', 'Anterior'), day(o.created)].filter(Boolean).join(' · ')

export default function Evaluation(p: Props) {
  const { model, title, version, ref_, options, choice, auto, onChoice, stale, pending, parts, draft, job } = p
  const [picked, setPicked] = useState({ of: '', key: '' })
  const [adding, setAdding] = useState(false)
  const add = useRef<HTMLButtonElement>(null)
  const others = draft ? [] : version.others ?? []
  const other = picked.of === version.id ? others.find(o => o.key === picked.key) : undefined
  const now = other ? other.evaluation : p.now
  const has = !!(now.val || now.test)
  // Only results measured the same way are compared.
  const theirs = !ref_ ? undefined : !other || other.key === model.evaluating?.key ? ref_.evaluation : ref_.others?.find(o => o.key === other.key)?.evaluation
  const same = theirs && (['val', 'test'] as Split[]).some(s => theirs[s] && now[s]) && (['val', 'test'] as Split[]).every(s => !keyOf(theirs[s]) || !keyOf(now[s]) || keyOf(theirs[s]) === keyOf(now[s]))
  const compared = ref_ && same ? { name: ref_.name, evaluation: theirs } : null
  const missing = (s: Split) => draft ? t('on saving', 'en desar') : model.evaluating?.sizes?.[s] === 0 ? t('no data', 'sense dades') : t('not measured', 'sense mesurar')
  const chosen = !!model.evaluating?.id
  const can = measurable(model)
  return (
    <aside className="evaluation" aria-label={t('Evaluation', 'Avaluació')}>
      <div className="eval-head">
        <h2>{t(`Evaluation of ${title}`, `Avaluació ${de(title)}`)}</h2>
        {model.card && chosen && <div className="eval-with"><span className="muted small">{model.evaluating!.name}</span>
          <button className="btn" aria-haspopup="dialog" onClick={p.onEvaluations}><ListChecks size={16} aria-hidden />{t('Evaluations', 'Avaluacions')}</button></div>}
        {others.length > 0 && <label>{t('Measured with', 'Mesurat amb')}
          <select value={other?.key ?? ''} onChange={e => setPicked({ of: version.id, key: e.target.value })}>
            <option value="">{model.evaluating?.name ? t(`Now: ${model.evaluating.name}`, `Ara: ${model.evaluating.name}`) : t('What is used now', 'El que es fa servir ara')}</option>
            {others.map(o => <option key={o.key} value={o.key}>{otherName(o)}</option>)}
          </select></label>}
        {other?.kind === 'outside' && <DeleteOutside key={other.key} model={model} version={version} other={other}
          onDeleted={async () => { await p.onRefresh(); setPicked({ of: '', key: '' }); add.current?.focus() }} />}
        {options.length > 0 && <label>{t('Compare with', 'Compara amb')}
          <select value={choice} onChange={e => onChoice(e.target.value)}>
            <option value="auto">{auto ? `${t('Starting version', 'Versió de partida')} (${auto})` : t('No version', 'Cap versió')}</option>
            {options.map(v => <option key={v.id} value={v.id}>{v.name}</option>)}
          </select></label>}
      </div>
      {!other && model.known?.ok === false && <KnownResult model={model} onCard={p.onCard} />}
      <Blocked model={model} onEvaluations={p.onEvaluations} onCard={p.onCard} onAllowed={() => void p.onRefresh()} />
      {!has && !(model.can.measure && draft) && <p><strong>{t('Not measured', 'Sense mesurar')}</strong></p>}
      {!model.can.measure && !model.running?.error && !chosen && <>
        <p className="note">{t('No evaluation is chosen, so nothing says what this network should give. Versions are saved and compared by their weights.',
          'No hi ha cap avaluació triada: res no diu què hauria de donar aquesta xarxa. Les versions es desen i es comparen pels pesos.')}</p>
        {model.card && <button className="btn choose" aria-haspopup="dialog" onClick={p.onEvaluations}><ListChecks size={16} aria-hidden />{t('Choose an evaluation', 'Tria una avaluació')}</button>}
        {p.change ? <Change change={p.change} /> : p.canCompare && <button className="btn choose" disabled={p.comparing} onClick={p.onCompare}>
          {p.comparing ? t('Running the network…', 'Executant la xarxa…') : t('See how much the output changes', 'Mira quant canvia la sortida')}</button>}
      </>}
      {stale && <p className="warn" role="status"><TriangleAlert size={16} aria-hidden />{t('Outdated result: the patch has changed since this evaluation.', "Resultat desfasat: la millora ha canviat des d'aquesta avaluació.")}</p>}
      {pending && has && <p className="note">{t(`The patch has not been evaluated yet. This result is for ${title}.`, `La millora encara no s'ha avaluat. Aquest resultat és ${de(title)}.`)}</p>}
      {parts && <div className="parts"><p>{partsText(parts, model)}</p><p className="muted small">{marginNote(model)}</p></div>}
      {(can || job) && !draft && !other && <MeasureBox key={version.id} version={version} job={job} failed={p.failed} lacking={lacking(model, version)} all={wanted(model)} onMeasure={p.onMeasure} onCancel={p.onCancel} />}
      {has && ref_ && !compared && <p className="note">{t(`There is no result of ${ref_.name} measured in the same way, so there is no difference.`,
        `No hi ha cap resultat ${de(ref_.name)} mesurat de la mateixa manera, i per això no hi ha diferència.`)}</p>}
      {has && <Panel model={other?.metrics.length ? { ...model, metrics: other.metrics } : model} now={now} ref_={compared} missing={missing} />}
      {has && !other && <Assumed model={model} onCard={p.onCard} />}
      {!other && model.known?.ok !== false && <KnownResult model={model} onCard={p.onCard} />}
      {model.card && !draft && <button className="link add-outside" ref={add} aria-haspopup="dialog" onClick={() => setAdding(true)}>{t('Add results measured outside', 'Afegeix resultats mesurats fora')}</button>}
      {adding && <OutsideDialog model={model} version={version} onClose={() => setAdding(false)} onAdded={async (name, v) => {
        await p.onRefresh()
        setPicked({ of: v.id, key: v.others?.find(o => o.kind === 'outside' && o.name === name)?.key ?? '' })
      }} />}
    </aside>
  )
}
