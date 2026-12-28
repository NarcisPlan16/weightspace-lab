import { Square, TriangleAlert } from 'lucide-react'
import { useState } from 'react'
import { call, type Model, type Run } from './api'
import { grouped, t } from './i18n'
import { amount, clock, keyOf, sign, usd } from './model'
import { Provenance } from './Provenance'
import { marginNote, partsText, Steps } from './Steps'
import { noun } from './views'

export default function RunPanel({ model, run, here }: { model: Model; run: Run; here: boolean }) {
  const [error, setError] = useState('')
  const live = run.status === 'running', { limits, tokens } = run
  const invalid = run.rounds.filter(r => r.error)
  /** Its figures are of a network or an evaluation that is not the one in use. */
  const outdated = !!model.evaluating?.key && run.rounds.some(r => r.val?.measured_with && keyOf(r.val) !== model.evaluating!.key)
  const of = (now: string, max: string | null) => max ? `${now} ${t('of', 'de')} ${max}` : now
  const met = (ok: boolean) => ok ? t('met', 'es compleix') : t('not met', 'no es compleix')
  return (
    <section className="run" aria-label={t('Automatic weight iteration', 'Iteració automàtica de pesos')}>
      <div className="run-head">
        <h3>{live ? `${t('Iterating, round', 'Iterant, ronda')} ${Math.min(run.total + 1, limits.rounds ?? Infinity)}` : t('Iteration finished', 'Iteració acabada')}</h3>
        {live && <button className="btn" onClick={() => void call(`/runs/${run.id}/stop`, undefined, 'POST').catch(e => setError(e.message))}><Square size={14} aria-hidden />{t('Stop', 'Atura')}</button>}
      </div>
      <p role="status">{live ? (here ? t('You can look at the rounds as they arrive.', 'Pots mirar les rondes mentre arriben.')
        : t('It is working on another version. You cannot ask the LLM anything here until it finishes.', "Treballa sobre una altra versió. Aquí no podràs demanar res a l'LLM fins que acabi.")) : run.message}</p>
      <dl className="stats">
        {run.criteria.map(c => <div key={c.id}><dt>{c.label}</dt><dd>{amount(c, c.value)} <small>{sign(c)} {amount(c, c.target)}, {met(c.ok)}</small></dd></div>)}
      </dl>
      <dl className="stats">
        <div><dt>{t('Rounds', 'Rondes')}</dt><dd>{of(String(run.total), limits.rounds === null ? null : String(limits.rounds))}</dd></div>
        <div><dt>{t('Time', 'Temps')}</dt><dd>{of(clock(run.elapsed), limits.seconds ? clock(limits.seconds) : null)}</dd></div>
        <div><dt>{t('Estimated cost', 'Cost estimat')}</dt><dd>{run.cost === null ? t('No data', 'Sense dades') : of(usd(run.cost), limits.usd ? usd(limits.usd) : null)}</dd></div>
        <div><dt>Tokens</dt><dd>{grouped(tokens.input + tokens.output)}</dd></div>
      </dl>
      {run.tools && live && <Steps steps={run.steps ?? []} budget={run.tools} />}
      {run.tools && run.rounds.some(r => r.parts) && <>
        <ul className="note">{run.rounds.map(r => r.parts && <li key={r.n}>{t('Round', 'Ronda')} {r.n}: {partsText(r.parts, model)}</li>)}</ul>
        <p className="muted small">{marginNote(model)}</p>
      </>}
      {run.warning && <p className="warn" role="status"><TriangleAlert size={16} aria-hidden />{run.warning}</p>}
      {!live && outdated && <p className="warn" role="status"><TriangleAlert size={16} aria-hidden />{t('These figures were measured with the network or the evaluation as it was before. Evaluate the patch again to have the present ones.',
        "Aquestes xifres es van mesurar amb la xarxa o l'avaluació d'abans. Torna a avaluar la millora per tenir les d'ara.")}</p>}
      {!live && <p>{run.best === null
        ? t('No round improved on the starting point, and the patch has not changed.', 'Cap ronda no ha millorat el punt de partida, i la millora no ha canviat.')
        : t(`The best is round ${run.best} of this iteration.`, `La millor és la ronda ${run.best} d'aquesta iteració.`)}
        {run.best !== null && run.tools && model.can.halves && t(' The criteria are measured on the confirmation half, which the LLM has not seen. The result that counts is the test one, computed on saving.',
          " Els criteris es mesuren amb la meitat de confirmació, que l'LLM no ha vist. El resultat que compta és el de la prova, que es calcula en desar.")}
        {run.best !== null && !run.tools && model.card && model.can.halves && t(' The criteria are measured on all of validation, whose figures the LLM has seen.', " Els criteris es mesuren amb tota la validació, i l'LLM n'ha vist les xifres.")}
        {run.best !== null && !(model.card && model.can.halves) && !(run.tools && model.can.halves) && ` ${model.can.examples ? t(`The criteria are measured on ${noun(model).many} the LLM has seen.`, `Els criteris es mesuren amb els ${noun(model).molts} que l'LLM ha vist.`)
          : t('The criteria are measured on data the LLM has seen.', "Els criteris es mesuren amb dades que l'LLM ha vist.")}`}
        {run.best !== null && !(run.tools && model.can.halves) && ` ${t('The result that counts is the test one, computed on saving.', 'El resultat que compta és el de la prova, que es calcula en desar.')}`}</p>}
      {run.reason === 'stopped' && <p className="note">{t('If a request was in progress, its reply is discarded, but the provider may bill it and it is not in the cost.', 'Si hi havia una petició en curs, la resposta es descarta, però el proveïdor la pot cobrar i no surt al cost.')}</p>}
      {invalid.length > 0 && <ul className="note">{invalid.map(r => <li key={r.n}>{t('Round', 'Ronda')} {r.n}: {r.error}</li>)}</ul>}
      {error && <p className="error" role="alert">{error}</p>}
      {run.rounds.length > 0 && <details><summary>{t('Requests sent', 'Peticions enviades')}</summary>{run.rounds.map(r => <Provenance key={r.n} p={r.proposal} title={`${t('Round', 'Ronda')} ${r.n}`} />)}</details>}
    </section>
  )
}
