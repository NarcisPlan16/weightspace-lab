import { Square, TriangleAlert } from 'lucide-react'
import { useState } from 'react'
import { call, type Run } from './api'
import { amount, clock, sign, usd } from './model'
import { Provenance } from './Provenance'

export default function RunPanel({ run, here }: { run: Run; here: boolean }) {
  const [error, setError] = useState('')
  const live = run.status === 'running', { limits, tokens } = run
  const invalid = run.rounds.filter(r => r.error)
  const design = run.mode === 'architecture'
  const of = (now: string, max: string | null) => max ? `${now} de ${max}` : now
  return (
    <section className="run" aria-label={`Iteració automàtica ${design ? "d'arquitectures" : 'de pesos'}`}>
      <div className="run-head">
        <h3>{live ? `Iterant, ronda ${Math.min(run.total + 1, limits.rounds ?? Infinity)}` : 'Iteració acabada'}</h3>
        {live && <button className="btn" onClick={() => void call(`/runs/${run.id}/stop`, undefined, 'POST').catch(e => setError(e.message))}><Square size={14} aria-hidden />Atura</button>}
      </div>
      <p role="status">{live ? (here ? 'Pots mirar les rondes mentre arriben.' : "Treballa sobre una altra versió. Aquí no podràs demanar res a l'LLM fins que acabi.") : run.message}</p>
      <dl className="stats">
        {run.criteria.map(c => <div key={c.id}><dt>{c.label}</dt><dd>{amount(c, c.value)} <small>{sign(c)} {amount(c, c.target)}, {c.ok ? 'es compleix' : 'no es compleix'}</small></dd></div>)}
      </dl>
      <dl className="stats">
        <div><dt>Rondes</dt><dd>{of(String(run.total), limits.rounds === null ? null : String(limits.rounds))}</dd></div>
        <div><dt>Temps</dt><dd>{of(clock(run.elapsed), limits.seconds ? clock(limits.seconds) : null)}</dd></div>
        <div><dt>Cost estimat</dt><dd>{run.cost === null ? 'Sense dades' : of(usd(run.cost), limits.usd ? usd(limits.usd) : null)}</dd></div>
        <div><dt>Tokens</dt><dd>{(tokens.input + tokens.output).toLocaleString('ca')}</dd></div>
      </dl>
      {run.warning && <p className="warn" role="status"><TriangleAlert size={16} aria-hidden />{run.warning}</p>}
      {!live && <p>{run.best === null ? design ? 'Cap ronda no ha millorat la referència, i la proposta no ha canviat.' : 'Cap ronda no ha millorat el punt de partida, i la millora no ha canviat.' : `La millor és la ronda ${run.best} d'aquesta iteració.`}
        {run.best !== null && " Els criteris es mesuren amb els punts que l'LLM ha vist. El resultat que compta és el de la prova, que es calcula en desar."}</p>}
      {run.reason === 'stopped' && <p className="note">Si hi havia una petició en curs, la resposta es descarta, però el proveïdor la pot cobrar i no surt al cost.</p>}
      {invalid.length > 0 && <ul className="note">{invalid.map(r => <li key={r.n}>Ronda {r.n}: {r.error}</li>)}</ul>}
      {error && <p className="error" role="alert">{error}</p>}
      {run.rounds.length > 0 && <details><summary>Peticions enviades</summary>{run.rounds.map(r => <Provenance key={r.n} p={r.proposal} title={`Ronda ${r.n}`} />)}</details>}
    </section>
  )
}
