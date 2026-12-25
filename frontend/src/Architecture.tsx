import type { ArchLayer, Measured, Model, Origin, Version } from './api'
import { grouped, t as tr } from './i18n'
import { align, layerText, lossText, parseSettings, range, recipeKey, shape, sigOf, verdictName, verdictText, type ArchDraft, type ArchRound, type ArchSettings } from './arch'
import { fmt, plural } from './model'
import { Provenance } from './Provenance'

interface Props { model: Model; version: Version; draft: ArchDraft; settings: ArchSettings; onRecover: (r: ArchRound) => void }

export default function Architecture({ model, version, draft, settings, onRecover }: Props) {
  const { proposal: p, trained: t, reference } = draft
  const recipe = parseSettings(settings)
  const key = t ? recipeKey(t.recipe) : typeof recipe === 'string' ? '' : recipeKey(recipe.recipe)
  const val = version.evaluation.val
  return <>
    <Rounds draft={draft} recipe={key} onRecover={onRecover} />
    {!p ? <div className="empty"><h3>{tr('There is no proposal yet', 'Encara no hi ha cap proposta')}</h3><p>{tr('When the LLM proposes an architecture, you will see here what changes and you can train it.', "Quan l'LLM proposi una arquitectura, veuràs aquí què canvia i la podràs entrenar.")}</p></div> : <>
      <section>
        <h3>{tr('Proposed architecture', 'Arquitectura proposada')}: {shape(p.layers)}</h3>
        <p className="muted">{tr(`${plural(p.params, 'parameter', 'parameters')}. In the table, “Before” is ${shape(draft.from)}.`, `${plural(p.params, 'paràmetre', 'paràmetres')}. A la taula, «Abans» és ${shape(draft.from)}.`)}</p>
        <Diff from={draft.from} to={p.layers} />
      </section>
      {t && reference && <section>
        <h3>{tr('Result', 'Resultat')}</h3>
        <p className="verdict" role="status"><strong>{verdictText(t, reference)}</strong></p>
        <div className="scroll"><table className="changes results">
          <thead><tr><th scope="col">{tr('Network', 'Xarxa')}</th><th scope="col" className="num">{tr('Correct on validation', 'Encerts de validació')}</th><th scope="col" className="num">{tr('Loss', 'Pèrdua')}</th><th scope="col" className="num">{tr('Parameters', 'Paràmetres')}</th></tr></thead>
          <tbody>
            <tr><th scope="row">{tr('Proposal', 'Proposta')}<small>{shape(t.layers)}</small></th><td className="num">{range(t)} {tr('of', 'de')} {t.val.total}</td><td className="num">{lossText(t.loss)}</td><td className="num">{grouped(t.params)}</td></tr>
            <tr><th scope="row">{tr('Reference, trained the same way', 'Referència, entrenada igual')}<small>{draft.against.label}, {shape(reference.layers)}</small></th><td className="num">{range(reference)} {tr('of', 'de')} {reference.val.total}</td><td className="num">{lossText(reference.loss)}</td><td className="num">{grouped(reference.params)}</td></tr>
            <tr><th scope="row">{version.name}, {tr('as it is', 'tal com és')}<small>{model.name}, {shape(model.layers)}</small></th><td className="num">{val.correct} {tr('of', 'de')} {val.total}</td><td className="num">{lossText(val.loss)}</td><td className="num">{grouped(model.structure.params)}</td></tr>
          </tbody>
        </table></div>
        {t.verdict && <p><span className="good">{tr(plural(t.verdict.fixed, 'point fixed', 'points fixed'), plural(t.verdict.fixed, 'punt arreglat', 'punts arreglats'))}</span> {tr('and', 'i')} <span className="bad">{tr(plural(t.verdict.broken, 'point broken', 'points broken'), plural(t.verdict.broken, 'punt espatllat', 'punts espatllats'))}</span> {tr('compared with the reference', 'respecte de la referència')} (p = {fmt(t.verdict.p, 3)}).</p>}
        <p className="muted small">{tr(`The range covers ${plural(t.runs.length, 'seed', 'seeds')}. Loss, points and boundary are the median seed's. The weights were kept at step ${grouped(t.runs[t.median].step)}. The LLM sees validation: the result that counts is the test one, measured on saving.`,
          `El rang és de ${plural(t.runs.length, 'llavor', 'llavors')}. La pèrdua, els punts i la frontera són de la llavor mediana. Els pesos es van quedar al pas ${grouped(t.runs[t.median].step)}. La validació la veu l'LLM: el resultat que compta és el de la prova, que es mesura en desar.`)}</p>
        {version.changes.length > 0 && <p className="note">{tr(`The weight changes of ${version.name} do not carry over to the new model, because it is trained from scratch.`, `Els canvis de pesos de ${version.name} no passen al model nou, perquè s'entrena des de zero.`)}</p>}
      </section>}
    </>}
  </>
}

function Diff({ from, to }: { from: ArchLayer[]; to: ArchLayer[] }) {
  const rows = align(from, to)
  const cell = (l: ArchLayer | null) => l ? layerText(l) : tr('None', 'Cap')
  if (!rows.length) return <p>{tr('No hidden layers, before or now.', 'Sense capes ocultes, ni abans ni ara.')}</p>
  return (
    <div className="scroll"><table className="changes">
      <thead><tr><th scope="col">{tr('Layer', 'Capa')}</th><th scope="col">{tr('Before', 'Abans')}</th><th scope="col">{tr('Proposal', 'Proposta')}</th><th scope="col">{tr('Change', 'Canvi')}</th></tr></thead>
      <tbody>{rows.map((r, i) => (
        <tr key={i}>
          <td>{i + 1}</td><td>{cell(r.before)}</td>
          <td className={r.same ? undefined : 'after'}>{cell(r.after)}</td>
          <td>{r.text}{r.after?.reason && <p className="reason">{r.after.reason}</p>}</td>
        </tr>
      ))}</tbody>
    </table></div>
  )
}

function Rounds({ draft, recipe, onRecover }: { draft: ArchDraft; recipe: string; onRecover: (r: ArchRound) => void }) {
  const { rounds, proposal, trained } = draft
  if (!rounds.length) return null
  const ref = sigOf(draft.against.layers)
  return (
    <section>
      <h3>{tr('Trained rounds', 'Rondes entrenades')}</h3>
      <div className="scroll"><table className="changes rounds">
        <thead><tr><th scope="col">{tr('Round', 'Ronda')}</th><th scope="col">{tr('Architecture', 'Arquitectura')}</th><th scope="col" className="num">{tr('Correct', 'Encerts')}</th><th scope="col" className="num">{tr('Loss', 'Pèrdua')}</th><th scope="col" className="num">{tr('Parameters', 'Paràmetres')}</th><th scope="col">{tr('Result', 'Resultat')}</th><th scope="col"><span className="sr">{tr('Actions', 'Accions')}</span></th></tr></thead>
        <tbody>{rounds.map((r, i) => {
          const same = r.recipe === recipe && r.ref === ref
          const now = same && proposal && sigOf(proposal.layers) === sigOf(r.layers)
          return <tr key={r.key}>
            <th scope="row">{i + 1}{r.auto && <small>{tr('Automatic', 'Automàtica')}</small>}</th>
            <td>{shape(r.layers)}<small>{r.layers.map(l => l.activation).join(', ') || tr('no hidden layers', 'sense capes ocultes')}</small>{r.criteria?.map(c => <small key={c.text}>{c.text} ({c.ok ? tr('met', 'es compleix') : tr('not met', 'no es compleix')})</small>)}</td>
            <td className="num">{range(r)}/{r.total}</td><td className="num">{lossText(r.loss)}</td><td className="num">{grouped(r.params)}</td>
            <td>{r.verdict?.kind ? verdictName(r.verdict.kind) : tr('A single seed', 'Una sola llavor')}{!same && <small>{r.ref === ref ? tr('Not comparable: another configuration', 'No comparable: una altra configuració') : tr('Not comparable: another reference', 'No comparable: una altra referència')}</small>}</td>
            <td className="num">{now && (trained || !r.trained) ? <strong>{tr('Current', 'Actual')}</strong> : <button className="link" aria-label={tr(`Restore round ${i + 1}`, `Recupera la ronda ${i + 1}`)} onClick={() => onRecover(r)}>{tr('Restore', 'Recupera')}</button>}</td>
          </tr>
        })}</tbody>
      </table></div>
    </section>
  )
}

export function OriginPanel({ name, o }: { name: string; o: Origin }) {
  const row = (title: string, x: Measured) => <tr><th scope="row">{title}<small>{shape(x.layers)}</small></th><td className="num">{range(x)} {tr('of', 'de')} {x.val.total}</td><td className="num">{x.test.correct} {tr('of', 'de')} {x.test.total}</td><td className="num">{grouped(x.params)}</td></tr>
  const { recipe: r } = o
  return (
    <div className="pane history">
      <h3>{tr(`Where ${name} comes from`, `D'on ve ${name}`)}</h3>
      <p className="muted">{o.objective === 'improve' ? tr('Improved architecture', 'Arquitectura millorada') : tr('New architecture', 'Arquitectura nova')} {tr('from', 'a partir de')} {o.model}, {tr('version', 'versió')} {o.version_name}{o.base && tr(`, with ${o.base.label} as the base`, `, amb ${o.base.label} com a base`)}.{o.verdict.kind && ` ${tr('Result on validation', 'Resultat a validació')}: ${verdictName(o.verdict.kind).toLowerCase()}.`}</p>
      <div className="scroll"><table className="changes results">
        <thead><tr><th scope="col">{tr('Network', 'Xarxa')}</th><th scope="col" className="num">{tr('Validation', 'Validació')}</th><th scope="col" className="num">{tr('Test', 'Prova')}</th><th scope="col" className="num">{tr('Parameters', 'Paràmetres')}</th></tr></thead>
        <tbody>{row(name, o)}{row(tr('Reference, trained the same way', 'Referència, entrenada igual'), o.reference)}</tbody>
      </table></div>
      <p className="muted small">{tr(`${plural(r.seeds, 'seed', 'seeds')}, up to ${plural(r.steps, 'step', 'steps')}`, `${plural(r.seeds, 'llavor', 'llavors')}, fins a ${plural(r.steps, 'pas', 'passos')}`)}{r.patience === null ? tr(', without early stopping', ', sense parada automàtica')
        : tr(`, stopping after ${r.patience} steps without improving the ${r.watch === 'loss' ? 'loss' : 'hits'} on ${r.held} held-out points`, `, amb parada després de ${r.patience} passos sense millorar ${r.watch === 'loss' ? 'la pèrdua' : 'els encerts'} de ${r.held} punts separats`)}.</p>
      {o.proposals.map((p, i) => <Provenance key={i} p={p} />)}
    </div>
  )
}
