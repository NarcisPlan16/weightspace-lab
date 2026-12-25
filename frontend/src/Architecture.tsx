import type { ArchLayer, Measured, Model, Origin, Version } from './api'
import { align, layerText, lossText, parseSettings, range, recipeKey, shape, sigOf, VERDICT, verdictText, type ArchDraft, type ArchRound, type ArchSettings } from './arch'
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
    {!p ? <div className="empty"><h3>Encara no hi ha cap proposta</h3><p>Quan l'LLM proposi una arquitectura, veuràs aquí què canvia i la podràs entrenar.</p></div> : <>
      <section>
        <h3>Arquitectura proposada: {shape(p.layers)}</h3>
        <p className="muted">{plural(p.params, 'paràmetre', 'paràmetres')}. {draft.objective === 'improve' ? 'Els canvis es compten' : 'Es compara'} respecte de {shape(draft.from)}.</p>
        <Diff from={draft.from} to={p.layers} />
      </section>
      {t && reference && <section>
        <h3>Resultat</h3>
        <p className="verdict" role="status"><strong>{verdictText(t, reference)}</strong></p>
        <div className="scroll"><table className="changes results">
          <thead><tr><th scope="col">Xarxa</th><th scope="col" className="num">Encerts de validació</th><th scope="col" className="num">Pèrdua</th><th scope="col" className="num">Paràmetres</th></tr></thead>
          <tbody>
            <tr><th scope="row">Proposta<small>{shape(t.layers)}</small></th><td className="num">{range(t)} de {t.val.total}</td><td className="num">{lossText(t.loss)}</td><td className="num">{t.params.toLocaleString('ca')}</td></tr>
            <tr><th scope="row">Referència, entrenada igual<small>{draft.against.label}, {shape(reference.layers)}</small></th><td className="num">{range(reference)} de {reference.val.total}</td><td className="num">{lossText(reference.loss)}</td><td className="num">{reference.params.toLocaleString('ca')}</td></tr>
            <tr><th scope="row">{version.name}, tal com és<small>{model.name}, {shape(model.layers)}</small></th><td className="num">{val.correct} de {val.total}</td><td className="num">{lossText(val.loss)}</td><td className="num">{model.structure.params.toLocaleString('ca')}</td></tr>
          </tbody>
        </table></div>
        {t.verdict && <p><span className="good">{plural(t.verdict.fixed, 'punt arreglat', 'punts arreglats')}</span> i <span className="bad">{plural(t.verdict.broken, 'punt espatllat', 'punts espatllats')}</span> respecte de la referència (p = {fmt(t.verdict.p, 3)}).</p>}
        <p className="muted small">El rang és de {plural(t.runs.length, 'llavor', 'llavors')}. La pèrdua, els punts i la frontera són de la llavor mediana. Els pesos es van quedar al pas {t.runs[t.median].step.toLocaleString('ca')}. La validació la veu l'LLM: el resultat que compta és el de la prova, que es mesura en desar.</p>
        {version.changes.length > 0 && <p className="note">Els canvis de pesos de {version.name} no passen al model nou, perquè s'entrena des de zero.</p>}
      </section>}
    </>}
  </>
}

function Diff({ from, to }: { from: ArchLayer[]; to: ArchLayer[] }) {
  const rows = align(from, to)
  const cell = (l: ArchLayer | null) => l ? layerText(l) : 'Cap'
  if (!rows.length) return <p>Sense capes ocultes, ni abans ni ara.</p>
  return (
    <div className="scroll"><table className="changes">
      <thead><tr><th scope="col">Capa</th><th scope="col">Abans</th><th scope="col">Proposta</th><th scope="col">Canvi</th></tr></thead>
      <tbody>{rows.map((r, i) => (
        <tr key={i}>
          <td>{i + 1}</td><td>{cell(r.before)}</td>
          <td className={r.text === 'Igual' ? undefined : 'after'}>{cell(r.after)}</td>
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
      <h3>Rondes entrenades</h3>
      <div className="scroll"><table className="changes rounds">
        <thead><tr><th scope="col">Ronda</th><th scope="col">Arquitectura</th><th scope="col" className="num">Encerts</th><th scope="col" className="num">Pèrdua</th><th scope="col" className="num">Paràmetres</th><th scope="col">Resultat</th><th scope="col"><span className="sr">Accions</span></th></tr></thead>
        <tbody>{rounds.map((r, i) => {
          const same = r.recipe === recipe && r.ref === ref
          const now = same && proposal && sigOf(proposal.layers) === sigOf(r.layers)
          return <tr key={r.key}>
            <th scope="row">{i + 1}{r.auto && <small>Automàtica</small>}</th>
            <td>{shape(r.layers)}<small>{r.layers.map(l => l.activation).join(', ') || 'sense capes ocultes'}</small>{r.criteria?.map(c => <small key={c.text}>{c.text} ({c.ok ? 'es compleix' : 'no es compleix'})</small>)}</td>
            <td className="num">{range(r)}/{r.total}</td><td className="num">{lossText(r.loss)}</td><td className="num">{r.params.toLocaleString('ca')}</td>
            <td>{r.verdict?.kind ? VERDICT[r.verdict.kind] : 'Una sola llavor'}{!same && <small>No comparable: una altra {r.ref === ref ? 'configuració' : 'referència'}</small>}</td>
            <td className="num">{now && (trained || !r.trained) ? <strong>Actual</strong> : <button className="link" aria-label={`Recupera la ronda ${i + 1}`} onClick={() => onRecover(r)}>Recupera</button>}</td>
          </tr>
        })}</tbody>
      </table></div>
    </section>
  )
}

export function OriginPanel({ name, o }: { name: string; o: Origin }) {
  const row = (title: string, x: Measured) => <tr><th scope="row">{title}<small>{shape(x.layers)}</small></th><td className="num">{range(x)} de {x.val.total}</td><td className="num">{x.test.correct} de {x.test.total}</td><td className="num">{x.params.toLocaleString('ca')}</td></tr>
  const { recipe: r } = o
  return (
    <div className="pane history">
      <h3>D'on ve {name}</h3>
      <p className="muted">Arquitectura {o.objective === 'improve' ? 'millorada' : 'nova'} a partir de {o.model}, versió {o.version_name}{o.base && `, amb ${o.base.label} com a base`}.{o.verdict.kind && ` Resultat a validació: ${VERDICT[o.verdict.kind].toLowerCase()}.`}</p>
      <div className="scroll"><table className="changes results">
        <thead><tr><th scope="col">Xarxa</th><th scope="col" className="num">Validació</th><th scope="col" className="num">Prova</th><th scope="col" className="num">Paràmetres</th></tr></thead>
        <tbody>{row(name, o)}{row('Referència, entrenada igual', o.reference)}</tbody>
      </table></div>
      <p className="muted small">{plural(r.seeds, 'llavor', 'llavors')}, fins a {plural(r.steps, 'pas', 'passos')}{r.patience === null ? ', sense parada automàtica' : `, amb parada si ${r.watch === 'loss' ? 'la pèrdua' : 'els encerts'} de ${r.held} punts separats no milloren en ${r.patience} passos`}.</p>
      {o.proposals.map((p, i) => <Provenance key={i} p={p} />)}
    </div>
  )
}
