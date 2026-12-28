import type { ArchLayer, Measured, Origin, Verdict } from './api'
import { grouped, t } from './i18n'
import { plural } from './model'
import { Provenance } from './Provenance'

const shape = (ls: ArchLayer[]) => [2, ...ls.map(l => l.units), 1].join('-')
const range = (x: Measured) => x.low === x.high ? String(x.low) : `${x.low}–${x.high}`
const verdictName = (kind: NonNullable<Verdict['kind']>) => ({ better: t('Better', 'Millor'), worse: t('Worse', 'Pitjor'), tie: t('Tie', 'Empat') })[kind]

/** Where a model made from an architecture proposal comes from. */
export default function OriginPanel({ name, o }: { name: string; o: Origin }) {
  const row = (title: string, x: Measured) => <tr><th scope="row">{title}<small>{shape(x.layers)}</small></th><td className="num">{range(x)} {t('of', 'de')} {x.val.total}</td><td className="num">{x.test.correct} {t('of', 'de')} {x.test.total}</td><td className="num">{grouped(x.params)}</td></tr>
  const { recipe: r } = o
  return (
    <div className="pane history">
      <h3>{t(`Where ${name} comes from`, `D'on ve ${name}`)}</h3>
      <p className="muted">{o.objective === 'improve' ? t('Improved architecture', 'Arquitectura millorada') : t('New architecture', 'Arquitectura nova')} {t('from', 'a partir de')} {o.model}, {t('version', 'versió')} {o.version_name}{o.base && t(`, with ${o.base.label} as the base`, `, amb ${o.base.label} com a base`)}.{o.verdict.kind && ` ${t('Result on validation', 'Resultat a validació')}: ${verdictName(o.verdict.kind).toLowerCase()}.`}</p>
      <div className="scroll"><table className="changes results">
        <thead><tr><th scope="col">{t('Network', 'Xarxa')}</th><th scope="col" className="num">{t('Validation', 'Validació')}</th><th scope="col" className="num">{t('Test', 'Prova')}</th><th scope="col" className="num">{t('Parameters', 'Paràmetres')}</th></tr></thead>
        <tbody>{row(name, o)}{row(t('Reference, trained the same way', 'Referència, entrenada igual'), o.reference)}</tbody>
      </table></div>
      <p className="muted small">{t(`${plural(r.seeds, 'seed', 'seeds')}, up to ${plural(r.steps, 'step', 'steps')}`, `${plural(r.seeds, 'llavor', 'llavors')}, fins a ${plural(r.steps, 'pas', 'passos')}`)}{r.patience === null ? t(', without early stopping', ', sense parada automàtica')
        : t(`, stopping after ${r.patience} steps without improving the ${r.watch === 'loss' ? 'loss' : 'hits'} on ${r.held} held-out points`, `, amb parada després de ${r.patience} passos sense millorar ${r.watch === 'loss' ? 'la pèrdua' : 'els encerts'} de ${r.held} punts separats`)}.</p>
      {o.proposals.map((p, i) => <Provenance key={i} p={p} />)}
    </div>
  )
}
