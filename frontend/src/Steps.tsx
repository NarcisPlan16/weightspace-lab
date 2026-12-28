import type { Budget, Model, Parts, Step, Summary } from './api'
import { t } from './i18n'
import { reading } from './model'

/** What the LLM has asked for during a round, what it got back and how much budget it has used. */
export function Steps({ steps, budget }: { steps: Step[]; budget: Budget }) {
  const used = (kind: keyof Step['left']) => budget[kind] - (steps.at(-1)?.left[kind] ?? budget[kind])
  return (
    <div className="steps">
      <p className="muted small" role="status">{t(`${used('queries')} of ${budget.queries} queries and ${used('trials')} of ${budget.trials} trials used.`,
        `${used('queries')} de ${budget.queries} consultes i ${used('trials')} de ${budget.trials} proves fetes.`)}</p>
      {steps.length > 0 && <ol aria-label={t('Queries and trials', 'Consultes i proves')}>
        {steps.map(s => <li key={s.n}>
          <details>
            <summary>{s.tool === 'try' ? t('Trial', 'Prova') : t('Query', 'Consulta')} <code>{s.tool} {s.args}</code></summary>
            <pre tabIndex={0} aria-label={t('What it received', 'Què ha rebut')}>{s.result}</pre>
          </details>
        </li>)}
      </ol>}
    </div>
  )
}

/** The hits on each half of validation, or else the first metric: the LLM sees one half, the other one judges. */
export function partsText(p: Parts, { metrics: [m] }: Model) {
  const of = ({ examples, metrics }: Summary) => examples ? `${examples.ok}/${examples.total}` : m.id in metrics ? reading(m, metrics[m.id]) : '…'
  return t(`Exploration ${of(p.explore)} · Confirmation ${of(p.confirm)}`, `Exploració ${of(p.explore)} · Confirmació ${of(p.confirm)}`)
}

export const marginNote = (model: Model) => model.view.boundary
  ? t('The LLM only sees the exploration half. With 100 points in each half, the margin of error is still considerable: a difference of a few points may be chance.',
    "L'LLM només veu la meitat d'exploració. Amb 100 punts per meitat el marge d'error encara és considerable: una diferència de pocs punts pot ser atzar.")
  : t('The LLM only sees the exploration half. A small difference between the halves may be chance.',
    "L'LLM només veu la meitat d'exploració. Una diferència petita entre les meitats pot ser atzar.")
