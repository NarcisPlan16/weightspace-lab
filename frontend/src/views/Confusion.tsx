import type { View } from '../api'
import { t } from '../i18n'
import { fmt, signed } from '../model'
import type { ViewProps } from '../views'
import { say, Scroll, Title } from './common'

type Confusion = Extract<View, { kind: 'confusion' }>

/** A table, not a drawing: every figure is read in its place. */
export default function Confusion({ view, ref_ }: ViewProps) {
  const v = view as Confusion, old = ref_?.view as Confusion | undefined
  const { counts } = v, labels = v.labels.map(say)
  const before = old && String(old.labels.map(say)) === String(labels) ? old.counts : undefined
  const name = v.title ? say(v.title) : t('Confusion matrix', 'Matriu de confusió')
  const top = Math.max(1, ...counts.flat())
  let total = 0, right = 0, worst = { n: 0, i: 0, j: 0 }
  counts.forEach((row, i) => row.forEach((n, j) => {
    total += n
    if (i === j) right += n
    else if (n > worst.n) worst = { n, i, j }
  }))
  const share = total ? ` (${fmt(100 * right / total, 1)} %)` : ''
  const finding = t(`${right} of ${total} on the diagonal, which are correct${share}.`, `${right} de ${total} a la diagonal, que són encerts${share}.`) + ' '
    + (worst.n ? t(`Most frequent mistake: ${labels[worst.i]} taken for ${labels[worst.j]}, ${worst.n} times.`, `Error més freqüent: ${labels[worst.i]} presa per ${labels[worst.j]}, ${worst.n} vegades.`)
      : total ? t('No mistakes.', 'Cap error.') : '')
  return (
    <section className="view">
      <Title title={v.title} other={name} />
      <p className="small">{finding}</p>
      <p className="axis">{t('Rows: true class. Columns: predicted class.', 'Files: classe real. Columnes: classe predita.')}
        {before && ' ' + t(`Small figure: difference from ${ref_!.name}.`, `Xifra petita: diferència amb ${ref_!.name}.`)}</p>
      <Scroll name={name}>
        <table className="view-table confusion">
          <thead><tr><td />{labels.map((l, j) => <th scope="col" key={j}>{l}</th>)}</tr></thead>
          <tbody>
            {counts.map((row, i) => (
              <tr key={i}>
                <th scope="row">{labels[i]}</th>
                {row.map((n, j) => {
                  const d = before ? n - before[i][j] : 0
                  return <td key={j} data-hit={i === j || undefined} style={{ background: `color-mix(in oklab, var(--ink) ${Math.round(16 * n / top)}%, var(--surface))` }}>
                    {n}{d !== 0 && <small className={(d > 0) === (i === j) ? 'good' : 'bad'}>{signed(d)}</small>}</td>
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </Scroll>
    </section>
  )
}
