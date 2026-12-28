import type { View } from '../api'
import { t } from '../i18n'
import type { ViewProps } from '../views'
import { cell, say, Scroll, Title } from './common'

type Table = Extract<View, { kind: 'table' }>

export default function Table({ view }: ViewProps) {
  const v = view as Table, name = v.title ? say(v.title) : t('Table', 'Taula')
  // A heading goes on the side of what is under it.
  const text = v.columns.map((_, j) => typeof v.rows.find(r => r[j] !== null)?.[j] === 'object' || typeof v.rows.find(r => r[j] !== null)?.[j] === 'string')
  return (
    <section className="view">
      <Title title={v.title} other={name} />
      <Scroll name={name}>
        <table className="view-table">
          <thead><tr>{v.columns.map((c, i) => <th scope="col" key={i} data-text={text[i] || undefined}>{say(c)}</th>)}</tr></thead>
          <tbody>{v.rows.map((row, i) => <tr key={i}>{row.map((x, j) => <td key={j} data-text={typeof x !== 'number' && x !== null || undefined}>{cell(x)}</td>)}</tr>)}</tbody>
        </table>
      </Scroll>
    </section>
  )
}
