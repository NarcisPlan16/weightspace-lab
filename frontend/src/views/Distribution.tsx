import type { View } from '../api'
import { t } from '../i18n'
import type { ViewProps } from '../views'
import { Figures, Key, num, say, stroke, Title } from './common'

type Distribution = Extract<View, { kind: 'distribution' }>
const W = 340, H = 170, TOP = 8, BOTTOM = 18

export default function Distribution({ view, ref_ }: ViewProps) {
  const v = view as Distribution, before = ref_?.view as Distribution | undefined
  const { edges, series, threshold } = v
  const name = v.title ? say(v.title) : t('Distribution', 'Distribució')
  const all = [v, ...before ? [before] : []]
  const top = Math.max(1, ...all.flatMap(a => a.series.flatMap(s => s.counts)))
  const lo = Math.min(...all.map(a => a.edges[0]), threshold ?? Infinity), hi = Math.max(...all.map(a => a.edges[a.edges.length - 1]), threshold ?? -Infinity)
  const left = 8 + 6 * num(top).length
  const X = (n: number) => hi === lo ? (left + W - 6) / 2 : left + (n - lo) / (hi - lo) * (W - 6 - left)
  const Y = (n: number) => H - BOTTOM - n / top * (H - BOTTOM - TOP)
  /** The outline of the bars. */
  const steps = (e: number[], counts: number[]) => `M${X(e[0])} ${Y(0)}` + counts.map((c, i) => `V${Y(c).toFixed(1)}H${X(e[i + 1]).toFixed(1)}`).join('') + `V${Y(0)}`

  const range = (i: number) => t(`${num(edges[i])} to ${num(edges[i + 1])}`, `de ${num(edges[i])} a ${num(edges[i + 1])}`)
  // How many pass the threshold can only be told if it does not cut a bin in two.
  const cut = (a: Distribution) => threshold == null ? -1 : threshold >= a.edges[a.edges.length - 1] ? a.edges.length - 1 : threshold <= a.edges[0] ? 0 : a.edges.indexOf(threshold)
  const sum = (counts: number[]) => counts.reduce((a, b) => a + b, 0)
  const over = cut(v) < 0 ? '' : t(`Above the threshold (${num(threshold!)}): `, `Per sobre del llindar (${num(threshold!)}): `) + series.map((s, i) => {
    const old = before?.series[i] && cut(before) >= 0 ? ` (${ref_!.name}: ${sum(before.series[i].counts.slice(cut(before)))})` : ''
    return `${say(s.name)}, ${sum(s.counts.slice(cut(v)))} ${t('of', 'de')} ${sum(s.counts)}${old}`
  }).join('; ') + '.'
  const finding = `${name}. ` + series.map(s => {
    const total = sum(s.counts), most = Math.max(...s.counts)
    return total ? t(`${say(s.name)}: ${total} in all, most often ${range(s.counts.indexOf(most))} (${most}).`, `${say(s.name)}: ${total} en total, sobretot ${range(s.counts.indexOf(most))} (${most}).`)
      : t(`${say(s.name)}: nothing counted.`, `${say(s.name)}: no hi ha res comptat.`)
  }).join(' ') + (over && ` ${over}`)
  // The previous counts only share the rows of the table if the bins are the same.
  const same = before && String(before.edges) === String(edges) ? before : undefined
  return (
    <section className="view">
      <Title title={v.title} other={name} />
      <p className="axis">{t('Count', 'Recompte')}</p>
      <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={finding}>
        {[0, top].map(n => <g key={n}><path className="grid" d={`M${left} ${Y(n)}H${W - 6}`} /><text x={left - 5} y={Y(n) + 3.5} textAnchor="end">{num(n)}</text></g>)}
        <text x={left} y={H - 4}>{num(lo)}</text><text x={W - 6} y={H - 4} textAnchor="end">{num(hi)}</text>
        {series.map((s, i) => <path key={i} className="bars" style={{ ...stroke(i), fill: stroke(i).stroke }} d={steps(edges, s.counts)} />)}
        {before?.series.map((s, i) => <path key={i} className="series before" style={stroke(i)} d={steps(before.edges, s.counts)} />)}
        {threshold != null && <path className="threshold" d={`M${X(threshold)} ${TOP}V${H - BOTTOM}`} />}
      </svg>
      {v.x_label && <p className="axis end">{say(v.x_label)}</p>}
      <Key series={series.map(s => s.name)} before={before && ref_!.name} threshold={threshold} />
      {over && <p className="small">{over}</p>}
      <Figures name={name} rows={edges.length - 1}
        columns={[v.x_label ? say(v.x_label) : t('Range', 'Interval'), ...series.map(s => say(s.name)), ...(same?.series.map(s => `${say(s.name)} (${ref_!.name})`) ?? [])]}
        row={i => [range(i), ...series.map(s => s.counts[i]), ...(same?.series.map(s => s.counts[i]) ?? [])]} />
    </section>
  )
}
