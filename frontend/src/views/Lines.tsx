import { useMemo } from 'react'
import type { View } from '../api'
import { de, plural } from '../model'
import { t } from '../i18n'
import type { ViewProps } from '../views'
import { Figures, Key, num, say, stroke, Title } from './common'

type Lines = Extract<View, { kind: 'lines' }>
const W = 340, H = 190, TOP = 8, BOTTOM = 18

/** The smallest and biggest of what is there. Null if there is nothing. */
function extent(all: ArrayLike<number | null>[]) {
  let lo = Infinity, hi = -Infinity
  for (const values of all) for (let i = 0; i < values.length; i++) {
    const v = values[i]
    if (v === null) continue
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  return lo <= hi ? [lo, hi] as const : null
}

/** A path, and apart the points with no neighbour, which a line does not show. With many points, each pixel column keeps
    its first, smallest, biggest and last. */
function trace(y: (number | null)[], X: (i: number) => number, Y: (v: number) => number) {
  let d = '', dots = '', column: number[] = [], at = -1, length = 0, alone = ''
  const point = (i: number) => `${X(i).toFixed(1)} ${Y(y[i]!).toFixed(1)}`
  const flush = () => {
    if (!column.length) return
    let lo = column[0], hi = lo
    for (const i of column) { if (y[i]! < y[lo]!) lo = i; if (y[i]! > y[hi]!) hi = i }
    for (const i of [...new Set([column[0], lo, hi, column[column.length - 1]])].sort((a, b) => a - b)) {
      d += `${length++ ? 'L' : 'M'}${point(i)}`; alone = point(i)
    }
    column = []
  }
  const end = () => { flush(); if (length === 1) dots += `M${alone}h0`; length = 0; at = -1 }
  for (let i = 0; i < y.length; i++) {
    if (y[i] === null) { end(); continue }
    const c = Math.round(X(i))
    if (c !== at) { flush(); at = c }
    column.push(i)
  }
  end()
  return { d, dots }
}

export default function Lines({ view, ref_ }: ViewProps) {
  const v = view as Lines, before = ref_?.view as Lines | undefined
  const { series, threshold } = v
  const name = v.title ? say(v.title) : v.y_label ? say(v.y_label) : t('Values', 'Valors')
  const length = series[0]?.y.length ?? 0
  const at = (of: Lines, i: number) => of.x ? of.x[i] : i + 1
  const drawn = useMemo(() => {
    const all = [v, ...before ? [before] : []]
    const ys = extent([...all.flatMap(a => a.series.map(s => s.y)), [threshold ?? null]])
    if (!ys) return null
    const xs = extent(all.map(a => a.x ?? [1, a.series[0]?.y.length ?? 1]))!
    // A constant series goes in the middle.
    const pad = ys[0] === ys[1] ? Math.abs(ys[0]) / 10 || 1 : 0
    const lo = ys[0] - pad, hi = ys[1] + pad
    const ticks = [lo, ...lo < 0 && hi > 0 && Math.min(-lo, hi) > (hi - lo) / 8 ? [0] : [], hi]
    const left = 8 + 6.6 * Math.max(...ticks.map(n => num(n).length))
    const X = (n: number) => xs[0] === xs[1] ? (left + W - 6) / 2 : left + (n - xs[0]) / (xs[1] - xs[0]) * (W - 6 - left)
    const Y = (n: number) => H - BOTTOM - (n - lo) / (hi - lo) * (H - BOTTOM - TOP)
    const paths = (of: Lines) => of.series.map(s => trace(s.y, i => X(at(of, i)), Y))
    return { xs, ticks, left, X, Y, now: paths(v), old: before ? paths(before) : [] }
  }, [v, before])

  const above = (s: { y: (number | null)[] }) => s.y.filter(n => n !== null && n > threshold!).length
  const over = threshold == null ? '' : t(`Above the threshold (${num(threshold)}): `, `Per sobre del llindar (${num(threshold)}): `)
    + series.map((s, i) => `${say(s.name)}, ${above(s)} ${t('of', 'de')} ${s.y.filter(n => n !== null).length}`
      + (before?.series[i] ? ` (${ref_!.name}: ${above(before.series[i])})` : '')).join('; ') + '.'
  const finding = `${name}. ${t(plural(length, 'point', 'points'), plural(length, 'punt', 'punts'))}. ` + series.map(s => {
    const e = extent([s.y])
    return e ? t(`${say(s.name)}: from ${num(e[0])} to ${num(e[1])}.`, `${say(s.name)}: de ${num(e[0])} a ${num(e[1])}.`)
      : t(`${say(s.name)}: no values.`, `${say(s.name)}: sense valors.`)
  }).join(' ') + (over && ` ${over}`)
  const columns = [v.x_label ? say(v.x_label) : 'x', ...series.map(s => say(s.name)), ...(before?.series.map(s => `${say(s.name)} (${ref_!.name})`) ?? [])]
  return (
    <section className="view">
      <Title title={v.title} other={name} />
      {drawn ? <>
        {v.y_label && v.title && <p className="axis">{say(v.y_label)}</p>}
        <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={finding}>
          {drawn.ticks.map(n => <g key={n}><path className="grid" d={`M${drawn.left} ${drawn.Y(n)}H${W - 6}`} /><text x={drawn.left - 5} y={drawn.Y(n) + 3.5} textAnchor="end">{num(n)}</text></g>)}
          {drawn.xs[0] === drawn.xs[1] ? <text x={drawn.X(drawn.xs[0])} y={H - 4} textAnchor="middle">{num(drawn.xs[0])}</text> : <>
            <text x={drawn.left} y={H - 4}>{num(drawn.xs[0])}</text><text x={W - 6} y={H - 4} textAnchor="end">{num(drawn.xs[1])}</text></>}
          {drawn.old.map((p, i) => <g key={i}><path className="series before" style={stroke(i)} d={p.d} /><path className="dots before" style={{ stroke: stroke(i).stroke }} d={p.dots} /></g>)}
          {drawn.now.map((p, i) => <g key={i}><path className="series" style={stroke(i)} d={p.d} /><path className="dots" style={{ stroke: stroke(i).stroke }} d={p.dots} /></g>)}
          {threshold != null && <path className="threshold" d={`M${drawn.left} ${drawn.Y(threshold)}H${W - 6}`} />}
        </svg>
        {v.x_label && <p className="axis end">{say(v.x_label)}</p>}
        <Key series={series.map(s => s.name)} before={before && ref_!.name} threshold={threshold} />
        {over && <p className="small">{over}</p>}
      </> : <p className="note">{t('There are no values to draw.', 'No hi ha valors per dibuixar.')}</p>}
      {before && length !== before.series[0]?.y.length && <p className="note small">{t(`The figures of ${ref_!.name} are only drawn: they have another number of points.`,
        `Les xifres ${de(ref_!.name)} només es dibuixen: tenen un altre nombre de punts.`)}</p>}
      <Figures name={name} columns={before && length === before.series[0]?.y.length ? columns : columns.slice(0, series.length + 1)} rows={length}
        row={i => [at(v, i), ...series.map(s => s.y[i]), ...before && length === before.series[0]?.y.length ? before.series.map(s => s.y[i]) : []]} />
    </section>
  )
}
