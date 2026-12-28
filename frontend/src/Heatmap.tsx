import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { call } from './api'
import { grouped, t } from './i18n'
import { fmt, plural, type Changed, type Draft } from './model'
import { range } from './Network'

const STRONGEST = 80  // Percent of the data colour. Up to here the dark ink keeps a 4.5:1 contrast on it.

interface MapData { shape: [number, number]; rows: number[]; cols: number[]; mean: number[][]; peak: number[][]; max: number }

/** The colour of a zone. Its sign is also written. */
const shade = (v: number, strongest: number) => `color-mix(in oklab, var(${v < 0 ? '--c0' : '--c1'}) ${Math.round(STRONGEST * Math.abs(v) / strongest)}%, var(--surface))`
const top = (...ms: MapData[]) => Math.max(...ms.flatMap(m => m.mean.flat()).map(Math.abs)) || 1

/** A parameter of a version next to the matrix that would replace it, with the same colours for the same values. */
export function BeforeAfter({ model, version, param, matrix, bias }: { model: string; version: string; param: string; matrix: string; bias: boolean }) {
  const [maps, setMaps] = useState<MapData[] | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    let live = true
    setMaps(null); setError('')
    Promise.all([`versions/${version}/params/${param}`, `matrices/${matrix}`].map(x => call<MapData>(`/models/${model}/${x}/map?rows=16&cols=16`)))
      .then(ms => live && setMaps(ms), e => live && setError(e.message))
    return () => { live = false }
  }, [model, version, param, matrix])
  if (error) return <p className="error" role="alert">{error}</p>
  if (!maps) return <p className="muted" role="status">{t('Loading…', 'Carregant…')}</p>
  const strongest = top(...maps), [m] = maps, zones = m.rows.length <= m.shape[0] || m.cols.length <= m.shape[1]
  return <div className="twin">
    {maps.map((x, k) => {
      const name = k ? t('After', 'Després') : t('Before', 'Abans')
      return <figure key={k}>
        <figcaption>{name}</figcaption>
        <div className="cells" role="img" aria-label={`${t(`Map of ${param}`, `Mapa de ${param}`)}, ${name.toLowerCase()}. ${t('Largest absolute value', 'Màxim absolut')}: ${fmt(x.max)}.`}
          style={{ gridTemplateColumns: `repeat(${x.cols.length - 1}, minmax(11px, 26px))` }}>
          {x.mean.flat().map((v, i) => <span key={i} style={{ background: shade(v, strongest) }}>{v < 0 ? '−' : ''}</span>)}
        </div>
      </figure>
    })}
    <p className="muted small">{bias ? t('Rows: neurons.', 'Files: neurones.') : t('Rows: neurons. Columns: inputs.', 'Files: neurones. Columnes: entrades.')} {t('Orange, positive; teal with “−”, negative. The darker, the further from zero.', 'Taronja, positiu; verd blavós amb «−», negatiu. Com més fosc, més lluny de zero.')}
      {zones && ` ${t('Each cell is the mean of a zone.', "Cada casella és la mitjana d'una zona.")}`} {t(`Strongest colour: ±${fmt(strongest)}.`, `Color més intens: ±${fmt(strongest)}.`)}</p>
  </div>
}

interface Props {
  model: string; version: string; param: string; title: string; changed: Changed; draft: Draft
  /** What the only column of a vector holds; a matrix has none. */
  column?: string
  /** The one that gets the focus on entering the layer. */
  main: boolean
  /** The cell to come back to, as `data-cell`. */
  back: string | null
  onOpen: (row: number, col: number) => void
}

export default function Heatmap({ model, version, param, column, main, title, changed, draft, back, onOpen }: Props) {
  const vector = column !== undefined
  const [got, setGot] = useState<{ of: string; m: MapData } | null>(null)
  const [error, setError] = useState('')
  const [cur, setCur] = useState<[number, number]>(() => back?.startsWith(`${param}:`) ? back.slice(param.length + 1).split(',').map(Number) as [number, number] : [0, 0])
  const grid = useRef<HTMLDivElement>(null)
  const wanted = `${model}|${version}|${param}`
  useEffect(() => {
    let live = true
    setError('')
    call<MapData>(`/models/${model}/versions/${version}/params/${param}/map`)
      .then(m => live && setGot({ of: wanted, m }), e => live && setError(e.message))
    return () => { live = false }
  }, [wanted])
  if (error) return <p className="error" role="alert">{error}</p>
  if (got?.of !== wanted) return <div className="skeleton grid" aria-hidden />

  const m = got.m, nr = m.rows.length - 1, nc = m.cols.length - 1
  const zone = (lim: number[], i: number) => lim.findIndex(x => x > i) - 1
  const marks = new Map<string, number>()
  // With operations the zones come counted; they are the same ones as the map's.
  if (changed.zones) changed.zones[param]?.forEach((row, i) => row.forEach((n, j) => { if (n) marks.set(`${i},${j}`, n) }))
  else for (const [k, p] of changed.keys) if (p === param) {
    const [i, j = 0] = k.slice(p.length + 1, -1).split(',').map(Number)
    const id = `${zone(m.rows, i)},${zone(m.cols, j)}`
    marks.set(id, (marks.get(id) ?? 0) + 1)
  }
  const strongest = top(m)
  const where = (i: number, j: number) => `${range('row', m.rows[i], m.rows[i + 1])}, ${column ?? range('col', m.cols[j], m.cols[j + 1]).toLowerCase()}`
  const text = (i: number, j: number) => {
    const n = marks.get(`${i},${j}`)
    return `${where(i, j)}: ${t('mean', 'mitjana')} ${fmt(m.mean[i][j])}, ${t('largest absolute value', 'màxim absolut')} ${fmt(m.peak[i][j])}${n ? `. ${t(plural(n, 'weight changed', 'weights changed'), plural(n, 'pes canviat', 'pesos canviats'))}` : ''}`
  }
  const at: [number, number] = [Math.min(cur[0], nr - 1), Math.min(cur[1], nc - 1)]
  const open = (i: number, j: number) => onOpen(m.rows[i], m.cols[j])
  const keys = (e: KeyboardEvent, i: number, j: number) => {
    if (e.ctrlKey || e.metaKey) return  // Ctrl+Enter evaluates.
    const d = ({ ArrowUp: [i - 1, j], ArrowDown: [i + 1, j], ArrowLeft: [i, j - 1], ArrowRight: [i, j + 1], Home: [i, 0], End: [i, nc - 1] } as Record<string, number[]>)[e.key]
    if (e.key === 'Enter') { e.preventDefault(); open(i, j) }
    if (!d) return
    e.preventDefault()
    const to: [number, number] = [Math.max(0, Math.min(nr - 1, d[0])), Math.max(0, Math.min(nc - 1, d[1]))]
    setCur(to)
    grid.current?.querySelector<HTMLElement>(`[data-cell="${param}:${to}"]`)?.focus()
  }
  return (
    <section className="heat" data-vector={vector} data-main={main || undefined}>
      <h3>{title} <span className="muted">{vector ? grouped(m.shape[0]) : `${grouped(m.shape[0])} × ${grouped(m.shape[1])}`}</span></h3>
      <p className="readout">{text(...at)}.</p>
      <button className="btn" onClick={() => open(...at)}>{t('Open the zone', 'Obre la zona')}<span className="sr">: {where(...at)}</span></button>
      <div className="scroll">
        <div ref={grid} className="cells" role="grid" data-cells aria-label={t(`Map of ${title.toLowerCase()}. Each cell is a zone of the matrix.`, `Mapa de ${title.toLowerCase()}. Cada casella és una zona de la matriu.`)}
          style={{ gridTemplateColumns: `repeat(${nc}, minmax(11px, ${vector ? 22 : Math.max(22, Math.min(40, 320 / nc))}px))` }}>
          {m.mean.map((row, i) => (
            <div key={i} role="row">
              {row.map((v, j) => {
                const n = marks.get(`${i},${j}`), here = at[0] === i && at[1] === j
                return <button key={j} role="gridcell" data-cell={`${param}:${i},${j}`} data-mod={!!n} aria-selected={here} tabIndex={here ? 0 : -1}
                  aria-label={text(i, j)} title={text(i, j)} onClick={() => setCur([i, j])} onFocus={() => setCur([i, j])} onDoubleClick={() => open(i, j)} onKeyDown={e => keys(e, i, j)}
                  style={n ? undefined : { background: shade(v, strongest) }}>
                  {n ?? (v < 0 ? '−' : '')}
                </button>
              })}
            </div>
          ))}
        </div>
      </div>
      <p className="muted small">{t(`Strongest colour: a mean of ±${fmt(strongest)}.`, `Color més intens: una mitjana de ±${fmt(strongest)}.`)}
        {[...draft.changes, ...draft.ops].some(c => c.on && c.param === param) && ` ${t('The colours do not include the changes in draft.', "Els colors no inclouen els canvis de l'esborrany.")}`}</p>
    </section>
  )
}
