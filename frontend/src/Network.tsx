import { useEffect, useState, type FocusEvent } from 'react'
import { call, matrixSlice, type Layer, type Model, type Slice } from './api'
import { grouped, t } from './i18n'
import { capital, fmt, inputName, key, matrixOf, matrixWeight, paramIn, valueAt, words, type Changed, type Draft } from './model'

/** A layer, or the piece of it between `rows` (its neurons) and `cols` (its inputs). */
export interface Part { l: Layer; rows: [number, number]; cols: [number, number] }
export const whole = (l: Layer): Part => ({ l, rows: [0, l.outputs!], cols: [0, l.inputs!] })

/** A rectangle of a matrix, asked for in the windows the backend serves. */
async function piece(get: (row: number, col: number) => Promise<Slice>, [r0, r1]: [number, number], [c0, c1]: [number, number]) {
  const values: number[][] = []
  let max = 0
  for (let r = r0; r < r1;) {
    const band: number[][] = []
    let step = r1 - r
    for (let c = c0; c < c1;) {
      const s = await get(r, c)
      step = Math.min(s.window, r1 - r); max = s.max
      s.values.slice(0, step).forEach((row, i) => (band[i] ??= []).push(...row.slice(0, c1 - c)))
      c += s.window
    }
    values.push(...band); r += step
  }
  return { values, max }
}

/** Rows or columns `from` + 1 to `to`, in words. A convolution and an embedding call theirs by what they hold. */
export function range(side: 'row' | 'col', from: number, to: number, l?: Layer) {
  const one = to - from === 1, w = l && /^(Conv|Embedding)/.test(l.type) ? words(l) : null
  const word = w ? capital(side === 'row' ? one ? w.row : w.rows : one ? w.col : w.cols)
    : side === 'row' ? one ? t('Row', 'Fila') : t('Rows', 'Files') : one ? t('Column', 'Columna') : t('Columns', 'Columnes')
  return `${word} ${grouped(from + 1)}${one ? '' : `–${grouped(to)}`}`
}

/** Only layers with a matrix of weights are drawn. */
const weightsOf = (l: Layer) => matrixWeight(l)!.name

interface Props {
  model: Model; version: string; draft: Draft; changed: Changed; layer: string
  onOpen: (l: Layer, row?: number) => void
  /** Consecutive layers. */
  parts: Part[]
  /** Only a part of the model: a narrow drawing of two columns. */
  zoom?: boolean
}

export default function Network({ model, version, draft, changed, layer, onOpen, parts, zoom }: Props) {
  const { layers, inputs } = model.structure
  const wanted = [model.name, version, ...parts.map(p => `${weightsOf(p.l)}:${p.rows}:${p.cols}`)].join('|')
  const [got, setGot] = useState<{ of: string; w: Awaited<ReturnType<typeof piece>>[] } | null>(null)
  const [error, setError] = useState('')
  const [hot, setHot] = useState<string | null>(null)
  useEffect(() => {
    let live = true
    setError(''); setHot(null)
    Promise.all(parts.map(p => piece((r, c) => call(`/models/${model.name}/versions/${version}/params/${weightsOf(p.l)}?row=${r}&col=${c}`), p.rows, p.cols)))
      .then(w => live && setGot({ of: wanted, w }), e => live && setError(e.message))
    return () => { live = false }
  }, [wanted, layers])
  // The values of the proposed matrices, if there are any: without them there is nothing true to draw.
  const refs = parts.map(p => matrixOf(draft.ops, weightsOf(p.l)))
  const needed = refs.some(Boolean) ? `${wanted}|${refs}` : ''
  const [swapped, setSwapped] = useState<{ of: string; max: number; error?: string } | null>(null)
  useEffect(() => {
    if (!needed) return
    let live = true
    Promise.all(parts.flatMap((p, k) => refs[k] ? [piece((r, c) => matrixSlice(model.name, refs[k]!, r, c), p.rows, p.cols)] : []))
      .then(w => live && setSwapped({ of: needed, max: Math.max(...w.map(p => p.max)) }), e => live && setSwapped({ of: needed, max: 0, error: e.message }))
    return () => { live = false }
  }, [needed])
  const wrong = error || (needed && swapped?.of === needed && swapped.error)
  if (wrong) return <p className="error" role="alert">{wrong}</p>
  if (got?.of !== wanted || (needed && swapped?.of !== needed)) return <div className="skeleton net" aria-hidden />

  const sizes = [parts[0].cols[1] - parts[0].cols[0], ...parts.map(p => p.rows[1] - p.rows[0])]
  const first = [parts[0].cols[0], ...parts.map(p => p.rows[0])]
  const W = zoom ? 420 : 1000, gap = Math.max(28, Math.min(46, 420 / Math.max(...sizes))), H = gap * Math.max(...sizes) + 20
  const x = (c: number) => (c + 0.5) * W / sizes.length
  const y = (c: number, i: number) => H / 2 + (i - (sizes[c] - 1) / 2) * gap
  const drafted = new Map(draft.changes.map(c => [key(c), c]))
  const max = Math.max(...got.w.map(p => p.max), needed ? swapped!.max : 0, 0.001)
  const edges = parts.flatMap(({ l, rows, cols }, k) => got.w[k].values.flatMap((r, i) => r.map((v0, j) => {
    const index = [rows[0] + i, cols[0] + j], id = key({ param: weightsOf(l), index }), c = drafted.get(id)
    // A discarded weight keeps its value: no operation touches it.
    return { id, k, i, j, v: c ? (c.on ? c.after : v0) : valueAt(draft.ops, weightsOf(l), index, v0) ?? NaN, mod: changed.has(weightsOf(l), index), l }
  })))
  edges.sort((a, b) => Number(a.mod) - Number(b.mod))
  return (
    <svg className={zoom ? 'net zoom' : 'net'} viewBox={`0 0 ${W} ${H}`} role="group" aria-label={t('Neurons and connections. Each neuron opens its row of the matrix.', 'Neurones i connexions. Cada neurona obre la seva fila de la matriu.')}>
      {edges.map(e => {
        const lit = hot === null ? null : hot === `${e.k + 1}-${e.i}` || hot === `${e.k}-${e.j}`
        return <line key={e.id} x1={x(e.k) + 13} y1={y(e.k, e.j)} x2={x(e.k + 1) - 13} y2={y(e.k + 1, e.i)}
          className={e.mod ? 'mod' : e.v < 0 ? 'neg' : 'pos'} strokeDasharray={e.v < 0 ? '6 4' : undefined}
          strokeWidth={0.6 + (Number.isFinite(e.v) ? 4 * Math.abs(e.v) / max : 0) + (e.mod ? 1.2 : 0)}
          opacity={lit === null ? (e.mod ? 1 : 0.55) : lit ? 1 : 0.07}>
          <title>{t(`${e.l.name}, neuron ${first[e.k + 1] + e.i + 1}, weight from ${inputName(model, e.l, first[e.k] + e.j)}: ${fmt(e.v)}`, `${e.l.name}, neurona ${first[e.k + 1] + e.i + 1}, pes de ${inputName(model, e.l, first[e.k] + e.j)}: ${fmt(e.v)}`)}</title>
        </line>
      })}
      {sizes.map((n, c) => Array.from({ length: n }, (_, i) => {
        const id = `${c}-${i}`, l = c ? parts[c - 1].l : null, at = first[c] + i
        const over = { onMouseEnter: () => setHot(id), onMouseLeave: () => setHot(null), onFocus: (e: FocusEvent) => { if (e.currentTarget.matches(':focus-visible')) setHot(id) }, onBlur: () => setHot(null) }
        const name = !l && parts[0].l.id === layers[0].id ? inputs[at] ?? at + 1 : at + 1
        const text = <text x={x(c)} y={y(c, i) + 4.5} textAnchor="middle" data-long={String(name).length > 3 || undefined}>{name}</text>
        if (!l) return <g key={id} {...over} className="node in"><circle cx={x(c)} cy={y(c, i)} r="13" />{text}</g>
        const bias = paramIn(l, 'bias'), mod = !!bias && changed.has(bias.name, [at])
        return (
          <g key={id} {...over} className="node" data-first={(c === 1 && i === 0) || undefined} data-mod={mod} data-selected={!zoom && l.id === layer} role="button" tabIndex={0}
            aria-label={t(`${l.name}, neuron ${at + 1}${mod ? ', bias changed' : ''}. Open the matrix.`, `${l.name}, neurona ${at + 1}${mod ? ', biaix canviat' : ''}. Obre la matriu.`)}
            onClick={() => onOpen(l, at)}
            onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onOpen(l, at) } }}>
            <circle cx={x(c)} cy={y(c, i)} r="13" />{text}
          </g>
        )
      }))}
    </svg>
  )
}

export function WeightLegend() {
  return <>
    <li><svg width="28" height="8" aria-hidden><line x1="0" x2="28" y1="4" y2="4" className="pos" strokeWidth="2.5" /></svg>{t('Positive weight', 'Pes positiu')}</li>
    <li><svg width="28" height="8" aria-hidden><line x1="0" x2="28" y1="4" y2="4" className="neg" strokeWidth="2.5" strokeDasharray="5 3" /></svg>{t('Negative weight', 'Pes negatiu')}</li>
    <li>{t('The thicker, the larger the absolute value', 'Més gruix, més valor absolut')}</li>
  </>
}
