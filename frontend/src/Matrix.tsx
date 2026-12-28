import { ChevronLeft, ChevronRight } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { call, matrixSlice, type DraftOp, type Layer, type Model, type Slice } from './api'
import ByHand, { layerTargets, neuronsOf } from './ByHand'
import { decimal, t } from './i18n'
import { fmt, inputName, key, mainParam, matrixOf, paramTitle, parseNumber, valueAt, valueName, type Draft } from './model'
import { range } from './Network'

interface Props {
  model: Model; version: string; layer: Layer; draft: Draft; focusRow: number | null
  onAdd: (ops: DraftOp[]) => void
  onEdit: (c: { param: string; index: number[]; before: number }, after: number) => void
}

export default function Matrix(p: Props) {
  const { layer, model } = p
  return (
    <div className="pane">
      <div className="pane-head">
        <div>
          <h2>{layer.name}</h2>
          <p className="muted">{layer.type}, {layer.inputs} → {layer.outputs}, {t('activation', 'activació')} {layer.activation}. {t('Double-click or press Enter to edit a weight.', 'Fes doble clic o prem Retorn per editar un pes.')}</p>
        </div>
      </div>
      <ByHand key={layer.id} name={layer.name} targets={layerTargets(layer)} neurons={neuronsOf(layer)} onAdd={p.onAdd} />
      <div className="matrices">
        {layer.params.map(x => <Grid key={model.name + p.version + x.name} {...p} param={x.name} title={paramTitle(x.role)} vector={x.shape.length === 1} main={x === mainParam(layer)}
          cols={x.shape.length === 1 ? () => valueName(x.role) : x.role === 'weight' ? j => inputName(model, layer, j) : j => `${j + 1}`} />)}
      </div>
    </div>
  )
}

type GridProps = Props & { param: string; title: string; vector: boolean; main: boolean; cols: (j: number) => string }

function Grid({ model, version, layer, draft, focusRow, onEdit, param, title, vector, main, cols }: GridProps) {
  const [at, setAt] = useState<[number, number]>([0, 0])
  const [s, setS] = useState<Slice | null>(null)
  const [error, setError] = useState('')
  const [cur, setCur] = useState<[number, number]>([0, 0])
  const [edit, setEdit] = useState<string | null>(null)
  const [whole, setWhole] = useState(false)
  const [bad, setBad] = useState(false)
  const table = useRef<HTMLTableElement>(null)
  const refocus = useRef(false)

  useEffect(() => {
    let live = true
    call<Slice>(`/models/${model.name}/versions/${version}/params/${param}?row=${at[0]}&col=${at[1]}`)
      .then(r => { if (live) { setS(r); setError('') } }, e => live && setError(e.message))
    return () => { live = false }
  }, [model.name, version, param, at])
  // The values of a proposed matrix come apart. Until then its cells show no number.
  const ref = matrixOf(draft.ops, param)
  const [, redraw] = useState(0)
  const [missing, setMissing] = useState('')
  useEffect(() => {
    if (!ref || !s) return
    let live = true
    setMissing('')
    matrixSlice(model.name, ref, s.row, s.col).then(() => live && redraw(n => n + 1), e => live && setMissing(e.message))
    return () => { live = false }
  }, [model.name, ref, s])
  useEffect(() => {
    if (focusRow === null || !s) return
    if (focusRow < s.row || focusRow >= s.row + s.window) { setAt([Math.floor(focusRow / s.window) * s.window, 0]); return }
    setCur([focusRow - s.row, 0])
    if (main) refocus.current = true
  }, [focusRow, s, main])
  useEffect(() => {
    if (!refocus.current || edit !== null) return
    refocus.current = false
    table.current?.querySelector<HTMLElement>('td[tabindex="0"]')?.focus()
  })

  if (error) return <p className="error" role="alert">{error}</p>
  if (!s) return <div className="skeleton grid" aria-hidden />
  const [R, C] = s.shape, nr = s.values.length, nc = s.values[0].length
  const byKey = new Map(draft.changes.map(c => [key(c), c]))
  /** The value a cell has with the patch: its own change or what the operations make of it. */
  const patched = (i: number, j: number) => {
    const c = byKey.get(key({ param, index: index(i, j) }))
    return c ? (c.on ? c.after : s.values[i][j]) : valueAt(draft.ops, param, index(i, j), s.values[i][j])
  }
  const index = (i: number, j: number) => vector ? [s.row + i] : [s.row + i, s.col + j]
  const move = (i: number, j: number) => { refocus.current = true; setCur([Math.max(0, Math.min(nr - 1, i)), Math.max(0, Math.min(nc - 1, j))]) }
  const begin = (i: number, j: number, text?: string) => {
    if (Number.isNaN(patched(i, j))) return
    setCur([i, j]); setBad(false); setWhole(text === undefined)
    setEdit(text ?? decimal(String(Number((byKey.get(key({ param, index: index(i, j) }))?.after ?? patched(i, j)).toFixed(5)))))
  }
  const commit = (viaKey: boolean) => {
    if (edit === null) return
    const [i, j] = cur, c = byKey.get(key({ param, index: index(i, j) }))
    const shown = c?.after ?? patched(i, j)
    // A matrix may have values beyond what can be typed: leaving one as it was is not an error.
    if (edit === decimal(String(Number(shown.toFixed(5))))) { setEdit(null); setBad(false); refocus.current = viaKey; return }
    const n = parseNumber(edit)
    if (n === null) { if (viaKey) setBad(true); else { setEdit(null); setBad(false) } return }
    if (n !== Number(shown.toFixed(5))) onEdit({ param, index: index(i, j), before: s.values[i][j] }, n)
    setEdit(null); setBad(false); refocus.current = viaKey
  }
  const errId = `err-${param}`
  return (
    <section className="matrix">
      <h3>{title} <span className="muted">{vector ? R : `${R} × ${C}`}</span></h3>
      {(R > s.window || C > s.window) && (
        <div className="window">
          <span>{range('row', s.row, s.row + nr)} {t('of', 'de')} {R}, {range('col', s.col, s.col + nc).toLowerCase()} {t('of', 'de')} {C}</span>
          <button className="icon" aria-label={t('Previous rows', 'Files anteriors')} disabled={!s.row} onClick={() => setAt([s.row - s.window, s.col])}><ChevronLeft size={16} className="up" /></button>
          <button className="icon" aria-label={t('Next rows', 'Files següents')} disabled={s.row + nr >= R} onClick={() => setAt([s.row + s.window, s.col])}><ChevronRight size={16} className="up" /></button>
          <button className="icon" aria-label={t('Previous columns', 'Columnes anteriors')} disabled={!s.col} onClick={() => setAt([s.row, s.col - s.window])}><ChevronLeft size={16} /></button>
          <button className="icon" aria-label={t('Next columns', 'Columnes següents')} disabled={s.col + nc >= C} onClick={() => setAt([s.row, s.col + s.window])}><ChevronRight size={16} /></button>
        </div>
      )}
      {ref && missing && <p className="error" role="alert">{missing}</p>}
      <div className="scroll">
        <table ref={table} role="grid" aria-label={t(`${title} of ${layer.name}`, `${title} de ${layer.name}`)}>
          <thead><tr><th scope="col">{t('Neuron', 'Neurona')}</th>{s.values[0].map((_, j) => <th scope="col" key={j}>{cols(s.col + j)}</th>)}</tr></thead>
          <tbody>
            {s.values.map((row, i) => (
              <tr key={i} data-focus={focusRow === s.row + i}>
                <th scope="row">{s.row + i + 1}</th>
                {row.map((v0, j) => {
                  const c = byKey.get(key({ param, index: index(i, j) }))
                  const v = patched(i, j), waiting = Number.isNaN(v), byOp = !c && !waiting && v !== v0, here = cur[0] === i && cur[1] === j, editing = here && edit !== null
                  const tint = Math.round(34 * Math.abs(v0) / (s.max || 1))
                  return (
                    <td key={j} tabIndex={here && !editing ? 0 : -1} data-state={c ? (c.on ? 'on' : 'off') : byOp ? 'on' : undefined}
                      style={c?.on || byOp ? undefined : { background: `color-mix(in oklab, var(${v0 < 0 ? '--c0' : '--c1'}) ${tint}%, var(--surface))` }}
                      onFocus={() => { if (!editing && !here) setCur([i, j]) }} onDoubleClick={() => begin(i, j)}
                      onKeyDown={e => {
                        if (editing || e.ctrlKey || e.metaKey) return  // Ctrl+Enter evaluates, it does not edit.
                        const d = ({ ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] } as Record<string, number[]>)[e.key]
                        if (d) { e.preventDefault(); move(i + d[0], j + d[1]) }
                        else if (e.key === 'Home') { e.preventDefault(); move(i, 0) }
                        else if (e.key === 'End') { e.preventDefault(); move(i, nc - 1) }
                        else if (e.key === 'Enter' || e.key === 'F2') { e.preventDefault(); begin(i, j) }
                        else if (/^[\d,.\-]$/.test(e.key) && !e.ctrlKey && !e.metaKey) { e.preventDefault(); begin(i, j, e.key) }
                      }}>
                      {editing
                        ? <input autoFocus onFocus={e => whole && e.target.select()} value={edit!} inputMode="decimal" aria-label={t(`New value, neuron ${s.row + i + 1}, ${cols(s.col + j)}`, `Valor nou, neurona ${s.row + i + 1}, ${cols(s.col + j)}`)}
                            aria-invalid={bad} aria-describedby={errId} onChange={e => { setEdit(e.target.value); setBad(false) }}
                            onBlur={() => commit(false)}
                            onKeyDown={e => {
                              if (e.key === 'Enter') { e.preventDefault(); e.stopPropagation(); commit(true) }
                              if (e.key === 'Escape') { e.stopPropagation(); refocus.current = true; setEdit(null); setBad(false) }
                            }} />
                        : <>{waiting ? '…' : fmt(v)}{byOp && <small><span className="sr">{t('before', 'abans')} </span><s>{fmt(v0)}</s></small>}{c && <small>{c.on ? <><span className="sr">{t('before', 'abans')} </span><s>{fmt(v0)}</s></> : `${t('out', 'fora')}: ${fmt(c.after)}`}</small>}</>}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p id={errId} className="error" aria-live="polite">{bad ? t('Enter a number between −100 and 100, or press Esc to leave it as it was.', 'Escriu un número entre −100 i 100, o prem Esc per deixar-ho com estava.') : ''}</p>
    </section>
  )
}
