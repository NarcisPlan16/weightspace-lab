import { ChevronLeft, ChevronRight } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { call, matrixSlice, type DraftOp, type Layer, type Model, type Param, type Slice } from './api'
import ByHand, { layerTargets, neuronsOf } from './ByHand'
import Example from './Example'
import { decimal, t } from './i18n'
import { activationOf, assumedNote, capital, differs, fmt, inputName, key, mainParam, matrixOf, paramTitle, parseNumber, sizeOf, valueAt, valueName, words, type Changed, type Draft } from './model'
import { range } from './Network'
import { ParamNotes, SlicePicker, sliceOf, useSlices } from './Slices'

interface Props {
  model: Model; version: string; layer: Layer; draft: Draft; changed: Changed; focusRow: number | null
  onAdd: (ops: DraftOp[]) => void
  onEdit: (c: { param: string; index: number[]; before: number }, after: number) => void
}

/** A value as it is typed. One that is not finite cannot be: it leaves the field empty. */
const written = (x: number) => Number.isFinite(x) ? decimal(String(Number(x.toFixed(5)))) : ''

export default function Matrix(p: Props) {
  const { layer, model } = p
  const slices = useSlices(model)
  const activation = activationOf(layer)
  return (
    <div className="pane">
      <div className="pane-head">
        <div>
          <h2>{layer.name}</h2>
          <p className="muted">{[layer.type, sizeOf(layer), activation && `${t('activation', 'activació')} ${activation}`].filter(Boolean).join(', ')}. {
            layer.params.some(x => !x.buffer) ? t('Double-click or press Enter to edit a weight.', 'Fes doble clic o prem Retorn per editar un pes.')
              : !layer.params.length && t('This layer has no parameters of its own.', 'Aquesta capa no té paràmetres propis.')}</p>
          {activation && layer.source === 'assumed' && <p className="muted small">{assumedNote()}</p>}
        </div>
      </div>
      {model.can.inspect && <Example key={`${model.name} ${p.version} ${layer.id}`} model={model} version={p.version} layer={layer} row={p.focusRow} />}
      <ByHand key={layer.id} name={layer.name} targets={layerTargets(layer)} layer={layer} neurons={neuronsOf(layer)} onAdd={p.onAdd} />
      <div className="matrices">
        {layer.params.map(x => <Grid key={model.name + p.version + x.name} {...p} param={x} slice={sliceOf(slices, x).join()} title={paramTitle(x.role)} main={x === mainParam(layer)}
          cols={x.shape.length < 2 ? () => valueName(x.role) : x.role === 'weight' ? j => inputName(model, layer, j) : j => `${j + 1}`} />)}
      </div>
    </div>
  )
}

type GridProps = Props & { param: Param; slice: string; title: string; main: boolean; cols: (j: number) => string }

function Grid({ model, version, layer, draft, changed, focusRow, onEdit, param: p, slice, title, main, cols }: GridProps) {
  const param = p.name, vector = p.shape.length < 2, readOnly = !!p.buffer
  const [at, setAt] = useState<[number, number]>([0, 0])
  // The window on screen, with the slice it is from: a value is never edited under another one while the next loads.
  const [got, setGot] = useState<{ s: Slice; slice: string } | null>(null)
  const s = got?.s ?? null
  const [error, setError] = useState('')
  const [cur, setCur] = useState<[number, number]>([0, 0])
  const [edit, setEdit] = useState<string | null>(null)
  const [whole, setWhole] = useState(false)
  const [bad, setBad] = useState(false)
  const table = useRef<HTMLTableElement>(null)
  const refocus = useRef(false)

  useEffect(() => {
    let live = true
    call<Slice>(`/models/${model.name}/versions/${version}/params/${param}?row=${at[0]}&col=${at[1]}${slice && `&at=${slice}`}`)
      .then(r => { if (live) { setGot({ s: r, slice }); setError('') } }, e => live && setError(e.message))
    return () => { live = false }
  }, [model.name, version, param, at, slice])
  const rest = got?.slice ? got.slice.split(',').map(Number) : []
  // The values of a proposed matrix come apart. Until then its cells show no number.
  const ref = matrixOf(draft.ops, param)
  const [, redraw] = useState(0)
  const [missing, setMissing] = useState('')
  useEffect(() => {
    if (!ref || !s) return
    let live = true
    setMissing('')
    matrixSlice(model.name, ref, s.row, s.col, rest).then(() => live && redraw(n => n + 1), e => live && setMissing(e.message))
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

  const picker = <SlicePicker model={model} layer={layer} param={p} changed={changed} />
  if (error) return <section className="matrix">{picker}<p className="error" role="alert">{error}</p></section>
  if (!s) return <div className="skeleton grid" aria-hidden />
  const [R, C] = s.shape, nr = s.values.length, nc = s.values[0].length
  const byKey = new Map(draft.changes.map(c => [key(c), c]))
  /** The value a cell has with the patch: its own change or what the operations make of it. */
  const patched = (i: number, j: number) => {
    const c = byKey.get(key({ param, index: index(i, j) }))
    return c ? (c.on ? c.after : s.values[i][j]) : valueAt(draft.ops, param, index(i, j), s.values[i][j])
  }
  const index = (i: number, j: number) => vector ? [s.row + i] : [s.row + i, s.col + j, ...rest]
  const move = (i: number, j: number) => { refocus.current = true; setCur([Math.max(0, Math.min(nr - 1, i)), Math.max(0, Math.min(nc - 1, j))]) }
  const begin = (i: number, j: number, text?: string) => {
    const shown = byKey.get(key({ param, index: index(i, j) }))?.after ?? patched(i, j)
    if (readOnly || shown === undefined) return
    setCur([i, j]); setBad(false); setWhole(text === undefined)
    setEdit(text ?? written(shown))
  }
  const commit = (viaKey: boolean) => {
    if (edit === null) return
    const [i, j] = cur, c = byKey.get(key({ param, index: index(i, j) }))
    const shown = c?.after ?? patched(i, j)!
    // A matrix may have values beyond what can be typed: leaving one as it was is not an error.
    if (edit === written(shown)) { setEdit(null); setBad(false); refocus.current = viaKey; return }
    const n = parseNumber(edit)
    if (n === null) { if (viaKey) setBad(true); else { setEdit(null); setBad(false) } return }
    if (n !== Number(shown.toFixed(5))) onEdit({ param, index: index(i, j), before: s.values[i][j] }, n)
    setEdit(null); setBad(false); refocus.current = viaKey
  }
  const errId = `err-${param}`
  return (
    <section className="matrix">
      <h3>{title} <span className="muted">{p.shape.length > 2 ? p.shape.join(' × ') : vector ? R : `${R} × ${C}`}</span></h3>
      <ParamNotes param={p} />
      {picker}
      {(R > s.window || C > s.window) && (
        <div className="window">
          <span>{range('row', s.row, s.row + nr, layer)} {t('of', 'de')} {R}, {range('col', s.col, s.col + nc, layer).toLowerCase()} {t('of', 'de')} {C}</span>
          <button className="icon" aria-label={t('Previous rows', 'Files anteriors')} disabled={!s.row} onClick={() => setAt([s.row - s.window, s.col])}><ChevronLeft size={16} className="up" /></button>
          <button className="icon" aria-label={t('Next rows', 'Files següents')} disabled={s.row + nr >= R} onClick={() => setAt([s.row + s.window, s.col])}><ChevronRight size={16} className="up" /></button>
          <button className="icon" aria-label={t('Previous columns', 'Columnes anteriors')} disabled={!s.col} onClick={() => setAt([s.row, s.col - s.window])}><ChevronLeft size={16} /></button>
          <button className="icon" aria-label={t('Next columns', 'Columnes següents')} disabled={s.col + nc >= C} onClick={() => setAt([s.row, s.col + s.window])}><ChevronRight size={16} /></button>
        </div>
      )}
      {ref && missing && <p className="error" role="alert">{missing}</p>}
      <div className="scroll">
        <table ref={table} role="grid" aria-readonly={readOnly || undefined} aria-label={t(`${title} of ${layer.name}`, `${title} de ${layer.name}`)}>
          <thead><tr><th scope="col">{capital(words(layer).row)}</th>{s.values[0].map((_, j) => <th scope="col" key={j}>{cols(s.col + j)}</th>)}</tr></thead>
          <tbody>
            {s.values.map((row, i) => (
              <tr key={i} data-focus={focusRow === s.row + i}>
                <th scope="row">{s.row + i + 1}</th>
                {row.map((v0, j) => {
                  const c = byKey.get(key({ param, index: index(i, j) }))
                  const v = patched(i, j), byOp = !c && v !== undefined && differs(v, v0), here = cur[0] === i && cur[1] === j, editing = here && edit !== null
                  const tint = Number.isFinite(v0) ? Math.round(34 * Math.abs(v0) / (s.max || 1)) : 0
                  return (
                    <td key={j} tabIndex={here && !editing ? 0 : -1} aria-readonly={readOnly || undefined} data-state={c ? (c.on ? 'on' : 'off') : byOp ? 'on' : undefined}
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
                        ? <input autoFocus onFocus={e => whole && e.target.select()} value={edit!} inputMode="decimal" aria-label={t(`New value, ${words(layer).row} ${s.row + i + 1}, ${cols(s.col + j)}`, `Valor nou, ${words(layer).row} ${s.row + i + 1}, ${cols(s.col + j)}`)}
                            aria-invalid={bad} aria-describedby={errId} onChange={e => { setEdit(e.target.value); setBad(false) }}
                            onBlur={() => commit(false)}
                            onKeyDown={e => {
                              if (e.key === 'Enter') { e.preventDefault(); e.stopPropagation(); commit(true) }
                              if (e.key === 'Escape') { e.stopPropagation(); refocus.current = true; setEdit(null); setBad(false) }
                            }} />
                        : <>{v === undefined ? '…' : fmt(v)}{byOp && <small><span className="sr">{t('before', 'abans')} </span><s>{fmt(v0)}</s></small>}{c && <small>{c.on ? <><span className="sr">{t('before', 'abans')} </span><s>{fmt(v0)}</s></> : `${t('out', 'fora')}: ${fmt(c.after)}`}</small>}</>}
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
