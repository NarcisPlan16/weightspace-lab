import { ChevronLeft, ChevronRight } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { call, type DraftChange, type Layer, type Model, type Slice } from './api'
import { decimal, t } from './i18n'
import { fmt, inputName, key, parseNumber } from './model'

interface Props {
  model: Model; version: string; layer: Layer; draft: DraftChange[]; focusRow: number | null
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
      <div className="matrices">
        <Grid key={model.name + p.version + layer.weight} {...p} param={layer.weight} title={t('Weights', 'Pesos')} cols={j => inputName(model, layer, j)} />
        <Grid key={model.name + p.version + layer.bias} {...p} param={layer.bias} title={t('Biases', 'Biaixos')} cols={() => t('bias', 'biaix')} />
      </div>
    </div>
  )
}

function Grid({ model, version, layer, draft, focusRow, onEdit, param, title, cols }: Props & { param: string; title: string; cols: (j: number) => string }) {
  const bias = param === layer.bias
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
  useEffect(() => {
    if (focusRow === null || !s) return
    if (focusRow < s.row || focusRow >= s.row + s.window) { setAt([Math.floor(focusRow / s.window) * s.window, 0]); return }
    setCur([focusRow - s.row, 0])
    if (!bias) refocus.current = true
  }, [focusRow, s, bias])
  useEffect(() => {
    if (!refocus.current || edit !== null) return
    refocus.current = false
    table.current?.querySelector<HTMLElement>('td[tabindex="0"]')?.focus()
  })

  if (error) return <p className="error" role="alert">{error}</p>
  if (!s) return <div className="skeleton grid" aria-hidden />
  const [R, C] = s.shape, nr = s.values.length, nc = s.values[0].length
  const byKey = new Map(draft.map(c => [key(c), c]))
  const index = (i: number, j: number) => bias ? [s.row + i] : [s.row + i, s.col + j]
  const move = (i: number, j: number) => { refocus.current = true; setCur([Math.max(0, Math.min(nr - 1, i)), Math.max(0, Math.min(nc - 1, j))]) }
  const begin = (i: number, j: number, text?: string) => {
    const c = byKey.get(key({ param, index: index(i, j) }))
    setCur([i, j]); setBad(false); setWhole(text === undefined)
    setEdit(text ?? decimal(String(Number((c?.after ?? s.values[i][j]).toFixed(5)))))
  }
  const commit = (viaKey: boolean) => {
    if (edit === null) return
    const n = parseNumber(edit)
    if (n === null) { if (viaKey) setBad(true); else { setEdit(null); setBad(false) } return }
    const [i, j] = cur, c = byKey.get(key({ param, index: index(i, j) }))
    const shown = c?.after ?? s.values[i][j]
    if (n !== Number(shown.toFixed(5))) onEdit({ param, index: index(i, j), before: s.values[i][j] }, n)
    setEdit(null); setBad(false); refocus.current = viaKey
  }
  const errId = `err-${param}`
  return (
    <section className="matrix">
      <h3>{title} <span className="muted">{bias ? R : `${R} × ${C}`}</span></h3>
      {(R > s.window || C > s.window) && (
        <div className="window">
          <span>{t(`Rows ${s.row + 1}–${s.row + nr} of ${R}, columns ${s.col + 1}–${s.col + nc} of ${C}`, `Files ${s.row + 1}–${s.row + nr} de ${R}, columnes ${s.col + 1}–${s.col + nc} de ${C}`)}</span>
          <button className="icon" aria-label={t('Previous rows', 'Files anteriors')} disabled={!s.row} onClick={() => setAt([s.row - s.window, s.col])}><ChevronLeft size={16} className="up" /></button>
          <button className="icon" aria-label={t('Next rows', 'Files següents')} disabled={s.row + nr >= R} onClick={() => setAt([s.row + s.window, s.col])}><ChevronRight size={16} className="up" /></button>
          <button className="icon" aria-label={t('Previous columns', 'Columnes anteriors')} disabled={!s.col} onClick={() => setAt([s.row, s.col - s.window])}><ChevronLeft size={16} /></button>
          <button className="icon" aria-label={t('Next columns', 'Columnes següents')} disabled={s.col + nc >= C} onClick={() => setAt([s.row, s.col + s.window])}><ChevronRight size={16} /></button>
        </div>
      )}
      <div className="scroll">
        <table ref={table} role="grid" aria-label={t(`${title} of ${layer.name}`, `${title} de ${layer.name}`)}>
          <thead><tr><th scope="col">{t('Neuron', 'Neurona')}</th>{s.values[0].map((_, j) => <th scope="col" key={j}>{cols(s.col + j)}</th>)}</tr></thead>
          <tbody>
            {s.values.map((row, i) => (
              <tr key={i} data-focus={focusRow === s.row + i}>
                <th scope="row">{s.row + i + 1}</th>
                {row.map((v0, j) => {
                  const c = byKey.get(key({ param, index: index(i, j) }))
                  const v = c?.on ? c.after : v0, here = cur[0] === i && cur[1] === j, editing = here && edit !== null
                  const tint = Math.round(34 * Math.abs(v0) / (s.max || 1))
                  return (
                    <td key={j} tabIndex={here && !editing ? 0 : -1} data-state={c ? (c.on ? 'on' : 'off') : undefined}
                      style={c?.on ? undefined : { background: `color-mix(in oklab, var(${v0 < 0 ? '--c0' : '--c1'}) ${tint}%, var(--surface))` }}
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
                        : <>{fmt(v)}{c && <small>{c.on ? <><span className="sr">{t('before', 'abans')} </span><s>{fmt(v0)}</s></> : `${t('out', 'fora')}: ${fmt(c.after)}`}</small>}</>}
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
