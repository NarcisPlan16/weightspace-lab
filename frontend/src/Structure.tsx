import { ArrowRight, Pencil } from 'lucide-react'
import { useEffect, useState } from 'react'
import { call, type DraftChange, type Layer, type Model, type Slice } from './api'
import { t } from './i18n'
import { de, fmt, inputName, key, plural } from './model'

const SMALL = 24

interface Props {
  model: Model; version: string; draft: DraftChange[]; changed: Map<string, string>; against: string | null
  layer: string; onSelect: (l: Layer) => void; onOpen: (l: Layer, row?: number) => void
}

export function changedIn(l: Layer, changed: Map<string, string>) {
  let n = 0
  for (const p of changed.values()) if (p === l.weight || p === l.bias) n++
  return n
}

export default function Structure({ model, version, draft, changed, against, layer, onSelect, onOpen }: Props) {
  const { layers, inputs, params, note } = model.structure
  const small = Math.max(inputs.length, ...layers.map(l => l.outputs)) <= SMALL
  const [open, setOpen] = useState(true)
  const cols = { gridTemplateColumns: `repeat(${layers.length + 1}, minmax(0, 1fr))` }
  return (
    <div className="pane structure">
      <div className="pane-head">
        <div>
          <h2 className="sr">{t('Structure', 'Estructura')}</h2>
          <p className="muted">{t(`${plural(layers.length, 'layer', 'layers')} and ${params} parameters.`, `${plural(layers.length, 'capa', 'capes')} i ${params} paràmetres.`)} {note}</p>
        </div>
        {small && <label className="check"><input type="checkbox" checked={open} onChange={e => setOpen(e.target.checked)} />{t('Neurons and connections', 'Neurones i connexions')}</label>}
      </div>
      <div className="diagram" data-network={small && open}>
        <div className="layers" style={cols}>
          <div className="layer input">
            <strong>{t('Input', 'Entrada')}</strong>
            <span>{inputs.length} {t('values', 'valors')}: {inputs.join(', ')}</span>
          </div>
          {layers.map(l => {
            const n = changedIn(l, changed)
            return (
              <div key={l.id} className="layer" data-selected={layer === l.id}>
                <ArrowRight className="flow" size={16} aria-hidden />
                <button className="layer-main" aria-pressed={layer === l.id} onClick={() => onSelect(l)} onDoubleClick={() => onOpen(l)}>
                  <strong>{l.name}</strong>
                  <span>{l.type}, {l.inputs} → {l.outputs}</span>
                  <span>{l.params} {t('parameters', 'paràmetres')}</span>
                  <span>{t('Activation', 'Activació')} {l.activation}</span>
                </button>
                {n > 0 && <span className="badge"><Pencil size={12} aria-hidden />{t(plural(n, 'weight changed', 'weights changed'), plural(n, 'pes canviat', 'pesos canviats'))}</span>}
                <button className="link" onClick={() => onOpen(l)}>{t('Open the matrix', 'Obre la matriu')}<span className="sr"> {t('of', 'de')} {l.name}</span></button>
              </div>
            )
          })}
        </div>
        {small && open && <Network {...{ model, version, draft, changed, layer, onOpen }} />}
      </div>
      <ul className="legend">
        {small && open && <>
          <li><svg width="28" height="8" aria-hidden><line x1="0" x2="28" y1="4" y2="4" className="pos" strokeWidth="2.5" /></svg>{t('Positive weight', 'Pes positiu')}</li>
          <li><svg width="28" height="8" aria-hidden><line x1="0" x2="28" y1="4" y2="4" className="neg" strokeWidth="2.5" strokeDasharray="5 3" /></svg>{t('Negative weight', 'Pes negatiu')}</li>
          <li>{t('The thicker, the larger the absolute value', 'Més gruix, més valor absolut')}</li>
        </>}
        {against && <li><svg width="28" height="8" aria-hidden><line x1="0" x2="28" y1="4" y2="4" className="mod" strokeWidth="4" /></svg>{t(`Changed from ${against}`, `Canviat respecte ${de(against)}`)}</li>}
      </ul>
    </div>
  )
}

function Network({ model, version, draft, changed, layer, onOpen }: Pick<Props, 'model' | 'version' | 'draft' | 'changed' | 'layer' | 'onOpen'>) {
  const { layers, inputs } = model.structure
  const [w, setW] = useState<Record<string, number[][]> | null>(null)
  const [error, setError] = useState('')
  const [hot, setHot] = useState<string | null>(null)
  useEffect(() => {
    let live = true
    setError('')
    Promise.all(layers.map(l => call<Slice>(`/models/${model.name}/versions/${version}/params/${l.weight}`)))
      .then(s => live && setW(Object.fromEntries(layers.map((l, i) => [l.weight, s[i].values]))), e => live && setError(e.message))
    return () => { live = false }
  }, [model.name, version, layers])
  if (error) return <p className="error" role="alert">{error}</p>
  if (!w) return <div className="skeleton net" aria-hidden />

  const sizes = [inputs.length, ...layers.map(l => l.outputs)]
  const W = 1000, gap = Math.min(46, 420 / Math.max(...sizes)), H = gap * Math.max(...sizes) + 20
  const x = (c: number) => (c + 0.5) * W / sizes.length
  const y = (c: number, i: number) => H / 2 + (i - (sizes[c] - 1) / 2) * gap
  const drafted = new Map(draft.filter(c => c.on).map(c => [key(c), c.after]))
  const max = Math.max(...Object.values(w).flat(2).map(Math.abs), 0.001)
  const edges = layers.flatMap((l, k) => w[l.weight].flatMap((r, i) => r.map((v0, j) => {
    const id = key({ param: l.weight, index: [i, j] })
    return { id, k, i, j, v: drafted.get(id) ?? v0, mod: changed.has(id), l }
  })))
  edges.sort((a, b) => Number(a.mod) - Number(b.mod))
  return (
    <svg className="net" viewBox={`0 0 ${W} ${H}`} role="group" aria-label={t('Neurons and connections. Each neuron opens its row of the matrix.', 'Neurones i connexions. Cada neurona obre la seva fila de la matriu.')}>
      {edges.map(e => {
        const lit = hot === null ? null : hot === `${e.k + 1}-${e.i}` || hot === `${e.k}-${e.j}`
        return <line key={e.id} x1={x(e.k) + 13} y1={y(e.k, e.j)} x2={x(e.k + 1) - 13} y2={y(e.k + 1, e.i)}
          className={e.mod ? 'mod' : e.v < 0 ? 'neg' : 'pos'} strokeDasharray={e.v < 0 ? '6 4' : undefined}
          strokeWidth={0.6 + 4 * Math.abs(e.v) / max + (e.mod ? 1.2 : 0)}
          opacity={lit === null ? (e.mod ? 1 : 0.55) : lit ? 1 : 0.07}>
          <title>{t(`${e.l.name}, neuron ${e.i + 1}, weight from ${inputName(model, e.l, e.j)}: ${fmt(e.v)}`, `${e.l.name}, neurona ${e.i + 1}, pes de ${inputName(model, e.l, e.j)}: ${fmt(e.v)}`)}</title>
        </line>
      })}
      {sizes.map((n, c) => Array.from({ length: n }, (_, i) => {
        const id = `${c}-${i}`, l = layers[c - 1]
        const over = { onMouseEnter: () => setHot(id), onMouseLeave: () => setHot(null), onFocus: () => setHot(id), onBlur: () => setHot(null) }
        const text = <text x={x(c)} y={y(c, i) + 4.5} textAnchor="middle">{c ? i + 1 : inputs[i]}</text>
        if (!l) return <g key={id} {...over} className="node in"><circle cx={x(c)} cy={y(c, i)} r="13" />{text}</g>
        const mod = changed.has(key({ param: l.bias, index: [i] }))
        return (
          <g key={id} {...over} className="node" data-mod={mod} data-selected={l.id === layer} role="button" tabIndex={0}
            aria-label={t(`${l.name}, neuron ${i + 1}${mod ? ', bias changed' : ''}. Open the matrix.`, `${l.name}, neurona ${i + 1}${mod ? ', biaix canviat' : ''}. Obre la matriu.`)}
            onClick={() => onOpen(l, i)}
            onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onOpen(l, i) } }}>
            <circle cx={x(c)} cy={y(c, i)} r="13" />{text}
          </g>
        )
      }))}
    </svg>
  )
}
