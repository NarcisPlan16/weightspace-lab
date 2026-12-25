import { ArrowRight, Pencil } from 'lucide-react'
import { useState } from 'react'
import { type DraftChange, type Layer, type Model } from './api'
import Blocks, { type At } from './Blocks'
import { grouped, t } from './i18n'
import { de, plural } from './model'
import Network, { WeightLegend, whole } from './Network'

const NEURONS = 64, CONNECTIONS = 6000  // Beyond this, the model is seen by blocks.

interface Props {
  model: Model; version: string; draft: DraftChange[]; changed: Map<string, string>; against: string | null
  layer: string; onSelect: (l: Layer) => void; onOpen: (l: Layer, row?: number) => void
  at: At; onAt: (a: At) => void
}

function changedIn(l: Layer, changed: Map<string, string>) {
  let n = 0
  for (const p of changed.values()) if (p === l.weight || p === l.bias) n++
  return n
}

export default function Structure({ model, version, draft, changed, against, layer, onSelect, onOpen, at, onAt }: Props) {
  const { layers, inputs, params, note } = model.structure
  // Every neuron is only drawn for a small chain of layers.
  const small = inputs.length <= NEURONS && layers.every((l, i) => l.inputs <= NEURONS && l.outputs <= NEURONS && (!i || l.inputs === layers[i - 1].outputs))
    && layers.reduce((n, l) => n + l.inputs * l.outputs, 0) <= CONNECTIONS
  const [open, setOpen] = useState(true)
  const cols = { gridTemplateColumns: `repeat(${layers.length + 1}, minmax(0, 1fr))` }
  return (
    <div className="pane structure">
      <div className="pane-head">
        <div>
          <h2 className="sr">{t('Structure', 'Estructura')}</h2>
          <p className="muted">{t(`${plural(layers.length, 'layer', 'layers')} and ${grouped(params)} parameters.`, `${plural(layers.length, 'capa', 'capes')} i ${grouped(params)} paràmetres.`)} {note}</p>
        </div>
        {small && <label className="check"><input type="checkbox" checked={open} onChange={e => setOpen(e.target.checked)} />{t('Neurons and connections', 'Neurones i connexions')}</label>}
      </div>
      {small ? <div className="diagram" data-network={open}>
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
        {open && <Network {...{ model, version, draft, changed, layer, onOpen }} parts={layers.map(whole)} />}
      </div> : <Blocks {...{ model, version, draft, changed, layer, at, onAt, onSelect, onOpen }} />}
      <ul className="legend">
        {small && open && <WeightLegend />}
        {against && <li><svg width="28" height="8" aria-hidden><line x1="0" x2="28" y1="4" y2="4" className="mod" strokeWidth="4" /></svg>{t(`Changed from ${against}`, `Canviat respecte ${de(against)}`)}</li>}
      </ul>
    </div>
  )
}
