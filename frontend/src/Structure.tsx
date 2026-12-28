import { ArrowRight, Pencil } from 'lucide-react'
import { useState } from 'react'
import { type DraftOp, type Layer, type Model } from './api'
import Blocks, { everyNeuron, type At } from './Blocks'
import { grouped, t } from './i18n'
import { activationOf, assumedNote, changedIn, de, plural, sizeOf, type Changed, type Draft } from './model'
import Network, { WeightLegend, whole } from './Network'


interface Props {
  model: Model; version: string; draft: Draft; changed: Changed; against: string | null
  onAdd: (ops: DraftOp[]) => void
  layer: string; onSelect: (l: Layer) => void; onOpen: (l: Layer, row?: number) => void
  at: At; onAt: (a: At) => void
}

export default function Structure({ model, version, draft, changed, against, layer, onSelect, onOpen, at, onAt, onAdd }: Props) {
  const { layers, inputs, params, note } = model.structure
  const small = everyNeuron(model)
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
      {small && layers.some(l => l.activation && l.source === 'assumed') && <p className="muted small">{assumedNote()}</p>}
      {!layers.length ? <p className="note">{t('This model has no layers to show.', 'Aquest model no té capes per mostrar.')}</p>
        : small ? <div className="diagram" data-network={open}>
        <div className="layers" style={cols}>
          <div className="layer input">
            <strong>{t('Input', 'Entrada')}</strong>
            <span>{inputs.length || layers[0].inputs} {t('values', 'valors')}{inputs.length > 0 && `: ${inputs.join(', ')}`}</span>
          </div>
          {layers.map(l => {
            const n = changedIn(l, changed)
            return (
              <div key={l.id} className="layer" data-selected={layer === l.id}>
                <ArrowRight className="flow" size={16} aria-hidden />
                <button className="layer-main" aria-pressed={layer === l.id} onClick={() => onSelect(l)} onDoubleClick={() => onOpen(l)}>
                  <strong>{l.name}</strong>
                  <span>{l.type}, {sizeOf(l)}</span>
                  <span>{l.size} {t('parameters', 'paràmetres')}</span>
                  {l.activation && <span>{t('Activation', 'Activació')} {activationOf(l)}</span>}
                </button>
                {n > 0 && <span className="badge"><Pencil size={12} aria-hidden />{t(plural(n, 'weight changed', 'weights changed'), plural(n, 'pes canviat', 'pesos canviats'))}</span>}
                <button className="link" onClick={() => onOpen(l)}>{t('Open the matrix', 'Obre la matriu')}<span className="sr"> {t('of', 'de')} {l.name}</span></button>
              </div>
            )
          })}
        </div>
        {open && <Network {...{ model, version, draft, changed, layer, onOpen }} parts={layers.map(whole)} />}
      </div> : <Blocks {...{ model, version, draft, changed, layer, at, onAt, onSelect, onOpen, onAdd }} />}
      <ul className="legend">
        {small && open && <WeightLegend />}
        {against && <li><svg width="28" height="8" aria-hidden><line x1="0" x2="28" y1="4" y2="4" className="mod" strokeWidth="4" /></svg>{t(`Changed from ${against}`, `Canviat respecte ${de(against)}`)}</li>}
      </ul>
    </div>
  )
}
