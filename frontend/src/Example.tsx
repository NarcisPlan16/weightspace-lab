import { ChevronLeft, ChevronRight } from 'lucide-react'
import { useEffect, useState } from 'react'
import { call, type Layer, type Model, type NeuronValues } from './api'
import { t } from './i18n'
import { capital, words } from './model'
import { num } from './views/common'

/** A figure of the example. One that is not finite comes as a word, and a class may be one too. */
const written = (x: unknown): string => typeof x === 'number' ? num(x) : Array.isArray(x) ? x.map(written).join(t(', ', '; ')) : String(x)
const SHOWN = 8

/** A short list, with the rest folded. */
function Values({ values, names }: { values: unknown; names?: string[] }) {
  if (!Array.isArray(values)) return <>{written(values)}</>
  const each = values.map((x, i) => `${names?.[i] ? `${names[i]} = ` : ''}${written(x)}`)
  return <>{each.slice(0, SHOWN).join(t(', ', '; '))}{each.length > SHOWN && <details>
    <summary>{t(`${each.length - SHOWN} more`, `${each.length - SHOWN} més`)}</summary>{each.slice(SHOWN).join(t(', ', '; '))}</details>}</>
}

interface Props { model: Model; version: string; layer: Layer; row: number | null }

/** What one neuron gives on one validation example. Nothing is asked until it is opened. */
export default function Example({ model, version, layer, row }: Props) {
  const [open, setOpen] = useState(false)
  const [neuron, setNeuron] = useState(String((row ?? 0) + 1))
  const [example, setExample] = useState('1')
  const [got, setGot] = useState<{ of: number; v: NeuronValues } | null>(null)
  const [error, setError] = useState('')
  const w = words(layer), id = Number(example) - 1, count = got?.v.count
  const valid = Number.isInteger(id) && id >= 0 && (count === undefined || id < count)
  useEffect(() => { if (row !== null) setNeuron(String(row + 1)) }, [row])
  useEffect(() => {
    if (!open || !valid) return
    let live = true
    setError('')
    call<NeuronValues>(`/models/${model.name}/versions/${version}/neurons?layer=${encodeURIComponent(layer.id)}&id=${id}`)
      .then(v => live && setGot({ of: id, v }), e => live && setError(e.message))
    return () => { live = false }
  }, [open, id, valid])

  // What was asked for before is never shown as if it were the new one.
  const v = got && got.of === id ? got.v : null
  const n = Number(neuron) - 1, there = v && Number.isInteger(n) && n >= 0 && n < v.values.length
  const step = (d: number) => setExample(String(Math.min(count ?? Infinity, Math.max(1, (valid ? id + 1 : 1) + d))))
  return (
    <details className="example" onToggle={e => setOpen(e.currentTarget.open)}>
      <summary>{t(`See ${w.a} on one example`, `Mira ${w.a} amb un exemple`)}</summary>
      {open && <div className="example-body">
        <form onSubmit={e => e.preventDefault()}>
          <label>{capital(w.row)}<input type="number" min={1} max={got?.v.values.length} value={neuron} onChange={e => setNeuron(e.target.value)} /></label>
          <label>{count === undefined ? t('Validation example', 'Exemple de validació') : t(`Validation example, of ${count}`, `Exemple de validació, de ${count}`)}
            <span className="stepper">
              <button type="button" className="icon" aria-label={t('Previous example', 'Exemple anterior')} disabled={id <= 0} onClick={() => step(-1)}><ChevronLeft size={16} /></button>
              <input type="number" min={1} max={count} value={example} onChange={e => setExample(e.target.value)} />
              <button type="button" className="icon" aria-label={t('Next example', 'Exemple següent')} disabled={count !== undefined && id >= count - 1} onClick={() => step(1)}><ChevronRight size={16} /></button>
            </span>
          </label>
        </form>
        <div aria-live="polite">
          {!valid ? <p className="error">{count === undefined ? t('Enter the number of an example, from 1.', "Escriu el número d'un exemple, a partir d'1.")
              : t(`Enter an example between 1 and ${count}.`, `Escriu un exemple entre 1 i ${count}.`)}</p>
            : error ? <p className="error">{error}</p>
            : !v ? <p className="working">{t('Computing…', 'Calculant…')}</p>
            : there ? <p className="neuron-value">{t(`${capital(w.row)} ${n + 1}, value on this example: `, `${capital(w.row)} ${n + 1}, valor amb aquest exemple: `)}<strong>{written(v.values[n])}</strong></p>
            : <p className="error">{t(`Enter a number between 1 and ${v.values.length}.`, `Escriu un número entre 1 i ${v.values.length}.`)}</p>}
        </div>
        {v && !error && valid && <dl>
          <dt>{t('Input', 'Entrada')}</dt><dd>{v.input === null ? t('Too large to be shown here.', 'Massa gran per mostrar-la aquí.') : <Values values={v.input} names={model.structure.inputs} />}</dd>
          {v.target != null && <><dt>{t('Target', 'Objectiu')}</dt><dd><Values values={v.target} /></dd></>}
          <dt>{t('Output', 'Sortida')}</dt><dd><Values values={v.output} /></dd>
        </dl>}
        <p className="muted small">{t('Computed with the saved weights of this version: the current patch is not included.', "Calculat amb els pesos desats d'aquesta versió: no inclou la millora actual.")}</p>
      </div>}
    </details>
  )
}
