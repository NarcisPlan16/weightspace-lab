import { Plus, RotateCcw, TriangleAlert, X } from 'lucide-react'
import { HAND, START, whole, type ArchSettings } from './arch'

interface Props { s: ArchSettings; names: string[]; disabled: boolean; onChange: (s: ArchSettings) => void }

/** Els camps que només calen per demanar una arquitectura. */
export default function ArchFields({ s, names, disabled, onChange }: Props) {
  const set = (x: Partial<ArchSettings>) => onChange({ ...s, ...x })
  const field = (k: 'layers' | 'units' | 'params' | 'seeds' | 'steps' | 'patience' | 'delta' | 'held' | 'edits', text: string, hint?: string, off = false) => (
    <label>{text}<input inputMode={k === 'delta' ? 'decimal' : 'numeric'} value={s[k]} placeholder={hint} disabled={disabled || off} onChange={e => set({ [k]: e.target.value })} /></label>
  )
  const fixed = !s.patience.trim(), most = whole(s.params)
  const setLayer = (i: number, x: Partial<ArchSettings['hand'][0]>) => set({ hand: s.hand.map((l, j) => j === i ? { ...l, ...x } : l) })
  return <>
    <fieldset>
      <legend>Arquitectura</legend>
      <div className="segmented" role="group" aria-label="Què es vol de l'arquitectura">
        <button type="button" aria-pressed={s.objective === 'improve'} disabled={disabled} onClick={() => set({ objective: 'improve' })}>Millora l'actual</button>
        <button type="button" aria-pressed={s.objective === 'new'} disabled={disabled} onClick={() => set({ objective: 'new' })}>Fes-ne una de nova</button>
      </div>
      {s.objective === 'improve' ? <>
        <p className="muted small">L'LLM rep l'arquitectura i els seus errors, i proposa pocs canvis cada vegada.</p>
        <div className="stops">{field('edits', 'Canvis per ronda, com a màxim')}</div>
      </> : <>
        <div className="stops"><label>Base (opcional)
          <select value={s.source} disabled={disabled} onChange={e => set({ source: e.target.value })}>
            <option value="">Cap</option>
            {names.map(n => <option key={n} value={n}>{n}</option>)}
            <option value={HAND}>Escrita a mà</option>
          </select></label></div>
        <p className="muted small">{s.source ? "L'LLM rep la base com a referència i se'n pot allunyar. La proposta es compara amb la base." : "L'LLM no sap quina és l'arquitectura actual, però la proposta s'hi compara igualment."}</p>
        {s.source === HAND && <div className="hand" role="group" aria-label="Capes ocultes de la base">
          {s.hand.map((l, i) => <div key={i} className="hand-row">
            <span className="muted small">Capa {i + 1}</span>
            <input inputMode="numeric" aria-label={`Neurones de la capa ${i + 1}`} placeholder="Neurones" value={l.units} disabled={disabled} onChange={e => setLayer(i, { units: e.target.value })} />
            <input aria-label={`Activació de la capa ${i + 1}, nom o fórmula`} placeholder="tanh, gelu, x * sigmoid(x)…" maxLength={200} value={l.activation} disabled={disabled} onChange={e => setLayer(i, { activation: e.target.value })} />
            <button type="button" className="icon" aria-label={`Treu la capa ${i + 1}`} disabled={disabled} onClick={() => set({ hand: s.hand.filter((_, j) => j !== i) })}><X size={16} /></button>
          </div>)}
          {!s.hand.length && <p className="muted small">Sense capes ocultes: l'entrada va directa a la sortida.</p>}
          <button type="button" className="link" disabled={disabled} onClick={() => set({ hand: [...s.hand, { units: '8', activation: 'tanh' }] })}><Plus size={14} aria-hidden />Afegeix una capa</button>
        </div>}
      </>}
    </fieldset>
    <details className="settings">
      <summary>Mida màxima i entrenament <span className="muted small">{s.layers.trim() || 'sense límit de'} capes, {s.params.trim() || '1.000.000'} paràmetres, {s.seeds} llavors</span></summary>
      <fieldset>
        <legend>Mida màxima</legend>
        <div className="stops">{field('layers', 'Capes ocultes', 'Sense límit')}{field('units', 'Neurones per capa', 'Sense límit')}{field('params', 'Paràmetres', '1.000.000')}</div>
        {(!s.params.trim() || (most ?? 0) > 4000) && <p className="note">Un model de més de 4.000 paràmetres es podrà entrenar, desar i editar a mà, però no enviar a l'LLM perquè en canviï els pesos.</p>}
      </fieldset>
      <fieldset>
        <legend>Entrenament</legend>
        <div className="stops">{field('seeds', 'Llavors')}{field('steps', 'Passos màxims')}{field('patience', 'Passos sense millorar', 'No para sol')}
          <label>Mira<select value={s.watch} disabled={disabled || fixed} onChange={e => set({ watch: e.target.value as ArchSettings['watch'] })}><option value="loss">Pèrdua</option><option value="accuracy">Encerts</option></select></label>
          {field('delta', 'Millora mínima', undefined, fixed)}{field('held', 'Punts separats', undefined, fixed)}</div>
        {fixed ? <p className="warn"><TriangleAlert size={16} aria-hidden />Sense parada automàtica s'entrena fins als passos màxims. Un nombre fix de passos pot afavorir unes arquitectures.</p>
          : <p className="muted small">L'entrenament para quan els punts separats deixen de millorar. La validació no hi intervé.</p>}
        <p className="muted small">La proposta i la referència s'entrenen igual, des de zero i amb les mateixes llavors. La recepta és la mateixa per a totes, però pot anar millor a unes arquitectures que a altres.</p>
      </fieldset>
      <button type="button" className="link" disabled={disabled} onClick={() => set({ ...START, objective: s.objective, source: s.source, hand: s.hand })}><RotateCcw size={14} aria-hidden />Torna als valors inicials</button>
    </details>
  </>
}
