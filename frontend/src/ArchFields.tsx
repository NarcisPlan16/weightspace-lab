import { Plus, RotateCcw, TriangleAlert, X } from 'lucide-react'
import { HAND, START, whole, type ArchSettings } from './arch'
import { decimal, grouped, t } from './i18n'

interface Props { s: ArchSettings; names: string[]; disabled: boolean; onChange: (s: ArchSettings) => void }

/** The fields only needed to ask for an architecture. */
export default function ArchFields({ s, names, disabled, onChange }: Props) {
  const set = (x: Partial<ArchSettings>) => onChange({ ...s, ...x })
  const field = (k: 'layers' | 'units' | 'params' | 'seeds' | 'steps' | 'patience' | 'delta' | 'held' | 'edits', text: string, hint?: string, off = false) => (
    <label>{text}<input inputMode={k === 'delta' ? 'decimal' : 'numeric'} value={k === 'delta' ? decimal(s[k]) : s[k]} placeholder={hint} disabled={disabled || off} onChange={e => set({ [k]: e.target.value })} /></label>
  )
  const fixed = !s.patience.trim(), most = whole(s.params)
  const setLayer = (i: number, x: Partial<ArchSettings['hand'][0]>) => set({ hand: s.hand.map((l, j) => j === i ? { ...l, ...x } : l) })
  return <>
    <fieldset>
      <legend>{t('Architecture', 'Arquitectura')}</legend>
      <div className="segmented" role="group" aria-label={t('What is wanted from the architecture', "Què es vol de l'arquitectura")}>
        <button type="button" aria-pressed={s.objective === 'improve'} disabled={disabled} onClick={() => set({ objective: 'improve' })}>{t('Improve the current one', "Millora l'actual")}</button>
        <button type="button" aria-pressed={s.objective === 'new'} disabled={disabled} onClick={() => set({ objective: 'new' })}>{t('Make a new one', 'Fes-ne una de nova')}</button>
      </div>
      {s.objective === 'improve' ? <>
        <p className="muted small">{t('The LLM gets the architecture and its errors, and proposes a few edits each time.', "L'LLM rep l'arquitectura i els seus errors, i proposa pocs canvis cada vegada.")}</p>
        <div className="stops">{field('edits', t('Edits per round, at most', 'Canvis per ronda, com a màxim'))}</div>
      </> : <>
        <div className="stops"><label>{t('Base (optional)', 'Base (opcional)')}
          <select value={s.source} disabled={disabled} onChange={e => set({ source: e.target.value })}>
            <option value="">{t('None', 'Cap')}</option>
            {names.map(n => <option key={n} value={n}>{n}</option>)}
            <option value={HAND}>{t('Written by hand', 'Escrita a mà')}</option>
          </select></label></div>
        <p className="muted small">{s.source ? t('The LLM gets the base as a reference and may move away from it. The proposal is compared with the base.', "L'LLM rep la base com a referència i se'n pot allunyar. La proposta es compara amb la base.")
          : t('The LLM does not know the current architecture, but the proposal is compared with it anyway.', "L'LLM no sap quina és l'arquitectura actual, però la proposta s'hi compara igualment.")}</p>
        {s.source === HAND && <div className="hand" role="group" aria-label={t('Hidden layers of the base', 'Capes ocultes de la base')}>
          {s.hand.map((l, i) => <div key={i} className="hand-row">
            <span className="muted small">{t('Layer', 'Capa')} {i + 1}</span>
            <input inputMode="numeric" aria-label={t(`Units of layer ${i + 1}`, `Neurones de la capa ${i + 1}`)} placeholder={t('Units', 'Neurones')} value={l.units} disabled={disabled} onChange={e => setLayer(i, { units: e.target.value })} />
            <input aria-label={t(`Activation of layer ${i + 1}, name or formula`, `Activació de la capa ${i + 1}, nom o fórmula`)} placeholder="tanh, gelu, x * sigmoid(x)…" maxLength={200} value={l.activation} disabled={disabled} onChange={e => setLayer(i, { activation: e.target.value })} />
            <button type="button" className="icon" aria-label={t(`Remove layer ${i + 1}`, `Treu la capa ${i + 1}`)} disabled={disabled} onClick={() => set({ hand: s.hand.filter((_, j) => j !== i) })}><X size={16} /></button>
          </div>)}
          {!s.hand.length && <p className="muted small">{t('No hidden layers: the input goes straight to the output.', "Sense capes ocultes: l'entrada va directa a la sortida.")}</p>}
          <button type="button" className="link" disabled={disabled} onClick={() => set({ hand: [...s.hand, { units: '8', activation: 'tanh' }] })}><Plus size={14} aria-hidden />{t('Add a layer', 'Afegeix una capa')}</button>
        </div>}
      </>}
    </fieldset>
    <details className="settings">
      <summary>{t('Maximum size and training', 'Mida màxima i entrenament')} <span className="muted small">{s.layers.trim() || t('unlimited', 'sense límit de')} {t('layers', 'capes')}, {s.params.trim() || grouped(1e6)} {t('parameters', 'paràmetres')}, {s.seeds} {t('seeds', 'llavors')}</span></summary>
      <fieldset>
        <legend>{t('Maximum size', 'Mida màxima')}</legend>
        <div className="stops">{field('layers', t('Hidden layers', 'Capes ocultes'), t('No limit', 'Sense límit'))}{field('units', t('Units per layer', 'Neurones per capa'), t('No limit', 'Sense límit'))}{field('params', t('Parameters', 'Paràmetres'), grouped(1e6))}</div>
        {(!s.params.trim() || (most ?? 0) > 4000) && <p className="note">{t('A model with more than 4,000 parameters can be trained, saved and edited by hand, but not sent to the LLM for it to change its weights.', "Un model de més de 4.000 paràmetres es podrà entrenar, desar i editar a mà, però no enviar a l'LLM perquè en canviï els pesos.")}</p>}
      </fieldset>
      <fieldset>
        <legend>{t('Training', 'Entrenament')}</legend>
        <div className="stops">{field('seeds', t('Seeds', 'Llavors'))}{field('steps', t('Max steps', 'Passos màxims'))}{field('patience', t('Steps without improvement', 'Passos sense millorar'), t('Never stops early', 'No para sol'))}
          <label>{t('Watch', 'Mira')}<select value={s.watch} disabled={disabled || fixed} onChange={e => set({ watch: e.target.value as ArchSettings['watch'] })}><option value="loss">{t('Loss', 'Pèrdua')}</option><option value="accuracy">{t('Correct', 'Encerts')}</option></select></label>
          {field('delta', t('Minimum improvement', 'Millora mínima'), undefined, fixed)}{field('held', t('Held-out points', 'Punts separats'), undefined, fixed)}</div>
        {fixed ? <p className="warn"><TriangleAlert size={16} aria-hidden />{t('Without early stopping it trains up to the maximum steps. A fixed number of steps may favour some architectures.', "Sense parada automàtica s'entrena fins als passos màxims. Un nombre fix de passos pot afavorir unes arquitectures.")}</p>
          : <p className="muted small">{t('Training stops when the held-out points stop improving. Validation plays no part.', "L'entrenament para quan els punts separats deixen de millorar. La validació no hi intervé.")}</p>}
        <p className="muted small">{t('The proposal and the reference are trained the same way, from scratch and with the same seeds. The recipe is the same for all, but it may suit some architectures better than others.', "La proposta i la referència s'entrenen igual, des de zero i amb les mateixes llavors. La recepta és la mateixa per a totes, però pot anar millor a unes arquitectures que a altres.")}</p>
      </fieldset>
      <button type="button" className="link" disabled={disabled} onClick={() => set({ ...START, objective: s.objective, source: s.source, hand: s.hand })}><RotateCcw size={14} aria-hidden />{t('Back to the initial values', 'Torna als valors inicials')}</button>
    </details>
  </>
}
