import { Minimize2, Plus, RefreshCw, Send, Sparkles, TriangleAlert, X } from 'lucide-react'
import { Fragment, useEffect, useRef, useState } from 'react'
import { call, run, type ArchProposal, type Change, type Effort, type Limits, type Model, type Preview, type Proposal, type Provider, type Run, type Trained } from './api'
import ArchFields from './ArchFields'
import { emptyArch, HAND, parseSettings, propose, recipeKey, sigOf, type ArchDraft } from './arch'
import { plural, sign, signature } from './model'
import type { Props } from './Patch'
import { EFFORT } from './Provenance'

/** El que cal per enviar una petició d'arquitectura i per desar-ne la resposta. */
type Meta = Parameters<typeof propose>[2]

const PREF = 'weightspace-llm'
interface Pref { provider?: string; model?: string; effort?: Effort | '' }
const pref = (): Pref => { try { return JSON.parse(localStorage.getItem(PREF) ?? '{}') } catch { return {} } }


const TOKENS = 64000
/** Els controls d'aturada. Tots es poden deixar buits, i llavors no aturen res. */
const STOPS = [
  { id: 'rounds', text: 'Rondes', unit: 'rondes', int: true, max: 1e6, start: '10' },
  { id: 'seconds', text: 'Temps total', unit: 'min', int: false, max: 1440, start: '' },
  { id: 'usd', text: 'Cost', unit: '$', int: false, max: 1000, start: '' },
  { id: 'stalled', text: 'Seguides sense millorar', unit: 'rondes', int: true, max: 1e6, start: '' },
  { id: 'invalid', text: 'Seguides no vàlides', unit: 'propostes', int: true, max: 1e6, start: '2' },
  { id: 'errors', text: "Errors seguits de l'API", unit: 'errors', int: true, max: 1e6, start: '1' },
  { id: 'wait', text: 'Espera per resposta', unit: 'min', int: false, max: 1440, start: '5' },
] as const satisfies { id: keyof Limits; [k: string]: unknown }[]
const START = Object.fromEntries(STOPS.map(s => [s.id, s.start])) as Record<keyof Limits, string>

const dec = (s: string) => { const n = Number(s.trim().replace(',', '.')); return s.trim() && Number.isFinite(n) ? n : null }

export default function Ask({ model, base, draft, fresh, mode, names, arch, onMode, onProposal, onArchProposal, onRun, onError }: Props) {
  const design = mode === 'architecture', metrics = design ? model.arch_metrics : model.metrics
  const sketch = arch.drafts[base] ?? emptyArch(model)
  const [providers, setProviders] = useState<Provider[] | null>(null)
  const [pid, setPid] = useState(pref().provider ?? '')
  const [mid, setMid] = useState(pref().model ?? '')
  const [effort, setEffort] = useState<Effort | ''>(pref().effort ?? '')
  const [auto, setAuto] = useState(false)
  const [goal, setGoal] = useState('')
  const [f, setF] = useState({ ...START, input: '', output: '', tokens: '', edits: '64' })
  const [crit, setCrit] = useState([{ metric: model.metrics[0].id, target: '' }])
  const [preview, setPreview] = useState<Preview | null>(null)
  const [meta, setMeta] = useState<Meta | null>(null)
  const [busy, setBusy] = useState<'' | 'prep' | 'send'>('')
  const [more, setMore] = useState({ stops: false, reply: false })
  const [job, setJob] = useState('')
  const [error, setError] = useState('')
  const load = () => {
    setProviders(null)
    call<Provider[]>('/llm').then(ps => {
      setProviders(ps)
      const pick = ps.find(x => x.id === pref().provider) ?? ps.find(x => !x.error) ?? ps[0]
      if (pick) choose(pick, pref().model)
    }, e => { setProviders([]); setError(e.message) })
  }
  const chooseModel = (p: Provider, id: string) => {
    setMid(id)
    const m = p.models.find(m => m.id === id), price = m?.price
    setF(x => ({ ...x, input: price ? String(price.input).replace('.', ',') : '', output: price ? String(price.output).replace('.', ',') : '',
      tokens: p.id === 'claude' || m?.max_tokens ? String(Math.min(TOKENS, m?.max_tokens ?? TOKENS)) : '' }))
  }
  const choose = (p: Provider, model?: string) => { setPid(p.id); chooseModel(p, p.models.find(m => m.id === model)?.id ?? p.models[0]?.id ?? ''); setPreview(null) }
  const sig = signature(draft)
  useEffect(load, [])
  useEffect(() => setPreview(null), [base, goal, mid, effort, auto, f, crit, sig, fresh, mode, arch.settings, sketch.trained])
  useEffect(() => setCrit(cs => { const ok = cs.filter(c => metrics.some(m => m.id === c.metric)); return ok.length === cs.length ? cs : ok.length ? ok : [{ metric: metrics[0].id, target: '' }] }), [mode])
  const onScreen = useRef(base)
  onScreen.current = base
  const mounted = useRef(true)
  useEffect(() => { mounted.current = true; return () => { mounted.current = false } }, [])
  /** Si mentrestant s'ha obert un altre model o una altra pestanya, l'error s'ha de veure en tornar. */
  const fail = (e: unknown) => mounted.current ? setError((e as Error).message) : onError((e as Error).message)
  const provider = providers?.find(x => x.id === pid)
  const efforts = provider?.models.find(m => m.id === mid)?.efforts ?? []
  // Un nivell que el model triat no admet no s'envia.
  const level = effort && efforts.includes(effort) ? effort : ''
  const on = draft.changes.filter(c => c.on).length
  /** La proposta en pantalla respon al mateix encàrrec que el formulari, i la ronda següent en pot partir. */
  const { objective, source } = arch.settings
  const label = objective === 'new' && source ? source === HAND ? 'Base escrita a mà' : source : null
  const same = (x: Pick<ArchDraft, 'objective' | 'base'>) => x.objective === objective && (x.base?.label ?? null) === label
  const again = design ? !!sketch.trained && same(sketch) : fresh && draft.chain.length > 0

  const send = async (pre: Preview, about: Meta | null) => {
    setBusy('send'); setPreview(null)
    try {
      if (auto) onRun(await call<Run>(`/previews/${pre.id}/start`, undefined, 'POST'))
      else if (about) {
        const r = await run<ArchProposal>(`/previews/${pre.id}/send`, undefined, setJob)
        if (r) onArchProposal(base, r, about)
      } else {
        const r = await run<Proposal & { changes: Change[] }>(`/previews/${pre.id}/send`, undefined, setJob)
        if (r) onProposal(base, r)
      }
    } catch (e) { fail(e) }
    setBusy(''); setJob('')
  }
  /** Llegeix el formulari automàtic. Retorna el missatge d'error si alguna cosa no quadra. */
  const readAuto = () => {
    const criteria: { metric: string; target: number }[] = []
    for (const c of crit) {
      const m = metric(c.metric), target = dec(c.target)
      if (target === null || target < m.min || target > m.max || (m.integer && !Number.isInteger(target))) return `«${m.label}»: escriu un ${m.integer ? 'enter' : 'valor'} entre ${m.min} i ${m.max}.`
      criteria.push({ metric: c.metric, target })
    }
    const limits = {} as Limits
    for (const s of STOPS) {
      const v = dec(f[s.id])
      if (f[s.id].trim() && (v === null || v <= 0 || v > s.max || (s.int && !Number.isInteger(v)))) return `«${s.text}»: escriu un ${s.int ? 'enter' : 'valor'} més gran que 0 i fins a ${s.max.toLocaleString('ca')}, o deixa-ho buit.`
      limits[s.id] = v !== null && s.unit === 'min' ? v * 60 : v
    }
    if (limits.rounds === null && limits.seconds === null && limits.usd === null) return 'Posa com a mínim un límit de rondes, de temps o de cost.'
    const input = dec(f.input), output = dec(f.output), cost = limits.usd
    const priced = input !== null && output !== null && input >= 0 && output >= 0
    if (cost !== null && !priced) return "Per limitar el cost, escriu els preus d'entrada i de sortida del model."
    if (!design && on > 0 && !fresh) return 'Avalua la millora abans, perquè la iteració parteixi del seu resultat. També la pots descartar.'
    return {
      criteria, limits, chain: (design ? sketch : draft).chain.slice(-200), price: priced ? { input, output } : null,
    }
  }
  /** Entrena la referència, que l'LLM ha de conèixer, i reuneix el que ja s'ha provat. Null si es cancel·la. */
  const prepareArch = async () => {
    const p = parseSettings(arch.settings)
    if (typeof p === 'string') throw new Error(p)
    const picked = label !== null
      ? source === HAND ? { label, layers: p.hand! } : { label, layers: (await call<Model>(`/models/${source}`)).layers } : null
    const against = picked ?? { label: model.name, layers: model.layers }
    let reference: Trained | null
    try { reference = await arch.train(base, against.layers, p.recipe, 'Entrenant la referència', null, picked ? p.size : undefined) }
    catch (e) { throw picked ? new Error(`Base: ${(e as Error).message}`) : e }
    if (!reference) return null
    // Es parteix de la proposta en pantalla si ja està entrenada i es compara amb el mateix.
    const go = again && sketch.proposal && sigOf(sketch.against.layers) === sigOf(against.layers) ? sketch.proposal.layers : null
    const start = go && await arch.train(base, go, p.recipe, 'Tornant a entrenar la proposta', reference.id, undefined, sketch.chain.at(-1) ?? null)
    if (go && !start) return null
    const rounds = sketch.rounds.filter(r => r.recipe === recipeKey(p.recipe) && r.ref === sigOf(against.layers) && same(r))
    return {
      about: { from: start?.layers ?? against.layers, against, objective, base: picked, reference },
      arch: {
        objective, base: picked, size: p.size, recipe: p.recipe, max_edits: p.edits, reference: reference.id, start: start?.id ?? null,
        history: rounds.flatMap(r => r.trained && r.trained.id !== start?.id ? r.trained.id : []).slice(-20), tried: rounds.map(r => r.layers),
      },
    }
  }
  const prepare = async () => {
    setError('')
    if (!design && !auto && !goal.trim()) { setError("Escriu què vols que intenti l'LLM."); return }
    const tokens = dec(f.tokens), edits = dec(f.edits), most = provider?.models.find(m => m.id === mid)?.max_tokens
    if (f.tokens.trim() ? tokens === null || !Number.isInteger(tokens) || tokens < 1 || tokens > (most ?? 1e7) : pid === 'claude') { setMore(m => ({ ...m, reply: true })); setError(`«Tokens màxims»: escriu un enter entre 1 i ${(most ?? 1e7).toLocaleString('ca')}.`); return }
    if (!design && (edits === null || !Number.isInteger(edits) || edits < 1 || edits > model.structure.params)) { setMore(m => ({ ...m, reply: true })); setError(`«Canvis màxims per proposta»: escriu un enter entre 1 i ${model.structure.params}, que són els paràmetres del model.`); return }
    const spec = auto ? readAuto() : null
    if (typeof spec === 'string') {
      if (STOPS.slice(3).some(x => spec.startsWith(`«${x.text}»`))) setMore(m => ({ ...m, stops: true }))
      setError(spec); return
    }
    setBusy('prep')
    try {
      try { localStorage.setItem(PREF, JSON.stringify({ provider: pid, model: mid, effort })) } catch { /* sense emmagatzematge */ }
      const common = { mode, provider: pid, model: mid, effort: level || null, max_tokens: tokens, base, goal, auto: spec }
      const ready = design ? await prepareArch() : null
      if (design && !ready) { setBusy(''); return }
      const pre = await call<Preview>(`/models/${model.name}/preview`, ready ? { ...common, arch: ready.arch } : {
        ...common, max_changes: edits,
        evaluation: fresh ? draft.evaluation!.id : null,
        excluded: draft.changes.filter(c => !c.on).map(({ on: _, before: __, ...c }) => c),
        // La ronda en pantalla ja va a `evaluation`, si hi va.
        history: draft.rounds.filter(r => !fresh || r.sig !== sig).flatMap(r => r.evaluation?.id ?? []).slice(-20),
      })
      setBusy('')
      setMeta(ready?.about ?? null)
      if (pre.local) await send(pre, ready?.about ?? null); else if (onScreen.current === base) setPreview(pre)
      else setError('Has canviat de versió mentre es preparava la petició i no s\'ha enviat. Torna-la a demanar.')
    } catch (e) { fail(e); setBusy('') }
  }
  const field = (k: keyof typeof f, text: string, unit: string, hint?: string) => (
    <label>{text}<span className="unit"><input inputMode="decimal" value={f[k]} placeholder={hint} onChange={e => { setF({ ...f, [k]: e.target.value }); setError('') }} />{unit}</span></label>
  )
  const metric = (id: string) => metrics.find(m => m.id === id) ?? metrics[0]
  const setCriterion = (i: number, c: Partial<(typeof crit)[0]>) => { setCrit(crit.map((x, j) => j === i ? { ...x, ...c } : x)); setError('') }
  const free = metrics.filter(m => !crit.some(c => c.metric === m.id))
  /** Els límits que hi ha posats, per dir què s'autoritza. */
  const bounds = [f.rounds.trim() && plural(dec(f.rounds) ?? 0, 'ronda', 'rondes'), f.seconds.trim() && `${f.seconds.trim()} min`, f.usd.trim() && `${f.usd.trim()} $`].filter(Boolean).join(', ')
  const host = preview && new URL(preview.url).host
  const dead = provider?.error
  return (
    <form className="ask" onSubmit={e => { e.preventDefault(); void prepare() }}>
      <div className="ask-modes">
      <div className="segmented" role="group" aria-label="Què ha de proposar l'LLM">
        <button type="button" aria-pressed={!design} disabled={busy !== ''} onClick={() => { onMode('weights'); setError('') }}>Pesos</button>
        <button type="button" aria-pressed={design} disabled={busy !== ''} onClick={() => { onMode('architecture'); setError('') }}>Arquitectura</button>
      </div>
      <div className="segmented" role="group" aria-label="Com itera l'LLM">
        <button type="button" aria-pressed={!auto} disabled={busy !== ''} onClick={() => { setAuto(false); setError('') }}>Ronda a ronda</button>
        <button type="button" aria-pressed={auto} disabled={busy !== ''} onClick={() => { setAuto(true); setError('') }}>Automàtic</button>
      </div>
      </div>
      {auto && <>
        <p className="muted">L'LLM proposa, {design ? "s'entrena" : "s'avalua"} i torna a proposar, sense demanar-te res, fins que es compleixen tots els criteris o salta un control d'aturada.</p>
        <fieldset>
          <legend>Criteris</legend>
          {crit.map((c, i) => {
            const m = metric(c.metric), name = i ? `Condició ${i}` : 'Mètrica principal'
            return <div className="criterion" key={c.metric}>
              <span className="muted small">{name}</span>
              <select aria-label={name} value={c.metric} onChange={e => setCriterion(i, { metric: e.target.value, target: '' })}>
                {metrics.filter(x => x.id === c.metric || free.includes(x)).map(x => <option key={x.id} value={x.id}>{x.label}</option>)}
              </select>
              <span className="unit">{sign(m)}<input inputMode="decimal" aria-label={`${m.label}, ${m.better === 'max' ? 'mínim' : 'màxim'}`} value={c.target} placeholder={String(m.example).replace('.', ',')} onChange={e => setCriterion(i, { target: e.target.value })} /><span>{m.unit}</span></span>
              {i > 0 && <button type="button" className="icon" aria-label={`Treu la condició ${m.label}`} onClick={() => { setCrit(crit.filter((_, j) => j !== i)); setError('') }}><X size={16} /></button>}
            </div>
          })}
          {free.length > 0 && <button type="button" className="link" onClick={() => setCrit([...crit, { metric: free[0].id, target: '' }])}><Plus size={14} aria-hidden />Afegeix una condició</button>}
          {design && <>
            <button type="button" className="link" onClick={() => { setCrit([{ metric: 'params_cut', target: '50' }, { metric: 'drop', target: '1' }]); setError('') }}><Minimize2 size={14} aria-hidden />Simplifica sense perdre rendiment</button>
            <p className="muted small">Omple els criteris per buscar una xarxa amb la meitat de paràmetres que perdi com a màxim 1 punt percentual de precisió. Pots canviar les xifres, o els paràmetres per les operacions per predicció.</p>
          </>}
          {design ? <p className="muted small">La millor arquitectura és la que compleix més criteris. Entre les que empaten, perquè la diferència de resultat pot ser atzar, es queda la que té menys paràmetres.</p>
            : crit.length > 1 && <p className="muted small">La millor ronda és la que compleix més condicions. Si empaten, decideix la mètrica principal.</p>}
        </fieldset>
        <fieldset>
          <legend>Quan s'atura</legend>
          <div className="stops">{STOPS.slice(0, 3).map(s => <Fragment key={s.id}>{field(s.id, s.text, s.unit, 'Sense límit')}</Fragment>)}</div>
          <details className="settings" open={more.stops} onToggle={e => { const stops = e.currentTarget.open; setMore(m => ({ ...m, stops })) }}>
            <summary>Més controls d'aturada</summary>
            <div className="stops">{STOPS.slice(3).map(s => <Fragment key={s.id}>{field(s.id, s.text, s.unit, 'Sense límit')}</Fragment>)}</div>
          </details>
          <p className="muted small">Un camp buit no atura res, però cal posar rondes, temps o cost. També s'atura si es compleixen tots els criteris, si el proveïdor rebutja la clau o la petició, o si prems «Atura».</p>
        </fieldset>
        {f.usd.trim() !== '' && <div className="ask-row fields">
          {field('input', "Preu d'entrada", '$/M tokens')}
          {field('output', 'Preu de sortida', '$/M tokens')}
          <p className="muted small">{provider?.models.find(m => m.id === mid)?.price ? "Preus d'Anthropic consultats el 25-12-2026. Corregeix-los si han canviat." : 'No tenim el preu d\'aquest model. Mira\'l al web del proveïdor.'}</p>
        </div>}
      </>}
      {design && <ArchFields s={arch.settings} names={names} disabled={busy !== ''} onChange={s => { arch.setSettings(s); setError('') }} />}
      <label htmlFor="goal">{auto || design ? "Indicació per a l'LLM (opcional)" : "Objectiu per a l'LLM"}</label>
      <textarea id="goal" rows={2} maxLength={2000} value={goal} onChange={e => { setGoal(e.target.value); setError('') }} aria-describedby="ask-error"
        placeholder={design ? 'Per exemple: la més petita que mantingui els encerts' : 'Per exemple: arregla els errors de la classe 1 sense perdre encerts de la classe 0'} />
      <div className="ask-row">
        <label>Proveïdor
          <select value={pid} disabled={!providers} onChange={e => { setError(''); choose(providers!.find(x => x.id === e.target.value)!) }}>
            {!providers && <option>Comprovant…</option>}
            {providers?.map(x => <option key={x.id} value={x.id}>{x.label}{x.local ? ' (local)' : ''}</option>)}
          </select>
        </label>
        <label>Model
          <select value={mid} disabled={!provider?.models.length} onChange={e => chooseModel(provider!, e.target.value)}>
            {!provider?.models.length && <option value="">Cap de disponible</option>}
            {provider?.models.map(m => <option key={m.id} value={m.id}>{m.name}</option>)}
          </select>
        </label>
        <label>Effort
          <select value={level} disabled={!efforts.length} onChange={e => { setError(''); setEffort(e.target.value as Effort | '') }}>
            <option value="">Per defecte</option>
            {efforts.map(x => <option key={x} value={x}>{EFFORT[x]}</option>)}
          </select>
        </label>
      </div>
      <details className="settings" open={more.reply} onToggle={e => { const reply = e.currentTarget.open; setMore(m => ({ ...m, reply })) }}>
        <summary>Opcions de la resposta <span className="muted small">{f.tokens.trim() || 'sense límit de'} tokens{!design && `, ${f.edits} canvis`}</span></summary>
        <div className="ask-row fields">
          {field('tokens', 'Tokens màxims per resposta', 'tokens', 'Sense límit')}
          {!design && field('edits', 'Canvis màxims per proposta', 'canvis')}
          <p className="muted small">El raonament també gasta tokens. Si les respostes surten tallades, apuja'ls o baixa l'effort.</p>
        </div>
      </details>
      {design && again && <p className="note">L'LLM rebrà la proposta en pantalla i el seu resultat, i en partirà, si la referència és la mateixa. Si en vols fer servir una altra, recupera-la de la llista.</p>}
      {design && sketch.proposal && !sketch.trained && <p className="note">La proposta en pantalla no està entrenada. Si demanes una altra ronda, l'LLM no en sabrà res i la substituirà.</p>}
      {!design && !auto && on > 0 && <p className="note">{fresh ? "L'LLM rebrà la millora actual i què ha arreglat i espatllat. La proposta nova la substituirà, i la podràs recuperar." : "La millora no està avaluada. Si vols que l'LLM en sàpiga l'efecte, avalua-la abans."}</p>}
      {busy === 'prep' && arch.job && <p className="working training" role="status">{arch.job.text}… <progress value={arch.job.progress} aria-label={arch.job.text} /><button type="button" className="btn" disabled={!arch.job.id} onClick={() => void arch.cancel().catch(e => setError(e.message))}><X size={16} aria-hidden />Cancel·la</button></p>}
      {busy === 'send' && <p className="working" role="status">{auto ? 'Engegant…' : `${provider?.label} està preparant una proposta…`}</p>}
      {dead && <p className="note">{dead} <button type="button" className="link" onClick={load}><RefreshCw size={14} aria-hidden />Torna-ho a comprovar</button></p>}
      <p id="ask-error" className="error" aria-live="polite">{error}</p>
      <div className="actions">
        {busy === 'send'
          ? <button type="button" className="btn" disabled={!job} onClick={() => job && void call(`/jobs/${job}/cancel`, undefined, 'POST').catch(e => setError(e.message))}><X size={16} aria-hidden />Deixa d'esperar</button>
          : <button className={on && !design ? 'btn' : 'btn primary'} disabled={!mid || busy !== '' || !!preview || !!arch.job}><Sparkles size={16} aria-hidden />{provider && !provider.local ? (auto ? 'Revisa i engega' : again ? 'Revisa una altra ronda' : 'Revisa la petició') : auto ? 'Engega' : again ? 'Demana una altra ronda' : design ? 'Demana una arquitectura' : 'Demana una millora'}</button>}
      </div>
      {preview && (
        <div className="preview">
          <h3>Això sortirà del teu ordinador cap a {host}</h3>
          {design ? <p>{arch.settings.objective === 'new' && !arch.settings.source ? "El resultat de la referència, sense dir quina arquitectura és" : "L'arquitectura i els seus resultats"}, els punts de validació arreglats, espatllats o mal classificats i la teva indicació. No hi ha pesos, ni punts d'entrenament, ni de prova.</p> : <p>Els pesos de la versió, els punts de validació de la llista{fresh && ", l'efecte de la millora actual"} i el teu objectiu. Els punts de prova no hi són.</p>}
          {auto && <p className="warn"><TriangleAlert size={16} aria-hidden />Autoritzes totes les peticions que calguin fins al primer límit: {bounds}. Aquesta és la primera. Les següents s'enviaran sense preguntar-te res i hi afegiran {design ? 'les arquitectures provades, els seus resultats' : 'les millores provades'} i els punts de validació que han arreglat o espatllat. Si tanques la pàgina, la iteració continua.</p>}
          <pre tabIndex={0} aria-label="Contingut complet de la petició">{JSON.stringify(preview.request, null, 2).replaceAll('\\n', '\n')}</pre>
          <div className="actions">
            <button type="button" className="btn primary" onClick={() => void send(preview, meta)}><Send size={16} aria-hidden />{auto ? `Autoritza i engega amb ${host}` : `Envia a ${host}`}</button>
            <button type="button" className="btn" onClick={() => setPreview(null)}>{auto ? "No l'engeguis" : "No l'enviïs"}</button>
          </div>
        </div>
      )}
    </form>
  )
}
