import { Minimize2, Plus, RefreshCw, Send, Sparkles, TriangleAlert, X } from 'lucide-react'
import { Fragment, useEffect, useRef, useState, type RefObject } from 'react'
import { call, run, type ArchProposal, type Budget, type Change, type Step, type Op, type Effort, type Limits, type Model, type Preview, type Proposal, type Protocol, type Provider, type Run, type Trained } from './api'
import ArchFields from './ArchFields'
import { familyOf } from './families'
import { decimal, grouped, lang, quoted, t } from './i18n'
import { emptyArch, HAND, parseSettings, propose, recipeKey, sigOf, type ArchDraft } from './arch'
import { items, plural, sign, signature } from './model'
import type { Props } from './Patch'
import { kindOf } from './Protocols'
import { effortName } from './Provenance'
import { Steps } from './Steps'

/** What is needed to send an architecture request and to keep its reply. */
type Meta = Parameters<typeof propose>[2]

const PREF = 'weightspace-llm'
interface Pref { provider?: string; model?: string; effort?: Effort | ''; protocol?: string }
export const pref = (): Pref => { try { return JSON.parse(localStorage.getItem(PREF) ?? '{}') } catch { return {} } }
export const setPref = (p: Pref) => { try { localStorage.setItem(PREF, JSON.stringify({ ...pref(), ...p })) } catch { /* no storage */ } }

const TOKENS = 64000
/** Above these many tokens of weights, querying and trying is proposed. */
const LARGE = 50000
const CONTEXT = 200000  // Used when the provider does not say what the model's context is.
/** The stop controls. All can be left empty, and then they stop nothing. */
const STOPS = [
  { id: 'rounds', text: () => t('Rounds', 'Rondes'), unit: () => t('rounds', 'rondes'), int: true, max: 1e6, start: '10' },
  { id: 'seconds', text: () => t('Total time', 'Temps total'), unit: () => 'min', int: false, max: 1440, start: '' },
  { id: 'usd', text: () => t('Cost', 'Cost'), unit: () => '$', int: false, max: 1000, start: '' },
  { id: 'stalled', text: () => t('In a row without improvement', 'Seguides sense millorar'), unit: () => t('rounds', 'rondes'), int: true, max: 1e6, start: '' },
  { id: 'invalid', text: () => t('Invalid in a row', 'Seguides no vàlides'), unit: () => t('proposals', 'propostes'), int: true, max: 1e6, start: '2' },
  { id: 'errors', text: () => t('API errors in a row', "Errors seguits de l'API"), unit: () => t('errors', 'errors'), int: true, max: 1e6, start: '1' },
  { id: 'wait', text: () => t('Wait per reply', 'Espera per resposta'), unit: () => 'min', int: false, max: 1440, start: '5' },
] as const satisfies { id: keyof Limits; [k: string]: unknown }[]
const START = Object.fromEntries(STOPS.map(s => [s.id, s.start])) as Record<keyof Limits, string>

const dec = (s: string) => { const n = Number(s.trim().replace(',', '.')); return s.trim() && Number.isFinite(n) ? n : null }

interface AskProps extends Props {
  goal: string; setGoal: (s: string) => void
  /** `protocol` is the one in use. Null or undefined while they load. */
  protocols: Protocol[] | null; protocol?: Protocol; failed: string; opener: RefObject<HTMLButtonElement | null>
  onProtocol: (id: string) => void; onReload: () => Promise<void>; onManage: () => void
}

export default function Ask({ model, base, draft, fresh, mode, names, arch, goal, setGoal, protocols, protocol, failed, opener, onProtocol, onReload, onManage, onMode, onProposal, onArchProposal, onRun, onError }: AskProps) {
  const design = mode === 'architecture', metrics = design ? model.arch_metrics : model.metrics
  const sketch = arch.drafts[base] ?? emptyArch(model)
  const [providers, setProviders] = useState<Provider[] | null>(null)
  const [pid, setPid] = useState(pref().provider ?? '')
  const [mid, setMid] = useState(pref().model ?? '')
  const [effort, setEffort] = useState<Effort | ''>(pref().effort ?? '')
  const [auto, setAuto] = useState(false)
  const [f, setF] = useState({ ...START, input: '', output: '', tokens: '', context: String(CONTEXT) })
  /** Null until the user writes it: then it fits what the protocol accepts. */
  const [maxEdits, setMaxEdits] = useState<string | null>(null)
  const [crit, setCrit] = useState([{ metric: model.metrics[0].id, target: '' }])
  /** `on` is null until the user chooses: then it depends on the size of the model. */
  const [tools, setTools] = useState({ on: null as boolean | null, queries: '20', trials: '5', threshold: String(LARGE) })
  const [live, setLive] = useState<{ steps: Step[]; budget: Budget } | null>(null)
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
    setF(x => ({ ...x, input: price ? decimal(String(price.input)) : '', output: price ? decimal(String(price.output)) : '',
      tokens: p.id === 'claude' || m?.max_tokens ? String(Math.min(TOKENS, m?.max_tokens ?? TOKENS)) : '' }))
  }
  const choose = (p: Provider, model?: string) => { setPid(p.id); chooseModel(p, p.models.find(m => m.id === model)?.id ?? p.models[0]?.id ?? ''); setPreview(null) }
  const sig = signature(draft)
  // Provider errors come from the backend, so they are asked again in the new language.
  useEffect(load, [lang])
  useEffect(() => setError(''), [lang])
  useEffect(() => setPreview(null), [base, goal, mid, effort, auto, f, crit, sig, fresh, mode, arch.settings, sketch.trained, tools, maxEdits, protocol?.id, lang])
  useEffect(() => setCrit(cs => { const ok = cs.filter(c => metrics.some(m => m.id === c.metric)); return ok.length === cs.length ? cs : ok.length ? ok : [{ metric: metrics[0].id, target: '' }] }), [mode])
  const onScreen = useRef(base)
  onScreen.current = base
  const mounted = useRef(true)
  useEffect(() => { mounted.current = true; return () => { mounted.current = false } }, [])
  /** If another model or tab was opened meanwhile, the error has to show on coming back. */
  const fail = (e: unknown) => mounted.current ? setError((e as Error).message) : onError((e as Error).message)
  const provider = providers?.find(x => x.id === pid)
  const efforts = provider?.models.find(m => m.id === mid)?.efforts ?? []
  // A level the chosen model does not accept is not sent.
  const level = effort && efforts.includes(effort) ? effort : ''
  const on = items(draft).filter(c => c.on).length
  const statements = !design && protocol?.reply === 'statements'
  const most = Math.min(protocol?.max_statements ?? Infinity, model.structure.params)
  const edits = maxEdits ?? String(Math.min(64, most))
  const useTools = !design && protocol?.tools !== 'no' && (protocol?.tools === 'always' || (tools.on ?? model.weight_tokens > (dec(tools.threshold) ?? LARGE)))
  const known = provider?.models.find(m => m.id === mid)?.context
  /** The proposal on screen answers the same request as the form, so the next round can start from it. */
  const { objective, source } = arch.settings
  const label = objective === 'new' && source ? source === HAND ? t('Base written by hand', 'Base escrita a mà') : source : null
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
        const r = await run<Proposal & { changes: Change[]; ops: Op[] }>(`/previews/${pre.id}/send`, undefined, setJob, undefined,
          d => setLive(d as { steps: Step[]; budget: Budget }))
        if (r) onProposal(base, r)
      }
    } catch (e) { fail(e) }
    setBusy(''); setJob(''); setLive(null)
  }
  /** Reads the automatic form. Returns the error message if something does not add up. */
  const readAuto = () => {
    const criteria: { metric: string; target: number }[] = []
    for (const c of crit) {
      const m = metric(c.metric), target = dec(c.target)
      if (target === null || target < m.min || target > m.max || (m.integer && !Number.isInteger(target)))
        return t(`${quoted(m.label)}: enter ${m.integer ? 'an integer' : 'a value'} between ${m.min} and ${m.max}.`, `${quoted(m.label)}: escriu un ${m.integer ? 'enter' : 'valor'} entre ${m.min} i ${m.max}.`)
      criteria.push({ metric: c.metric, target })
    }
    const limits = {} as Limits
    for (const s of STOPS) {
      const v = dec(f[s.id])
      if (f[s.id].trim() && (v === null || v <= 0 || v > s.max || (s.int && !Number.isInteger(v)))) return t(`${quoted(s.text())}: enter ${s.int ? 'an integer' : 'a value'} greater than 0 and up to ${grouped(s.max)}, or leave it empty.`,
        `${quoted(s.text())}: escriu un ${s.int ? 'enter' : 'valor'} més gran que 0 i fins a ${grouped(s.max)}, o deixa-ho buit.`)
      limits[s.id] = v !== null && s.unit() === 'min' ? v * 60 : v
    }
    if (limits.rounds === null && limits.seconds === null && limits.usd === null) return t('Set at least a limit on rounds, time or cost.', 'Posa com a mínim un límit de rondes, de temps o de cost.')
    const input = dec(f.input), output = dec(f.output), cost = limits.usd
    const priced = input !== null && output !== null && input >= 0 && output >= 0
    if (cost !== null && !priced) return t("To limit the cost, enter the model's input and output prices.", "Per limitar el cost, escriu els preus d'entrada i de sortida del model.")
    if (!design && on > 0 && !fresh) return t('Evaluate the patch first, so the iteration starts from its result. You can also discard it.', 'Avalua la millora abans, perquè la iteració parteixi del seu resultat. També la pots descartar.')
    return {
      criteria, limits, chain: (design ? sketch : draft).chain.slice(-200), price: priced ? { input, output } : null,
    }
  }
  /** The layers of a saved model taken as a base. The choice may be a stored one, so it is checked here. */
  const baseLayers = async (name: string) => {
    const m = await call<Model>(`/models/${name}`)
    if (!m.trainable) throw new Error(t(`${quoted(name)} cannot be the base: its family of models does not support architecture proposals.`,
      `${quoted(name)} no pot ser la base: la seva família de models no admet propostes d'arquitectura.`))
    return m.layers
  }
  /** Trains the reference, which the LLM must know, and gathers what was already tried. Null if cancelled. */
  const prepareArch = async () => {
    const p = parseSettings(arch.settings)
    if (typeof p === 'string') throw new Error(p)
    const picked = label !== null
      ? source === HAND ? { label, layers: p.hand! } : { label, layers: await baseLayers(source) } : null
    const against = picked ?? { label: model.name, layers: model.layers }
    let reference: Trained | null
    try { reference = await arch.train(base, against.layers, p.recipe, t('Training the reference', 'Entrenant la referència'), null, picked ? p.size : undefined) }
    catch (e) { throw picked ? new Error(`Base: ${(e as Error).message}`) : e }
    if (!reference) return null
    // It starts from the proposal on screen if that one is trained and compared with the same thing.
    const go = again && sketch.proposal && sigOf(sketch.against.layers) === sigOf(against.layers) ? sketch.proposal.layers : null
    const start = go && await arch.train(base, go, p.recipe, t('Training the proposal again', 'Tornant a entrenar la proposta'), reference.id, undefined, sketch.chain.at(-1) ?? null)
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
    if (!design && !auto && !goal.trim()) { setError(t('Write what you want the LLM to try.', "Escriu què vols que intenti l'LLM.")); return }
    const tokens = dec(f.tokens), changes = dec(edits), longest = provider?.models.find(m => m.id === mid)?.max_tokens
    if (f.tokens.trim() ? tokens === null || !Number.isInteger(tokens) || tokens < 1 || tokens > (longest ?? 1e7) : pid === 'claude') { setMore(m => ({ ...m, reply: true })); setError(t(`“Max tokens”: enter an integer between 1 and ${grouped(longest ?? 1e7)}.`, `«Tokens màxims»: escriu un enter entre 1 i ${grouped(longest ?? 1e7)}.`)); return }
    if (statements && (changes === null || !Number.isInteger(changes) || changes < 1 || changes > most)) { setMore(m => ({ ...m, reply: true })); setError(t(`“Max changes per proposal”: enter an integer between 1 and ${grouped(most)}.`, `«Canvis màxims per proposta»: escriu un enter entre 1 i ${grouped(most)}.`)); return }
    const context = known ?? dec(f.context)
    if (!design && (context === null || !Number.isInteger(context) || context < 1)) { setMore(m => ({ ...m, reply: true })); setError(t('“Model context”: enter an integer greater than 0.', '«Context del model»: escriu un enter més gran que 0.')); return }
    const budget = { queries: dec(tools.queries), trials: dec(tools.trials), threshold: dec(tools.threshold) }
    const whole = (v: number | null, min: number, max: number) => v !== null && Number.isInteger(v) && v >= min && v <= max
    if (useTools && !(whole(budget.queries, 0, 100) && whole(budget.trials, 0, 50))) { setError(t('Enter between 0 and 100 queries and between 0 and 50 trials.', 'Escriu entre 0 i 100 consultes i entre 0 i 50 proves.')); return }
    if (useTools && !whole(budget.threshold, 1, 1e8)) { setMore(m => ({ ...m, reply: true })); setError(t('“Send all the weights up to”: enter an integer greater than 0.', '«Envia tots els pesos fins a»: escriu un enter més gran que 0.')); return }
    const spec = auto ? readAuto() : null
    if (typeof spec === 'string') {
      if (STOPS.slice(3).some(x => spec.startsWith(quoted(x.text())))) setMore(m => ({ ...m, stops: true }))
      setError(spec); return
    }
    setBusy('prep')
    try {
      setPref({ provider: pid, model: mid, effort })
      const common = { mode, provider: pid, model: mid, effort: level || null, max_tokens: tokens, base, goal, auto: spec }
      const ready = design ? await prepareArch() : null
      if (design && !ready) { setBusy(''); return }
      const pre = await call<Preview>(`/models/${model.name}/preview`, ready ? { ...common, arch: ready.arch } : {
        ...common, protocol: protocol!.id, max_changes: statements ? changes : Math.min(64, model.structure.params), context, tools: useTools ? budget : null,
        evaluation: fresh ? draft.evaluation!.id : null,
        excluded: draft.changes.filter(c => !c.on).map(({ on: _, before: __, ...c }) => c),
        // The round on screen already goes in `evaluation`, if it does.
        history: draft.rounds.filter(r => !fresh || r.sig !== sig).flatMap(r => r.evaluation?.id ?? []).slice(-20),
      })
      setBusy('')
      setMeta(ready?.about ?? null)
      if (pre.local) await send(pre, ready?.about ?? null); else if (onScreen.current === base) setPreview(pre)
      else setError(t('You switched versions while the request was being prepared, so it was not sent. Ask again.', "Has canviat de versió mentre es preparava la petició i no s'ha enviat. Torna-la a demanar."))
    } catch (e) { fail(e); setBusy('') }
  }
  const field = (k: keyof typeof f, text: string, unit: string, hint?: string) => (
    <label>{text}<span className="unit"><input inputMode="decimal" value={f[k]} placeholder={hint} onChange={e => { setF({ ...f, [k]: e.target.value }); setError('') }} />{unit}</span></label>
  )
  const metric = (id: string) => metrics.find(m => m.id === id) ?? metrics[0]
  const setCriterion = (i: number, c: Partial<(typeof crit)[0]>) => { setCrit(crit.map((x, j) => j === i ? { ...x, ...c } : x)); setError('') }
  const free = metrics.filter(m => !crit.some(c => c.metric === m.id))
  /** The limits that are set, to say what is being authorized. */
  const rounds = dec(f.rounds) ?? 0
  const bounds = [f.rounds.trim() && t(plural(rounds, 'round', 'rounds'), plural(rounds, 'ronda', 'rondes')), f.seconds.trim() && `${f.seconds.trim()} min`, f.usd.trim() && t(`$${f.usd.trim()}`, `${f.usd.trim()} $`)].filter(Boolean).join(', ')
  const host = preview && new URL(preview.url).host
  const dead = provider?.error
  /** What a protocol of one's own sends is only known by reading the request. */
  const own = protocol && !protocol.builtin ? protocol : null
  const later = own ? t(`what the protocol ${quoted(own.name)} writes after each round`, `el que el protocol ${quoted(own.name)} escrigui després de cada ronda`) : familyOf(model).later(useTools)
  return (
    <form className="ask" onSubmit={e => { e.preventDefault(); void prepare() }}>
      <div className="ask-modes">
      {model.trainable && <div className="segmented" role="group" aria-label={t('What the LLM should propose', "Què ha de proposar l'LLM")}>
        <button type="button" aria-pressed={!design} disabled={busy !== ''} onClick={() => { onMode('weights'); setError('') }}>{t('Weights', 'Pesos')}</button>
        <button type="button" aria-pressed={design} disabled={busy !== ''} onClick={() => { onMode('architecture'); setError('') }}>{t('Architecture', 'Arquitectura')}</button>
      </div>}
      <div className="segmented" role="group" aria-label={t('How the LLM iterates', "Com itera l'LLM")}>
        <button type="button" aria-pressed={!auto} disabled={busy !== ''} onClick={() => { setAuto(false); setError('') }}>{t('Round by round', 'Ronda a ronda')}</button>
        <button type="button" aria-pressed={auto} disabled={busy !== ''} onClick={() => { setAuto(true); setError('') }}>{t('Automatic', 'Automàtic')}</button>
      </div>
      </div>
      {auto && <>
        <p className="muted">{t(`The LLM proposes, it is ${design ? 'trained' : 'evaluated'} and it proposes again, without asking you anything, until every criterion is met or a stop control trips.`,
          `L'LLM proposa, ${design ? "s'entrena" : "s'avalua"} i torna a proposar, sense demanar-te res, fins que es compleixen tots els criteris o salta un control d'aturada.`)}</p>
        <fieldset>
          <legend>{t('Criteria', 'Criteris')}</legend>
          {crit.map((c, i) => {
            const m = metric(c.metric), name = i ? t(`Condition ${i}`, `Condició ${i}`) : t('Main metric', 'Mètrica principal')
            return <div className="criterion" key={c.metric}>
              <span className="muted small">{name}</span>
              <select aria-label={name} value={c.metric} onChange={e => setCriterion(i, { metric: e.target.value, target: '' })}>
                {metrics.filter(x => x.id === c.metric || free.includes(x)).map(x => <option key={x.id} value={x.id}>{x.label}</option>)}
              </select>
              <span className="unit">{sign(m)}<input inputMode="decimal" aria-label={`${m.label}, ${m.better === 'max' ? t('minimum', 'mínim') : t('maximum', 'màxim')}`} value={c.target} placeholder={decimal(String(m.example))} onChange={e => setCriterion(i, { target: e.target.value })} /><span>{m.unit}</span></span>
              {i > 0 && <button type="button" className="icon" aria-label={t(`Remove the condition ${m.label}`, `Treu la condició ${m.label}`)} onClick={() => { setCrit(crit.filter((_, j) => j !== i)); setError('') }}><X size={16} /></button>}
            </div>
          })}
          {free.length > 0 && <button type="button" className="link" onClick={() => setCrit([...crit, { metric: free[0].id, target: '' }])}><Plus size={14} aria-hidden />{t('Add a condition', 'Afegeix una condició')}</button>}
          {design && <>
            <button type="button" className="link" onClick={() => { setCrit([{ metric: 'params_cut', target: '50' }, { metric: 'drop', target: '1' }]); setError('') }}><Minimize2 size={14} aria-hidden />{t('Simplify without losing performance', 'Simplifica sense perdre rendiment')}</button>
            <p className="muted small">{t('Fills in the criteria to look for a network with half the parameters that loses at most 1 percentage point of accuracy. You can change the figures, or swap parameters for operations per prediction.', 'Omple els criteris per buscar una xarxa amb la meitat de paràmetres que perdi com a màxim 1 punt percentual de precisió. Pots canviar les xifres, o els paràmetres per les operacions per predicció.')}</p>
          </>}
          {design ? <p className="muted small">{t('The best architecture is the one meeting most criteria. Among those tied, because the difference may be chance, the one with fewest parameters is kept.', 'La millor arquitectura és la que compleix més criteris. Entre les que empaten, perquè la diferència de resultat pot ser atzar, es queda la que té menys paràmetres.')}</p>
            : crit.length > 1 && <p className="muted small">{t('The best round is the one meeting most conditions. On a tie, the main metric decides.', 'La millor ronda és la que compleix més condicions. Si empaten, decideix la mètrica principal.')}</p>}
        </fieldset>
        <fieldset>
          <legend>{t('When it stops', "Quan s'atura")}</legend>
          <div className="stops">{STOPS.slice(0, 3).map(s => <Fragment key={s.id}>{field(s.id, s.text(), s.unit(), t('No limit', 'Sense límit'))}</Fragment>)}</div>
          <details className="settings" open={more.stops} onToggle={e => { const stops = e.currentTarget.open; setMore(m => ({ ...m, stops })) }}>
            <summary>{t('More stop controls', "Més controls d'aturada")}</summary>
            <div className="stops">{STOPS.slice(3).map(s => <Fragment key={s.id}>{field(s.id, s.text(), s.unit(), t('No limit', 'Sense límit'))}</Fragment>)}</div>
          </details>
          <p className="muted small">{t('An empty field stops nothing, but rounds, time or cost must be set. It also stops if every criterion is met, if the provider rejects the key or the request, or if you press “Stop”.', "Un camp buit no atura res, però cal posar rondes, temps o cost. També s'atura si es compleixen tots els criteris, si el proveïdor rebutja la clau o la petició, o si prems «Atura».")}</p>
        </fieldset>
        {f.usd.trim() !== '' && <div className="ask-row fields">
          {field('input', t('Input price', "Preu d'entrada"), '$/M tokens')}
          {field('output', t('Output price', 'Preu de sortida'), '$/M tokens')}
          <p className="muted small">{provider?.models.find(m => m.id === mid)?.price ? t("Anthropic's prices as checked on 2026-12-25. Correct them if they have changed.", "Preus d'Anthropic consultats el 25-12-2026. Corregeix-los si han canviat.")
            : t("We do not have this model's price. Look it up on the provider's website.", "No tenim el preu d'aquest model. Mira'l al web del proveïdor.")}</p>
        </div>}
      </>}
      {design && <ArchFields s={arch.settings} names={names} disabled={busy !== ''} onChange={s => { arch.setSettings(s); setError('') }} />}
      <label htmlFor="goal">{auto || design ? t('Instruction for the LLM (optional)', "Indicació per a l'LLM (opcional)") : t('Goal for the LLM', "Objectiu per a l'LLM")}</label>
      <textarea id="goal" rows={2} maxLength={2000} value={goal} onChange={e => { setGoal(e.target.value); setError('') }} aria-describedby="ask-error"
        placeholder={design ? t('For example: the smallest one that keeps the hits', 'Per exemple: la més petita que mantingui els encerts')
          : t('For example: fix the class 1 errors without losing class 0 hits', 'Per exemple: arregla els errors de la classe 1 sense perdre encerts de la classe 0')} />
      <div className="ask-row">
        <label>{t('Provider', 'Proveïdor')}
          <select value={pid} disabled={!providers} onChange={e => { setError(''); choose(providers!.find(x => x.id === e.target.value)!) }}>
            {!providers && <option>{t('Checking…', 'Comprovant…')}</option>}
            {providers?.map(x => <option key={x.id} value={x.id}>{x.label}{x.local ? ' (local)' : ''}</option>)}
          </select>
        </label>
        <label>Model
          <select value={mid} disabled={!provider?.models.length} onChange={e => chooseModel(provider!, e.target.value)}>
            {!provider?.models.length && <option value="">{t('None available', 'Cap de disponible')}</option>}
            {provider?.models.map(m => <option key={m.id} value={m.id}>{m.name}</option>)}
          </select>
        </label>
        <label>Effort
          <select value={level} disabled={!efforts.length} onChange={e => { setError(''); setEffort(e.target.value as Effort | '') }}>
            <option value="">{t('Default', 'Per defecte')}</option>
            {efforts.map(x => <option key={x} value={x}>{effortName(x)}</option>)}
          </select>
        </label>
      </div>
      {!design && <div className="protocol">
        <div className="ask-row">
          <label>Protocol
            <select value={protocol?.id ?? ''} disabled={!protocol || busy !== ''} aria-describedby="protocol-about" onChange={e => { setError(''); onProtocol(e.target.value) }}>
              {!protocol && <option value="">{failed ? t('None available', 'Cap de disponible') : t('Loading…', 'Carregant…')}</option>}
              {protocols?.map(x => <option key={x.id} value={x.id}>{x.name}{x.error ? t(' (with an error)', ' (amb un error)') : ''}</option>)}
            </select>
          </label>
          <button type="button" className="link" ref={opener} disabled={!protocol || busy !== ''} onClick={onManage}>{t('View and manage', 'Veure i gestionar')}<span className="sr"> {t('protocols', 'protocols')}</span></button>
        </div>
        <p id="protocol-about" className="muted small">{protocol && `${protocol.description}${protocol.builtin ? '' : ` ${kindOf(protocol)}.`}`}</p>
        {(protocol?.error || failed) && <p className="note"><span className="error">{protocol?.error || failed}</span> <button type="button" className="link" onClick={() => void onReload()}><RefreshCw size={14} aria-hidden />{t('Check again', 'Torna-ho a comprovar')}</button></p>}
      </div>}
      {!design && protocol?.tools !== 'no' && <div className="tools">
        <label className="check"><input type="checkbox" checked={useTools} disabled={busy !== '' || protocol?.tools === 'always'} onChange={e => { setTools({ ...tools, on: e.target.checked }); setError('') }} />{t('Can query and try', 'Pot consultar i provar')}</label>
        {useTools && <div className="ask-row fields">
          {([['queries', t('Max queries per round', 'Consultes màximes per ronda'), t('queries', 'consultes')], ['trials', t('Max trials per round', 'Proves màximes per ronda'), t('trials', 'proves')]] as const).map(([k, text, unit]) =>
            <label key={k}>{text}<span className="unit"><input inputMode="numeric" value={tools[k]} onChange={e => { setTools({ ...tools, [k]: e.target.value }); setError('') }} />{unit}</span></label>)}
          <p className="muted small">{t('Before proposing, the LLM can read weights and activations and try changes. It only sees one half of validation; the other half decides.',
            "Abans de proposar, l'LLM pot llegir pesos i activacions i provar canvis. Només veu una meitat de la validació; l'altra meitat decideix.")}</p>
        </div>}
      </div>}
      <details className="settings" open={more.reply} onToggle={e => { const reply = e.currentTarget.open; setMore(m => ({ ...m, reply })) }}>
        <summary>{t('Reply options', 'Opcions de la resposta')} <span className="muted small">{f.tokens.trim() || t('unlimited', 'sense límit de')} tokens{statements && `, ${edits} ${t('changes', 'canvis')}`}</span></summary>
        <div className="ask-row fields">
          {field('tokens', t('Max tokens per reply', 'Tokens màxims per resposta'), 'tokens', t('No limit', 'Sense límit'))}
          {statements && <label>{t('Max changes per proposal', 'Canvis màxims per proposta')}<span className="unit"><input inputMode="numeric" value={edits} onChange={e => { setMaxEdits(e.target.value); setError('') }} />{t('changes', 'canvis')}</span></label>}
          {!design && !known && field('context', t('Model context', 'Context del model'), 'tokens')}
          {useTools && <label>{t('Send all the weights up to', 'Envia tots els pesos fins a')}<span className="unit"><input inputMode="numeric" value={tools.threshold} onChange={e => { setTools({ ...tools, threshold: e.target.value }); setError('') }} />tokens</span></label>}
          <p className="muted small">{t('Reasoning uses tokens too. If replies come out cut off, raise them or lower the effort.', "El raonament també gasta tokens. Si les respostes surten tallades, apuja'ls o baixa l'effort.")}</p>
        </div>
      </details>
      {design && again && <p className="note">{t('The LLM will get the proposal on screen and its result, and start from it, if the reference is the same. To use another one, restore it from the list.', "L'LLM rebrà la proposta en pantalla i el seu resultat, i en partirà, si la referència és la mateixa. Si en vols fer servir una altra, recupera-la de la llista.")}</p>}
      {design && sketch.proposal && !sketch.trained && <p className="note">{t('The proposal on screen is not trained. If you ask for another round, the LLM will know nothing about it and will replace it.', "La proposta en pantalla no està entrenada. Si demanes una altra ronda, l'LLM no en sabrà res i la substituirà.")}</p>}
      {!design && !auto && on > 0 && <p className="note">{fresh ? t('The LLM will get the current patch and what it fixed and broke. The new proposal will replace it, and you can restore it.', "L'LLM rebrà la millora actual i què ha arreglat i espatllat. La proposta nova la substituirà, i la podràs recuperar.")
        : t('The patch is not evaluated. If you want the LLM to know its effect, evaluate it first.', "La millora no està avaluada. Si vols que l'LLM en sàpiga l'efecte, avalua-la abans.")}</p>}
      {busy === 'prep' && arch.job && <p className="working training" role="status">{arch.job.text}… <progress value={arch.job.progress} aria-label={arch.job.text} /><button type="button" className="btn" disabled={!arch.job.id} onClick={() => void arch.cancel().catch(e => setError(e.message))}><X size={16} aria-hidden />{t('Cancel', 'Cancel·la')}</button></p>}
      {busy === 'send' && <p className="working" role="status">{auto ? t('Starting…', 'Engegant…') : t(`${provider?.label} is preparing a proposal…`, `${provider?.label} està preparant una proposta…`)}</p>}
      {busy === 'send' && live && <Steps steps={live.steps} budget={live.budget} />}
      {dead && <p className="note">{dead} <button type="button" className="link" onClick={load}><RefreshCw size={14} aria-hidden />{t('Check again', 'Torna-ho a comprovar')}</button></p>}
      <p id="ask-error" className="error" aria-live="polite">{error}</p>
      <div className="actions">
        {busy === 'send'
          ? <button type="button" className="btn" disabled={!job} onClick={() => job && void call(`/jobs/${job}/cancel`, undefined, 'POST').catch(e => setError(e.message))}><X size={16} aria-hidden />{t('Stop waiting', "Deixa d'esperar")}</button>
          : <button className={on && !design ? 'btn' : 'btn primary'} disabled={!mid || busy !== '' || !!preview || !!arch.job || (!design && (!protocol || !!protocol.error))}><Sparkles size={16} aria-hidden />{provider && !provider.local ? (auto ? t('Review and start', 'Revisa i engega') : again ? t('Review another round', 'Revisa una altra ronda') : t('Review the request', 'Revisa la petició'))
            : auto ? t('Start', 'Engega') : again ? t('Ask for another round', 'Demana una altra ronda') : design ? t('Ask for an architecture', 'Demana una arquitectura') : t('Ask for a patch', 'Demana una millora')}</button>}
      </div>
      {preview && (
        <div className="preview">
          <h3>{t('This will leave your computer for', 'Això sortirà del teu ordinador cap a')} {host}</h3>
          {design ? <p>{arch.settings.objective === 'new' && !arch.settings.source ? t("The reference's result, without saying which architecture it is", "El resultat de la referència, sense dir quina arquitectura és") : t('The architecture and its results', "L'arquitectura i els seus resultats")}{t(', the validation points fixed, broken or misclassified, and your instruction. There are no weights, training points or test points.', ", els punts de validació arreglats, espatllats o mal classificats i la teva indicació. No hi ha pesos, ni punts d'entrenament, ni de prova.")}</p>
            : <p>{own ? t(`What the protocol ${quoted(own.name)} writes. All of it is in the request below: check it before sending.`, `El que escriu el protocol ${quoted(own.name)}. És tot a la petició de sota: revisa-la abans d'enviar-la.`) : familyOf(model).sent(fresh, useTools)}</p>}
          {useTools && <p className="warn"><TriangleAlert size={16} aria-hidden />{t(`You authorize the whole round: after this first request, up to ${tools.queries} queries and ${tools.trials} trials are answered and sent without asking you again. You can stop it at any time, and everything sent is saved.`,
            `Autoritzes la ronda sencera: després d'aquesta primera petició, es responen i s'envien fins a ${tools.queries} consultes i ${tools.trials} proves sense tornar-te a preguntar. La pots aturar quan vulguis, i tot el que s'envia queda desat.`)}</p>}
          {auto && <p className="warn"><TriangleAlert size={16} aria-hidden />{t(`You authorize every request needed up to the first limit: ${bounds}. This is the first one. The next ones will be sent without asking you and will add ${design ? 'the architectures tried, their results and the validation points they fixed or broke' : later}. If you close the page, the iteration goes on.`,
            `Autoritzes totes les peticions que calguin fins al primer límit: ${bounds}. Aquesta és la primera. Les següents s'enviaran sense preguntar-te res i hi afegiran ${design ? 'les arquitectures provades, els seus resultats i els punts de validació que han arreglat o espatllat' : later}. Si tanques la pàgina, la iteració continua.`)}</p>}
          <pre tabIndex={0} aria-label={t('Full content of the request', 'Contingut complet de la petició')}>{JSON.stringify(preview.request, null, 2).replaceAll('\\n', '\n')}</pre>
          <div className="actions">
            <button type="button" className="btn primary" onClick={() => void send(preview, meta)}><Send size={16} aria-hidden />{auto ? t(`Authorize and start with ${host}`, `Autoritza i engega amb ${host}`) : t(`Send to ${host}`, `Envia a ${host}`)}</button>
            <button type="button" className="btn" onClick={() => setPreview(null)}>{auto ? t("Don't start it", "No l'engeguis") : t("Don't send it", "No l'enviïs")}</button>
          </div>
        </div>
      )}
    </form>
  )
}
