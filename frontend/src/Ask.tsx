import { Plus, RefreshCw, Send, Sparkles, TriangleAlert, X } from 'lucide-react'
import { Fragment, useEffect, useRef, useState, type RefObject } from 'react'
import { call, run, type Budget, type Change, type Step, type Op, type Effort, type Limits, type Preview, type Proposal, type Protocol, type Provider, type Run } from './api'
import { decimal, grouped, lang, quoted, t } from './i18n'
import { lacking } from './Measures'
import { aim, amount, items, plural, sign, signature } from './model'
import type { Props } from './Patch'
import { kindOf } from './Protocols'
import { effortName } from './Provenance'
import { Steps } from './Steps'
import { later, sent } from './views'
import { say } from './views/common'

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

export default function Ask({ model, base, draft, fresh, keep, measuring, onMeasure, onCancelMeasure, onRefresh, goal, setGoal, protocols, protocol, failed, opener, onProtocol, onReload, onManage, onProposal, onRun, onError }: AskProps) {
  const { metrics, can: { measure } } = model
  const [providers, setProviders] = useState<Provider[] | null>(null)
  const [pid, setPid] = useState(pref().provider ?? '')
  const [mid, setMid] = useState(pref().model ?? '')
  const [effort, setEffort] = useState<Effort | ''>(pref().effort ?? '')
  const [auto, setAuto] = useState(false)
  const [f, setF] = useState({ ...START, input: '', output: '', tokens: '', context: String(CONTEXT) })
  /** Null until the user writes it: then it fits what the protocol accepts. */
  const [maxEdits, setMaxEdits] = useState<string | null>(null)
  /** A null target is one the user has not written: the first one of a model with a card then starts from what there is now. */
  const [crit, setCrit] = useState<{ metric: string; target: string | null }[]>([{ metric: metrics[0]?.id ?? '', target: null }])
  /** Set once the version has been measured, to go on with what was asked for. */
  const [resume, setResume] = useState<{ base: string; go: boolean } | null>(null)
  const [measured, setMeasured] = useState(false)
  /** `on` is null until the user chooses: then it depends on the size of the model. */
  const [tools, setTools] = useState({ on: null as boolean | null, queries: '20', trials: '5', threshold: String(LARGE) })
  const [live, setLive] = useState<{ steps: Step[]; budget: Budget } | null>(null)
  const [preview, setPreview] = useState<Preview | null>(null)
  const [busy, setBusy] = useState<'' | 'measure' | 'prep' | 'send'>('')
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
  useEffect(() => { setPreview(null); setMeasured(false) }, [base, goal, mid, effort, auto, f, crit, sig, fresh, tools, maxEdits, protocol?.id, lang])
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
  const statements = protocol?.reply === 'statements'
  const most = Math.min(protocol?.max_statements ?? Infinity, model.structure.params)
  const edits = maxEdits ?? String(Math.min(64, most))
  const useTools = protocol?.tools !== 'no' && (protocol?.tools === 'always' || (tools.on ?? model.weight_tokens > (dec(tools.threshold) ?? LARGE)))
  const known = provider?.models.find(m => m.id === mid)?.context
  /** The current patch goes with the request: with its effect if it is evaluated, or as it is in a model that is not measured. */
  const current = measure ? fresh : on > 0
  const version = model.versions.find(v => v.id === base)!
  const unmeasured = measure && !!model.can.on_demand && !version.evaluation.val
  const now = version.evaluation.val?.metrics
  /** The evaluated rounds that go with the request. The one on screen already goes as the current patch. */
  const history = draft.rounds.filter(r => !fresh || r.sig !== sig).flatMap(r => r.evaluation?.id ?? []).slice(-20)
  const along = { earlier: history.length > 0, discarded: draft.changes.some(c => !c.on) }
  const metric = (id: string) => metrics.find(m => m.id === id) ?? metrics[0]
  /** The criteria of the form. There are none until the metrics are known. */
  const criteria = metrics.length ? crit.map((c, i) => {
    const m = metric(c.metric), here = now?.[m.id]
    const start = i === 0 && model.card && here !== undefined ? aim(m, here) : null
    return { m, here, target: c.target ?? (start === null ? '' : decimal(String(start))) }
  }) : []
  const again = current && draft.chain.length > 0

  const send = async (pre: Preview) => {
    setBusy('send'); setPreview(null)
    try {
      if (auto) onRun(await call<Run>(`/previews/${pre.id}/start`, undefined, 'POST'))
      else {
        const r = await run<Proposal & { changes: Change[]; ops: Op[] }>(`/previews/${pre.id}/send`, undefined, setJob, undefined,
          d => setLive(d as { steps: Step[]; budget: Budget }))
        if (r) onProposal(base, r)
      }
    } catch (e) { fail(e) }
    setBusy(''); setJob(''); setLive(null)
  }
  /** Reads the automatic form. Returns the error message if something does not add up. */
  const readAuto = () => {
    const wanted: { metric: string; target: number }[] = []
    for (const { m, target: written } of criteria) {
      const target = dec(written)
      if (target === null || m.min !== null && target < m.min || m.max !== null && target > m.max || (m.integer && !Number.isInteger(target))) {
        const range = m.min !== null && m.max !== null ? t(` between ${m.min} and ${m.max}`, ` entre ${m.min} i ${m.max}`)
          : m.min !== null ? t(` of ${m.min} or more`, ` de ${m.min} o més`) : m.max !== null ? t(` of ${m.max} or less`, ` de ${m.max} o menys`) : ''
        return t(`${quoted(say(m.label))}: enter ${m.integer ? 'an integer' : 'a value'}${range}.`, `${quoted(say(m.label))}: escriu un ${m.integer ? 'enter' : 'valor'}${range}.`)
      }
      wanted.push({ metric: m.id, target })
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
    if (on > 0 && !fresh) return t('Evaluate the patch first, so the iteration starts from its result. You can also discard it.', 'Avalua la millora abans, perquè la iteració parteixi del seu resultat. També la pots descartar.')
    return {
      criteria: wanted, limits, chain: draft.chain.slice(-200), price: priced ? { input, output } : null,
    }
  }
  const prepare = async () => {
    setError('')
    if (!auto && !goal.trim()) { setError(t('Write what you want the LLM to try.', "Escriu què vols que intenti l'LLM.")); return }
    if (unmeasured) return void measureFirst()
    const tokens = dec(f.tokens), changes = dec(edits), longest = provider?.models.find(m => m.id === mid)?.max_tokens
    if (f.tokens.trim() ? tokens === null || !Number.isInteger(tokens) || tokens < 1 || tokens > (longest ?? 1e7) : pid === 'claude') { setMore(m => ({ ...m, reply: true })); setError(t(`“Max tokens”: enter an integer between 1 and ${grouped(longest ?? 1e7)}.`, `«Tokens màxims»: escriu un enter entre 1 i ${grouped(longest ?? 1e7)}.`)); return }
    if (statements && (changes === null || !Number.isInteger(changes) || changes < 1 || changes > most)) { setMore(m => ({ ...m, reply: true })); setError(t(`“Max changes per proposal”: enter an integer between 1 and ${grouped(most)}.`, `«Canvis màxims per proposta»: escriu un enter entre 1 i ${grouped(most)}.`)); return }
    const context = known ?? dec(f.context)
    if (context === null || !Number.isInteger(context) || context < 1) { setMore(m => ({ ...m, reply: true })); setError(t('“Model context”: enter an integer greater than 0.', '«Context del model»: escriu un enter més gran que 0.')); return }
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
      const common = { provider: pid, model: mid, effort: level || null, max_tokens: tokens, base, goal, auto: spec }
      const pre = await call<Preview>(`/models/${model.name}/preview`, {
        ...common, protocol: protocol!.id, max_changes: statements ? changes : Math.min(64, model.structure.params), context, tools: useTools ? budget : null,
        evaluation: !current ? null : measure ? draft.evaluation!.id : await keep(), history,
        excluded: draft.changes.filter(c => !c.on).map(({ on: _, before: __, ...c }) => c),
      })
      setBusy('')
      if (pre.local) await send(pre); else if (onScreen.current === base) setPreview(pre)
      else setError(t('You switched versions while the request was being prepared, so it was not sent. Ask again.', "Has canviat de versió mentre es preparava la petició i no s'ha enviat. Torna-la a demanar."))
    } catch (e) {
      fail(e); setBusy('')
      // The files may have changed since the version was measured: the model says so.
      if (model.can.on_demand) void onRefresh()
    }
  }
  /** A version without figures is measured before anything is asked of the LLM. */
  const measureFirst = async () => {
    const blocked = model.evaluating?.allow ? t('To measure this version, first allow sending the weights, in the Evaluation panel.', "Per mesurar aquesta versió, primer permet enviar els pesos, al panell d'Avaluació.")
      : model.running?.error || model.evaluating?.error
    if (blocked) { setError(blocked); return }
    // A target that the user has not seen is theirs to check before anything starts.
    const unseen = auto && crit.some(c => c.target === null)
    setBusy('measure'); setMeasured(false)
    const why = await onMeasure(lacking(model, version))
    setBusy('')
    if (why) fail(new Error(t(`${version.name} could not be measured, so nothing was asked of the LLM. ${why} Ask again to retry.`,
      `No s'ha pogut mesurar ${version.name}, i no s'ha demanat res a l'LLM. ${why} Torna-ho a demanar per reintentar-ho.`)))
    else setResume({ base, go: !unseen })
  }
  useEffect(() => {
    if (!resume || unmeasured) return
    setResume(null)
    if (resume.base !== onScreen.current) setError(t('You switched versions while it was being measured, so nothing was asked. Ask again.', "Has canviat de versió mentre es mesurava i no s'ha demanat res. Torna-ho a demanar."))
    else if (resume.go) void prepare()
    else setMeasured(true)
  }, [resume, unmeasured])
  const field = (k: keyof typeof f, text: string, unit: string, hint?: string) => (
    <label>{text}<span className="unit"><input inputMode="decimal" value={f[k]} placeholder={hint} onChange={e => { setF({ ...f, [k]: e.target.value }); setError('') }} />{unit}</span></label>
  )
  const setCriterion = (i: number, c: Partial<(typeof crit)[0]>) => { setCrit(crit.map((x, j) => j === i ? { ...x, ...c } : x)); setError('') }
  const free = metrics.filter(m => !criteria.some(c => c.m.id === m.id))
  /** The limits that are set, to say what is being authorized. */
  const rounds = dec(f.rounds) ?? 0
  const bounds = [f.rounds.trim() && t(plural(rounds, 'round', 'rounds'), plural(rounds, 'ronda', 'rondes')), f.seconds.trim() && `${f.seconds.trim()} min`, f.usd.trim() && t(`$${f.usd.trim()}`, `${f.usd.trim()} $`)].filter(Boolean).join(', ')
  const host = preview && new URL(preview.url).host
  const dead = provider?.error
  /** What a protocol of one's own sends is only known by reading the request. */
  const own = protocol && !protocol.builtin ? protocol : null
  const next = own ? t(`what the protocol ${quoted(own.name)} writes after each round`, `el que el protocol ${quoted(own.name)} escrigui després de cada ronda`) : later(model, useTools)
  return (
    <form className="ask" onSubmit={e => { e.preventDefault(); void prepare() }}>
      {measure && (metrics.length > 0 || !!model.card) && <div className="segmented" role="group" aria-label={t('How the LLM iterates', "Com itera l'LLM")}>
        <button type="button" aria-pressed={!auto} disabled={busy !== ''} onClick={() => { setAuto(false); setError('') }}>{t('Round by round', 'Ronda a ronda')}</button>
        <button type="button" aria-pressed={auto} disabled={busy !== ''} onClick={() => { setAuto(true); setError('') }}>{t('Automatic', 'Automàtic')}</button>
      </div>}
      {auto && <>
        <p className="muted">{t('The LLM proposes, it is evaluated and it proposes again, without asking you anything, until every criterion is met or a stop control trips.',
          "L'LLM proposa, s'avalua i torna a proposar, sense demanar-te res, fins que es compleixen tots els criteris o salta un control d'aturada.")}</p>
        <fieldset>
          <legend>{t('Criteria', 'Criteris')}</legend>
          {criteria.length === 0 && <p className="muted small">{t('The metrics, and what this version gives now, are known once it has been measured.', "Les mètriques, i el que dona ara aquesta versió, se saben un cop s'ha mesurat.")}</p>}
          {criteria.map(({ m, here, target }, i) => {
            const name = i ? t(`Condition ${i}`, `Condició ${i}`) : t('Main metric', 'Mètrica principal')
            return <div className="criterion" key={m.id}>
              <span className="muted small">{name}{model.card && here !== undefined && <><br />{t('now', 'ara')} {amount(m, here)}</>}</span>
              <select aria-label={name} value={m.id} onChange={e => setCriterion(i, { metric: e.target.value, target: null })}>
                {metrics.filter(x => x.id === m.id || free.includes(x)).map(x => <option key={x.id} value={x.id}>{say(x.label)}</option>)}
              </select>
              <span className="unit">{sign(m)}<input inputMode="decimal" aria-label={`${say(m.label)}, ${m.better === 'max' ? t('minimum', 'mínim') : t('maximum', 'màxim')}`} value={target} placeholder={m.example === null || model.card ? undefined : decimal(String(m.example))} onChange={e => setCriterion(i, { target: e.target.value })} /><span>{say(m.unit)}</span></span>
              {i > 0 && <button type="button" className="icon" aria-label={t(`Remove the condition ${say(m.label)}`, `Treu la condició ${say(m.label)}`)} onClick={() => { setCrit(crit.filter((_, j) => j !== i)); setError('') }}><X size={16} /></button>}
            </div>
          })}
          {criteria.length > 0 && free.length > 0 && <button type="button" className="link" onClick={() => setCrit([...crit, { metric: free[0].id, target: null }])}><Plus size={14} aria-hidden />{t('Add a condition', 'Afegeix una condició')}</button>}
          {crit.length > 1 && <p className="muted small">{t('The best round is the one meeting most conditions. On a tie, the main metric decides.', 'La millor ronda és la que compleix més condicions. Si empaten, decideix la mètrica principal.')}</p>}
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
      <label htmlFor="goal">{auto ? t('Instruction for the LLM (optional)', "Indicació per a l'LLM (opcional)") : t('Goal for the LLM', "Objectiu per a l'LLM")}</label>
      <textarea id="goal" rows={2} maxLength={2000} value={goal} onChange={e => { setGoal(e.target.value); setError('') }} aria-describedby="ask-error"
        placeholder={!measure ? t('For example: halve the weakest weights of the first layer', 'Per exemple: redueix a la meitat els pesos més petits de la primera capa')
          : model.view.boundary ? t('For example: fix the class 1 errors without losing class 0 hits', 'Per exemple: arregla els errors de la classe 1 sense perdre encerts de la classe 0')
          : metrics[0] ? t(`For example: improve ${quoted(say(metrics[0].label))} changing few weights`, `Per exemple: millora ${quoted(say(metrics[0].label))} canviant pocs pesos`) : undefined} />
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
      <div className="protocol">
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
      </div>
      {protocol?.tools !== 'no' && <div className="tools">
        <label className="check"><input type="checkbox" checked={useTools} disabled={busy !== '' || protocol?.tools === 'always'} onChange={e => { setTools({ ...tools, on: e.target.checked }); setError('') }} />{t('Can query and try', 'Pot consultar i provar')}</label>
        {useTools && <div className="ask-row fields">
          {([['queries', t('Max queries per round', 'Consultes màximes per ronda'), t('queries', 'consultes')], ['trials', t('Max trials per round', 'Proves màximes per ronda'), t('trials', 'proves')]] as const).map(([k, text, unit]) =>
            <label key={k}>{text}<span className="unit"><input inputMode="numeric" value={tools[k]} onChange={e => { setTools({ ...tools, [k]: e.target.value }); setError('') }} />{unit}</span></label>)}
          <p className="muted small">{!measure ? t('Before proposing, the LLM can read weights. The effect of a change is not measured.', "Abans de proposar, l'LLM pot llegir pesos. L'efecte d'un canvi no es mesura.")
            : model.can.inspect ? t('Before proposing, the LLM can read weights and activations and try changes.', "Abans de proposar, l'LLM pot llegir pesos i activacions i provar canvis.")
            : t('Before proposing, the LLM can read weights and try changes.', "Abans de proposar, l'LLM pot llegir pesos i provar canvis.")}
            {model.can.halves && ` ${t('It only sees one half of validation; the other half decides.', "Només veu una meitat de la validació; l'altra meitat decideix.")}`}</p>
        </div>}
      </div>}
      <details className="settings" open={more.reply} onToggle={e => { const reply = e.currentTarget.open; setMore(m => ({ ...m, reply })) }}>
        <summary>{t('Reply options', 'Opcions de la resposta')} <span className="muted small">{f.tokens.trim() || t('unlimited', 'sense límit de')} tokens{statements && `, ${edits} ${t('changes', 'canvis')}`}</span></summary>
        <div className="ask-row fields">
          {field('tokens', t('Max tokens per reply', 'Tokens màxims per resposta'), 'tokens', t('No limit', 'Sense límit'))}
          {statements && <label>{t('Max changes per proposal', 'Canvis màxims per proposta')}<span className="unit"><input inputMode="numeric" value={edits} onChange={e => { setMaxEdits(e.target.value); setError('') }} />{t('changes', 'canvis')}</span></label>}
          {!known && field('context', t('Model context', 'Context del model'), 'tokens')}
          {useTools && <label>{t('Send all the weights up to', 'Envia tots els pesos fins a')}<span className="unit"><input inputMode="numeric" value={tools.threshold} onChange={e => { setTools({ ...tools, threshold: e.target.value }); setError('') }} />tokens</span></label>}
          <p className="muted small">{t('Reasoning uses tokens too. If replies come out cut off, raise them or lower the effort.', "El raonament també gasta tokens. Si les respostes surten tallades, apuja'ls o baixa l'effort.")}</p>
        </div>
      </details>
      {!auto && on > 0 && <p className="note">{!measure ? t('The LLM will get the current patch, whose effect is not measured. The new proposal will replace it, and you can restore it.', "L'LLM rebrà la millora actual, sense saber-ne l'efecte perquè no es mesura. La proposta nova la substituirà, i la podràs recuperar.")
        : fresh ? `${model.can.examples ? t('The LLM will get the current patch and what it fixed and broke.', "L'LLM rebrà la millora actual i què ha arreglat i espatllat.")
        : t('The LLM will get the current patch and what it gave.', "L'LLM rebrà la millora actual i què ha donat.")} ${t('The new proposal will replace it, and you can restore it.', 'La proposta nova la substituirà, i la podràs recuperar.')}`
        : t('The patch is not evaluated. If you want the LLM to know its effect, evaluate it first.', "La millora no està avaluada. Si vols que l'LLM en sàpiga l'efecte, avalua-la abans.")}</p>}
      {unmeasured && !busy && <p className="note">{t(`${version.name} is not measured yet. It is measured first, before anything is asked of the LLM.`, `${version.name} encara no s'ha mesurat. Es mesura primer, abans de demanar res a l'LLM.`)}</p>}
      {busy === 'measure' && <div className="measure">
        <p role="status">{t(`Measuring ${version.name}…`, `Mesurant ${version.name}…`)}</p>
        <div><progress value={measuring?.progress ?? 0} aria-label={t('Measurement progress', 'Progrés de la mesura')} />
          <button type="button" className="btn" disabled={!measuring?.id} onClick={onCancelMeasure}><X size={16} aria-hidden />{t('Cancel', 'Cancel·la')}</button></div>
      </div>}
      {measured && <p className="note" role="status">{t(`${version.name} is measured. The first target starts a little better than what it gives now: check the criteria and start.`,
        `${version.name} ja està mesurada. El primer objectiu parteix d'una mica millor que el que dona ara: revisa els criteris i engega.`)}</p>}
      {busy === 'send' && <p className="working" role="status">{auto ? t('Starting…', 'Engegant…') : t(`${provider?.label} is preparing a proposal…`, `${provider?.label} està preparant una proposta…`)}</p>}
      {busy === 'send' && live && <Steps steps={live.steps} budget={live.budget} />}
      {dead && <p className="note">{dead} <button type="button" className="link" onClick={load}><RefreshCw size={14} aria-hidden />{t('Check again', 'Torna-ho a comprovar')}</button></p>}
      <p id="ask-error" className="error" aria-live="polite">{error}</p>
      <div className="actions">
        {busy === 'send'
          ? <button type="button" className="btn" disabled={!job} onClick={() => job && void call(`/jobs/${job}/cancel`, undefined, 'POST').catch(e => setError(e.message))}><X size={16} aria-hidden />{t('Stop waiting', "Deixa d'esperar")}</button>
          : <button className={on ? 'btn' : 'btn primary'} disabled={!mid || busy !== '' || !!preview || !protocol || !!protocol.error}><Sparkles size={16} aria-hidden />{provider && !provider.local ? (auto ? t('Review and start', 'Revisa i engega') : again ? t('Review another round', 'Revisa una altra ronda') : t('Review the request', 'Revisa la petició'))
            : auto ? t('Start', 'Engega') : again ? t('Ask for another round', 'Demana una altra ronda') : t('Ask for a patch', 'Demana una millora')}</button>}
      </div>
      {preview && (
        <div className="preview">
          <h3>{t('This will leave your computer for', 'Això sortirà del teu ordinador cap a')} {host}</h3>
          <p>{own ? t(`What the protocol ${quoted(own.name)} writes. All of it is in the request below: check it before sending.`, `El que escriu el protocol ${quoted(own.name)}. És tot a la petició de sota: revisa-la abans d'enviar-la.`) : sent(model, current, useTools, along)}</p>
          {useTools && <p className="warn"><TriangleAlert size={16} aria-hidden />{t(`You authorize the whole round: after this first request, up to ${tools.queries} queries and ${tools.trials} trials are answered and sent without asking you again. You can stop it at any time, and everything sent is saved.`,
            `Autoritzes la ronda sencera: després d'aquesta primera petició, es responen i s'envien fins a ${tools.queries} consultes i ${tools.trials} proves sense tornar-te a preguntar. La pots aturar quan vulguis, i tot el que s'envia queda desat.`)}</p>}
          {auto && <p className="warn"><TriangleAlert size={16} aria-hidden />{t(`You authorize every request needed up to the first limit: ${bounds}. This is the first one. The next ones will be sent without asking you and will add ${next}. If you close the page, the iteration goes on.`,
            `Autoritzes totes les peticions que calguin fins al primer límit: ${bounds}. Aquesta és la primera. Les següents s'enviaran sense preguntar-te res i hi afegiran ${next}. Si tanques la pàgina, la iteració continua.`)}</p>}
          <pre tabIndex={0} aria-label={t('Full content of the request', 'Contingut complet de la petició')}>{JSON.stringify(preview.request, null, 2).replaceAll('\\n', '\n')}</pre>
          <div className="actions">
            <button type="button" className="btn primary" onClick={() => void send(preview)}><Send size={16} aria-hidden />{auto ? t(`Authorize and start with ${host}`, `Autoritza i engega amb ${host}`) : t(`Send to ${host}`, `Envia a ${host}`)}</button>
            <button type="button" className="btn" onClick={() => setPreview(null)}>{auto ? t("Don't start it", "No l'engeguis") : t("Don't send it", "No l'enviïs")}</button>
          </div>
        </div>
      )}
    </form>
  )
}
