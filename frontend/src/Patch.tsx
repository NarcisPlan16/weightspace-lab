import { Plus, RefreshCw, Send, Sparkles, Square, TriangleAlert, X } from 'lucide-react'
import { Fragment, useEffect, useState } from 'react'
import { call, run, type Change, type DraftChange, type Effort, type Limits, type Model, type Preview, type Proposal, type Provider, type Run } from './api'
import { amount, clock, de, fmt, key, label, plural, sign, signature, signed, usd, type Draft, type Round } from './model'

interface Props {
  model: Model; base: string; baseName: string; draft: Draft; run: Run | null
  /** El pegat actual està avaluat i no ha canviat des d'aleshores. */
  fresh: boolean
  onProposal: (base: string, p: Proposal & { changes: Change[] }) => void
  onRun: (r: Run) => void; onRecover: (r: Round) => void
  onToggle: (keys: string[], on: boolean) => void; onRemove: (k: string) => void
}
const PREF = 'weightspace-llm'
interface Pref { provider?: string; model?: string; effort?: Effort | '' }
const EFFORT: Record<Effort, string> = { low: 'Baix', medium: 'Mitjà', high: 'Alt', xhigh: 'Molt alt', max: 'Màxim' }
const pref = (): Pref => { try { return JSON.parse(localStorage.getItem(PREF) ?? '{}') } catch { return {} } }

export default function Patch(p: Props) {
  const active = p.run?.status === 'running'
  return (
    <div className="pane">
      <div className="pane-head"><div><h2>Pegat</h2><p className="muted">Parteix {de(p.baseName)}. Demana canvis a un LLM o edita pesos a la matriu.</p></div></div>
      {p.run && (active || p.run.base === p.base) && <RunPanel key={p.run.id} run={p.run} here={p.run.base === p.base} />}
      <div hidden={active}><Ask {...p} /></div>
      <Rounds {...p} />
      <Changes {...p} />
      {p.draft.chain.map(id => p.draft.library[id]).filter(Boolean).map(x => <Provenance key={x.id} p={x} />)}
    </div>
  )
}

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

function Ask({ model, base, draft, fresh, onProposal, onRun }: Props) {
  const [providers, setProviders] = useState<Provider[] | null>(null)
  const [pid, setPid] = useState(pref().provider ?? '')
  const [mid, setMid] = useState(pref().model ?? '')
  const [effort, setEffort] = useState<Effort | ''>(pref().effort ?? '')
  const [auto, setAuto] = useState(false)
  const [goal, setGoal] = useState('')
  const [f, setF] = useState({ ...START, input: '', output: '', tokens: '', edits: '64' })
  const [crit, setCrit] = useState([{ metric: model.metrics[0].id, target: '' }])
  const [preview, setPreview] = useState<Preview | null>(null)
  const [busy, setBusy] = useState<'' | 'prep' | 'send'>('')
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
  useEffect(() => setPreview(null), [base, goal, mid, effort, auto, f, crit, sig, fresh])
  const provider = providers?.find(x => x.id === pid)
  const efforts = provider?.models.find(m => m.id === mid)?.efforts ?? []
  // Un nivell que el model triat no admet no s'envia.
  const level = effort && efforts.includes(effort) ? effort : ''
  const on = draft.changes.filter(c => c.on).length
  const again = fresh && draft.chain.length > 0

  const send = async (pre: Preview) => {
    setBusy('send'); setPreview(null)
    try {
      if (auto) onRun(await call<Run>(`/previews/${pre.id}/start`, undefined, 'POST'))
      else {
        const r = await run<Proposal & { changes: Change[] }>(`/previews/${pre.id}/send`, undefined, setJob)
        if (r) onProposal(base, r)
      }
    } catch (e) { setError((e as Error).message) }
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
    if (on > 0 && !fresh) return 'Avalua el pegat abans, perquè la iteració parteixi del seu resultat. També el pots descartar.'
    return {
      criteria, limits, chain: draft.chain.slice(-200), price: priced ? { input, output } : null,
    }
  }
  const prepare = async () => {
    setError('')
    if (!auto && !goal.trim()) { setError("Escriu què vols que intenti l'LLM."); return }
    const tokens = dec(f.tokens), edits = dec(f.edits), most = provider?.models.find(m => m.id === mid)?.max_tokens
    if (f.tokens.trim() ? tokens === null || !Number.isInteger(tokens) || tokens < 1 || tokens > (most ?? 1e7) : pid === 'claude') { setError(`«Tokens màxims»: escriu un enter entre 1 i ${(most ?? 1e7).toLocaleString('ca')}.`); return }
    if (edits === null || !Number.isInteger(edits) || edits < 1 || edits > model.structure.params) { setError(`«Canvis màxims per pegat»: escriu un enter entre 1 i ${model.structure.params}, que són els paràmetres del model.`); return }
    const spec = auto ? readAuto() : null
    if (typeof spec === 'string') { setError(spec); return }
    setBusy('prep')
    try {
      try { localStorage.setItem(PREF, JSON.stringify({ provider: pid, model: mid, effort })) } catch { /* sense emmagatzematge */ }
      const pre = await call<Preview>(`/models/${model.name}/preview`, {
        provider: pid, model: mid, effort: level || null, max_tokens: tokens, max_changes: edits, base, goal, auto: spec,
        evaluation: fresh ? draft.evaluation!.id : null,
        excluded: draft.changes.filter(c => !c.on).map(({ on: _, before: __, ...c }) => c),
        history: draft.rounds.filter(r => r.sig !== sig).flatMap(r => r.evaluation?.id ?? []).slice(-20),
      })
      setBusy('')
      if (pre.local) await send(pre); else setPreview(pre)
    } catch (e) { setError((e as Error).message); setBusy('') }
  }
  const field = (k: keyof typeof f, text: string, unit: string, hint?: string) => (
    <label>{text}<span className="unit"><input inputMode="decimal" value={f[k]} placeholder={hint} onChange={e => { setF({ ...f, [k]: e.target.value }); setError('') }} />{unit}</span></label>
  )
  const metric = (id: string) => model.metrics.find(m => m.id === id)!
  const setCriterion = (i: number, c: Partial<(typeof crit)[0]>) => { setCrit(crit.map((x, j) => j === i ? { ...x, ...c } : x)); setError('') }
  const free = model.metrics.filter(m => !crit.some(c => c.metric === m.id))
  /** Els límits que hi ha posats, per dir què s'autoritza. */
  const bounds = [f.rounds.trim() && plural(dec(f.rounds) ?? 0, 'ronda', 'rondes'), f.seconds.trim() && `${f.seconds.trim()} min`, f.usd.trim() && `${f.usd.trim()} $`].filter(Boolean).join(', ')
  const host = preview && new URL(preview.url).host
  const dead = provider?.error
  return (
    <form className="ask" onSubmit={e => { e.preventDefault(); void prepare() }}>
      <div className="segmented" role="group" aria-label="Com itera l'LLM">
        <button type="button" aria-pressed={!auto} disabled={busy !== ''} onClick={() => { setAuto(false); setError('') }}>Ronda a ronda</button>
        <button type="button" aria-pressed={auto} disabled={busy !== ''} onClick={() => { setAuto(true); setError('') }}>Automàtic</button>
      </div>
      {auto && <>
        <p className="muted">L'LLM proposa, s'avalua i torna a proposar, sense demanar-te res, fins que es compleixen tots els criteris o salta un control d'aturada.</p>
        <fieldset>
          <legend>Criteris</legend>
          {crit.map((c, i) => {
            const m = metric(c.metric), name = i ? `Condició ${i}` : 'Mètrica principal'
            return <div className="criterion" key={c.metric}>
              <span className="muted small">{name}</span>
              <select aria-label={name} value={c.metric} onChange={e => setCriterion(i, { metric: e.target.value, target: '' })}>
                {model.metrics.filter(x => x.id === c.metric || free.includes(x)).map(x => <option key={x.id} value={x.id}>{x.label}</option>)}
              </select>
              <span className="unit">{sign(m)}<input inputMode="decimal" aria-label={`${m.label}, ${m.better === 'max' ? 'mínim' : 'màxim'}`} value={c.target} placeholder={String(m.example).replace('.', ',')} onChange={e => setCriterion(i, { target: e.target.value })} /><span>{m.unit}</span></span>
              {i > 0 && <button type="button" className="icon" aria-label={`Treu la condició ${m.label}`} onClick={() => { setCrit(crit.filter((_, j) => j !== i)); setError('') }}><X size={16} /></button>}
            </div>
          })}
          {free.length > 0 && <button type="button" className="link" onClick={() => setCrit([...crit, { metric: free[0].id, target: '' }])}><Plus size={14} aria-hidden />Afegeix una condició</button>}
          {crit.length > 1 && <p className="muted small">El millor pegat és el que compleix més condicions. Si empaten, decideix la mètrica principal.</p>}
        </fieldset>
        <fieldset>
          <legend>Quan s'atura</legend>
          <div className="stops">{STOPS.map(s => <Fragment key={s.id}>{field(s.id, s.text, s.unit, 'Sense límit')}</Fragment>)}</div>
          <p className="muted small">Un camp buit no atura res, però cal posar rondes, temps o cost. També s'atura si es compleixen tots els criteris, si el proveïdor rebutja la clau o la petició, o si prems «Atura».</p>
        </fieldset>
        {f.usd.trim() !== '' && <div className="ask-row fields">
          {field('input', "Preu d'entrada", '$/M tokens')}
          {field('output', 'Preu de sortida', '$/M tokens')}
          <p className="muted small">{provider?.models.find(m => m.id === mid)?.price ? "Preus d'Anthropic consultats el 25-12-2026. Corregeix-los si han canviat." : 'No tenim el preu d\'aquest model. Mira\'l al web del proveïdor.'}</p>
        </div>}
      </>}
      <label htmlFor="goal">{auto ? "Indicació per a l'LLM (opcional)" : "Objectiu per a l'LLM"}</label>
      <textarea id="goal" rows={2} maxLength={2000} value={goal} onChange={e => { setGoal(e.target.value); setError('') }} aria-describedby="ask-error"
        placeholder="Per exemple: arregla els errors de la classe 1 sense perdre encerts de la classe 0" />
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
        {busy === 'send'
          ? <button type="button" className="btn" disabled={!job} onClick={() => job && void call(`/jobs/${job}/cancel`, undefined, 'POST').catch(e => setError(e.message))}><X size={16} aria-hidden />Deixa d'esperar</button>
          : <button className="btn primary" disabled={!mid || busy !== '' || !!preview}><Sparkles size={16} aria-hidden />{provider && !provider.local ? (auto ? 'Revisa i engega' : again ? 'Revisa una altra ronda' : 'Revisa la petició') : auto ? 'Engega' : again ? 'Demana una altra ronda' : 'Demana un pegat'}</button>}
      </div>
      <div className="ask-row fields">
        {field('tokens', 'Tokens màxims per resposta', 'tokens', 'Sense límit')}
        {field('edits', 'Canvis màxims per pegat', 'canvis')}
        <p className="muted small">El raonament també gasta tokens. Si les respostes surten tallades, apuja'ls o baixa l'effort.</p>
      </div>
      {!auto && on > 0 && <p className="note">{fresh ? "L'LLM rebrà el pegat actual i què ha arreglat i espatllat. La proposta nova el substituirà, i el podràs recuperar." : "El pegat no està avaluat. Si vols que l'LLM en sàpiga l'efecte, avalua'l abans."}</p>}
      {busy === 'send' && <p className="working" role="status">{auto ? 'Engegant…' : `${provider?.label} està preparant una proposta…`}</p>}
      {dead && <p className="note">{dead} <button type="button" className="link" onClick={load}><RefreshCw size={14} aria-hidden />Torna-ho a comprovar</button></p>}
      <p id="ask-error" className="error" aria-live="polite">{error}</p>
      {preview && (
        <div className="preview">
          <h3>Això sortirà del teu ordinador cap a {host}</h3>
          <p>Els pesos de la versió, els punts de validació de la llista{fresh && ", l'efecte del pegat actual"} i el teu objectiu. Els punts de prova no hi són.</p>
          {auto && <p className="warn"><TriangleAlert size={16} aria-hidden />Autoritzes totes les peticions que calguin fins al primer límit: {bounds}. Aquesta és la primera. Les següents s'enviaran sense preguntar-te res i hi afegiran els pegats provats i els punts de validació que han arreglat o espatllat. Si tanques la pàgina, la iteració continua.</p>}
          <pre tabIndex={0} aria-label="Contingut complet de la petició">{JSON.stringify(preview.request, null, 2).replaceAll('\\n', '\n')}</pre>
          <div className="actions">
            <button type="button" className="btn primary" onClick={() => void send(preview)}><Send size={16} aria-hidden />{auto ? `Autoritza i engega amb ${host}` : `Envia a ${host}`}</button>
            <button type="button" className="btn" onClick={() => setPreview(null)}>{auto ? "No l'engeguis" : "No l'enviïs"}</button>
          </div>
        </div>
      )}
    </form>
  )
}

function RunPanel({ run, here }: { run: Run; here: boolean }) {
  const [error, setError] = useState('')
  const live = run.status === 'running', { limits, tokens } = run
  const invalid = run.rounds.filter(r => r.error)
  const of = (now: string, max: string | null) => max ? `${now} de ${max}` : now
  return (
    <section className="run" aria-label="Iteració automàtica">
      <div className="run-head">
        <h3>{live ? `Iterant, ronda ${Math.min(run.total + 1, limits.rounds ?? Infinity)}` : 'Iteració acabada'}</h3>
        {live && <button className="btn" onClick={() => void call(`/runs/${run.id}/stop`, undefined, 'POST').catch(e => setError(e.message))}><Square size={14} aria-hidden />Atura</button>}
      </div>
      <p role="status">{live ? (here ? 'Pots mirar les rondes mentre arriben.' : "Treballa sobre una altra versió. Aquí no podràs demanar res a l'LLM fins que acabi.") : run.message}</p>
      <dl className="stats">
        {run.criteria.map(c => <div key={c.id}><dt>{c.label}</dt><dd>{amount(c, c.value)} <small>{sign(c)} {amount(c, c.target)}, {c.ok ? 'es compleix' : 'no es compleix'}</small></dd></div>)}
      </dl>
      <dl className="stats">
        <div><dt>Rondes</dt><dd>{of(String(run.total), limits.rounds === null ? null : String(limits.rounds))}</dd></div>
        <div><dt>Temps</dt><dd>{of(clock(run.elapsed), limits.seconds ? clock(limits.seconds) : null)}</dd></div>
        <div><dt>Cost estimat</dt><dd>{run.cost === null ? 'Sense dades' : of(usd(run.cost), limits.usd ? usd(limits.usd) : null)}</dd></div>
        <div><dt>Tokens</dt><dd>{(tokens.input + tokens.output).toLocaleString('ca')}</dd></div>
      </dl>
      {run.warning && <p className="warn" role="status"><TriangleAlert size={16} aria-hidden />{run.warning}</p>}
      {!live && <p>{run.best === null ? 'Cap ronda no ha millorat el punt de partida, i el pegat no ha canviat.' : `La millor és la ronda ${run.best} d'aquesta iteració.`}
        {run.best !== null && " Els criteris es mesuren amb els punts que l'LLM ha vist. El resultat que compta és el de la prova, que es calcula en desar."}</p>}
      {run.reason === 'stopped' && <p className="note">Si hi havia una petició en curs, la resposta es descarta, però el proveïdor la pot cobrar i no surt al cost.</p>}
      {invalid.length > 0 && <ul className="note">{invalid.map(r => <li key={r.n}>Ronda {r.n}: {r.error}</li>)}</ul>}
      {error && <p className="error" role="alert">{error}</p>}
      {run.rounds.length > 0 && <details><summary>Peticions enviades</summary>{run.rounds.map(r => <Provenance key={r.n} p={r.proposal} title={`Ronda ${r.n}`} />)}</details>}
    </section>
  )
}

function Rounds({ draft, onRecover }: Props) {
  const { rounds } = draft
  if (!rounds.length) return null
  const sig = signature(draft), top = Math.max(...rounds.map(r => r.correct))
  return (
    <section>
      <h3>Rondes avaluades</h3>
      <div className="scroll">
        <table className="changes rounds">
          <thead><tr><th scope="col">Ronda</th><th scope="col" className="num">Encerts</th><th scope="col" className="num">Arreglats</th><th scope="col" className="num">Espatllats</th><th scope="col" className="num">Canvis</th><th scope="col"><span className="sr">Accions</span></th></tr></thead>
          <tbody>{rounds.map((r, i) => (
            <tr key={r.sig}>
              <th scope="row">{i + 1}{r.auto && <small>Automàtica</small>}{r.criteria?.map(c => <small key={c.text}>{c.text} ({c.ok ? 'es compleix' : 'no es compleix'})</small>)}</th>
              <td className="num">{r.correct}/{r.total}{r.correct === top && <small>Més encerts</small>}</td>
              <td className="num good">{signed(r.fixed)}</td><td className="num bad">{r.broken ? `−${r.broken}` : '0'}</td>
              <td className="num">{r.changes.filter(c => c.on).length}</td>
              <td className="num">{r.sig === sig ? <strong>Actual</strong> : <button className="link" aria-label={`Recupera la ronda ${i + 1}`} onClick={() => onRecover(r)}>Recupera</button>}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
    </section>
  )
}

function Changes({ model, draft, onToggle, onRemove }: Props) {
  const { changes } = draft
  if (!changes.length) return <div className="empty"><h3>El pegat encara és buit</h3><p>Quan l'LLM proposi canvis o editis un pes a la matriu, els veuràs aquí per triar quins entren.</p></div>
  const on = changes.filter(c => c.on).length
  const groups = new Map<string, DraftChange[]>()
  const grouped = changes.length > 12
  for (const c of changes) { const g = grouped ? label(model, c).where : ''; groups.set(g, [...(groups.get(g) ?? []), c]) }
  const box = (cs: DraftChange[], name: string) => {
    const n = cs.filter(c => c.on).length
    return <input type="checkbox" aria-label={name} checked={n === cs.length} ref={e => { if (e) e.indeterminate = n > 0 && n < cs.length }}
      onChange={() => onToggle(cs.map(key), n < cs.length)} />
  }
  return (
    <div className="scroll">
      <table className="changes">
        <thead><tr>
          <th scope="col">{box(changes, `Tots els canvis, ${on} de ${changes.length} marcats`)}</th>
          <th scope="col">Pes</th><th scope="col" className="num">Abans</th><th scope="col" className="num">Després</th><th scope="col" className="num">Diferència</th>
          <th scope="col">Autor</th><th scope="col"><span className="sr">Accions</span></th>
        </tr></thead>
        <tbody>
          {[...groups].map(([g, cs]) => (
            <Fragment key={g}>
              {g && <tr className="group"><td>{box(cs, g)}</td><th scope="rowgroup" colSpan={6}>{g}</th></tr>}
              {cs.map(c => {
                const k = key(c), n = label(model, c)
                return (
                  <tr key={k} data-off={!c.on}>
                    <td><input type="checkbox" checked={c.on} aria-label={`Inclou ${n.where}, ${n.what}`} onChange={() => onToggle([k], !c.on)} /></td>
                    <td><span className="weight">{g ? n.what : `${n.where}, ${n.what}`}</span><code>{k}</code>{c.reason && <p className="reason">{c.reason}</p>}</td>
                    <td className="num">{fmt(c.before)}</td><td className="num after">{fmt(c.after)}</td><td className="num">{signed(c.after - c.before, 3)}</td>
                    <td>{c.author === 'llm' ? 'LLM' : 'A mà'}{c.author === 'manual' && c.proposed !== null && <small>L'LLM proposava {fmt(c.proposed)}</small>}</td>
                    <td><button className="icon" aria-label={`Treu del pegat ${n.where}, ${n.what}`} onClick={() => onRemove(k)}><X size={16} /></button></td>
                  </tr>
                )
              })}
            </Fragment>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function Provenance({ p, title }: { p: Proposal; title?: string }) {
  return (
    <details className="provenance">
      <summary>{title ?? `Proposta de ${p.model}, via ${p.provider}`}</summary>
      <dl><dt>Objectiu</dt><dd>{p.goal || 'Sense indicació'}</dd><dt>Resum de l'LLM</dt><dd>{p.summary || 'Sense resum'}</dd><dt>Effort</dt><dd>{p.effort ? EFFORT[p.effort] : 'Per defecte'}</dd><dt>Enviat a</dt><dd>{p.url}</dd></dl>
      <h3>Dades que ha rebut</h3>
      <pre tabIndex={0}>{p.sent}</pre>
    </details>
  )
}
