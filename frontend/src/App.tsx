import { ChevronDown, Download, Pencil, Play, Save, Trash2, X } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { call, run, type Layer, type Model, type AutoRound, type Result, type Run, type Version } from './api'
import Evaluation from './Evaluation'
import Matrix from './Matrix'
import { addArchRun, propose, recoverArch, recipeKey, parseSettings } from './arch'
import { OriginPanel } from './Architecture'
import Patch, { type Mode } from './Patch'
import { Provenance } from './Provenance'
import Structure, { changedIn } from './Structure'
import { useArch } from './useArch'
import { addRound, addRun, differing, editByHand, EMPTY, key, makeRound, mergeProposal, plural, readDrafts, recover, signature, writeDrafts, type Draft } from './model'

const MOD = /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘' : 'Ctrl'

type Tab = 'structure' | 'matrix' | 'patch'
const TABS: [Tab, string][] = [['structure', 'Estructura'], ['matrix', 'Matriu'], ['patch', 'Proposta']]

/** El símbol i el nom. El text ja diu què és, així que la imatge no en porta d'alternatiu. */
function Brand({ size }: { size: number }) {
  return <h1 className="brand"><img src="/simbol.svg" alt="" width={size} height={size} /><span>WeightSpace <span className="lab">Lab</span></span></h1>
}

export default function App() {
  const [names, setNames] = useState<string[] | null>(null)
  const [model, setModel] = useState<string | null>(null)
  /** Els models oberts. Continuen muntats encara que no es vegin, perquè no es perdi res del que tenen en marxa. */
  const [opened, setOpened] = useState<Record<string, { model: Model; hello: string }>>({})
  const show = useCallback((m: Model, hello = '') => {
    setOpened(o => o[m.name]?.model.sha256 === m.sha256 ? o : { ...o, [m.name]: { model: m, hello } })
    setModel(m.name)
  }, [])
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  const open = useCallback(async (name: string) => {
    setError('')
    try { show(await call<Model>(`/models/${name}`)) } catch (e) { setModel(null); setError((e as Error).message) }
  }, [show])
  const start = useCallback(async () => {
    setError('')
    try {
      const ns = await call<string[]>('/models')
      setNames(ns)
      if (ns[0]) await open(ns[0])
    } catch (e) { setError((e as Error).message) }
  }, [open])
  useEffect(() => { void start() }, [start])
  /** Un model acabat de desar: refresca la llista i l'obre. */
  const created = async (name: string) => {
    try { setNames(await call<string[]>('/models')) } catch { /* la llista es refrescarà en recarregar */ }
    show(await call<Model>(`/models/${name}`), `Model ${name} desat, amb el resultat a validació i a la prova.`)
  }
  const example = async () => {
    setBusy(true); setError('')
    try { await call('/models/example', undefined, 'POST'); await start() } catch (e) { setError((e as Error).message) }
    setBusy(false)
  }

  const explorers = Object.values(opened).map(({ model: m, hello }) => <Explorer key={m.name + m.sha256} active={m.name === model} model={m} names={names ?? []} hello={hello} onModel={open} onCreated={created}
    onVersion={v => setOpened(o => ({ ...o, [m.name]: { ...o[m.name], model: { ...o[m.name].model, versions: [...o[m.name].model.versions, v] } } }))} />)
  return <>{explorers}{!model && (
    <main className="welcome">
      <Brand size={40} />
      {error ? <><p className="error" role="alert">{error}</p><button className="btn" onClick={() => void start()}>Torna-ho a provar</button></>
        : names === null || names.length ? <p role="status">Carregant el model…</p>
        : <>
          <h2>Encara no hi ha cap model</h2>
          <ol className="steps">
            <li>Mira els pesos del model, capa a capa.</li>
            <li>Canvia'ls a mà o demana-ho a un LLM.</li>
            <li>Mesura què millora i què empitjora. L'original no es toca mai.</li>
          </ol>
          <p>Entrena l'MLP d'exemple, que classifica punts en dues classes. Triga uns segons i es queda en aquest ordinador.</p>
          <button className="btn primary" disabled={busy} onClick={() => void example()}><Play size={16} aria-hidden />{busy ? 'Entrenant…' : "Entrena l'MLP d'exemple"}</button>
          <p className="muted small">Si ja tens un MLP 2D desat per WeightSpace Lab, copia'l a <code>data/models</code> i recarrega la pàgina.</p>
        </>}
    </main>
  )}</>
}

function Explorer({ active, model, names, hello, onModel, onCreated, onVersion }: { active: boolean; model: Model; names: string[]; hello: string; onModel: (n: string) => void; onCreated: (n: string) => Promise<void>; onVersion: (v: Version) => void }) {
  const store = `weightspace-drafts-${model.sha256}`
  const { layers } = model.structure
  const [sel, setSel] = useState('original')
  const [tab, setTab] = useState<Tab>(hello ? 'patch' : 'structure')
  const [layerId, setLayerId] = useState(layers[0].id)
  const [row, setRow] = useState<number | null>(null)
  const [choice, setChoice] = useState('auto')
  const [drafts, setDrafts] = useState<Record<string, Draft>>(() => readDrafts(localStorage.getItem(store)))
  const [auto, setAuto] = useState<Run | null>(null)
  const [job, setJob] = useState<{ base: string; id: string; progress: number } | null>(null)
  const [name, setName] = useState('')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState<{ text: string; undo?: () => void } | null>(hello ? { text: hello } : null)
  const [mode, setMode] = useState<Mode>('weights')
  const arch = useArch(model)

  useEffect(() => {
    try { localStorage.setItem(store, writeDrafts(drafts)) } catch { /* sense emmagatzematge */ }
  }, [drafts, store])

  const version = model.versions.find(v => v.id === sel)!
  const sketch = arch.drafts[sel] ?? arch.empty
  /** La proposta d'arquitectura només es barreja amb la seva pestanya: les altres mostren la versió. */
  const design = tab === 'patch' && mode === 'architecture'
  const draft = drafts[sel] ?? EMPTY
  const update = (base: string, f: (d: Draft) => Draft) => setDrafts(ds => ({ ...ds, [base]: f(ds[base] ?? EMPTY) }))
  const layer = layers.find(l => l.id === layerId)!
  const on = draft.changes.filter(c => c.on).length
  const ev = draft.changes.length ? draft.evaluation : undefined
  const stale = !!ev && ev.sig !== signature(draft)
  const autoId = ev ? sel : version.parent
  const refId = choice === 'auto' ? autoId : choice
  const ref = model.versions.find(v => v.id === refId && (ev || v.id !== sel)) ?? null
  const options = model.versions.filter(v => ev || v.id !== sel)
  const against = ref ?? (on ? version : null)
  const changed = useMemo(() => differing(model.versions, sel, against?.id ?? sel, draft.changes), [model.versions, sel, against, draft.changes])

  const following = useRef('')
  /** Segueix una iteració automàtica. El backend continua encara que es tanqui la pàgina. */
  const follow = useCallback(async (first: Run) => {
    if (following.current === first.id) return
    following.current = first.id
    const seen = `weightspace-run-${first.id}`
    const base = model.versions.find(v => v.id === first.base)!, y = model.points.val.y
    let all: AutoRound[] = [], now = first, before = ''
    setDrafts(ds => { before = signature(ds[first.base] ?? EMPTY); return ds })
    let sketched: unknown
    arch.setDrafts(ds => { sketched = ds[first.base]?.proposal ?? null; return ds })
    if (first.mode === 'architecture') setMode('architecture')
    for (;;) {
      const news = now.rounds, run: Run = { ...first, ...now, rounds: [...all, ...news] }
      all = run.rounds
      setAuto(run)
      if (localStorage.getItem(seen)) return
      if (news.length && run.mode === 'architecture') arch.setDrafts(ds => ({ ...ds, [run.base]: addArchRun(ds[run.base] ?? arch.empty, run, news, model) }))
      else if (news.length) setDrafts(ds => ({ ...ds, [run.base]: addRun(ds[run.base] ?? EMPTY, run, news, base.evaluation.val, y) }))
      if (run.status === 'done' && all.length === run.total) {
        const best = all.find(r => r.n === run.best)
        if (best?.trained) arch.setDrafts(ds => {
          const d = ds[run.base] ?? arch.empty, r = d.rounds.find(x => x.trained?.id === best.trained!.id)
          return r && d.proposal === sketched ? { ...ds, [run.base]: recoverArch(d, r) } : ds
        })
        else if (best) setDrafts(ds => {
          const d = ds[run.base] ?? EMPTY
          const r = d.rounds.find(x => x.evaluation?.id === best.evaluation)
          return r && signature(d) === before ? { ...ds, [run.base]: recover(d, r) } : ds
        })
        try { localStorage.setItem(seen, '1') } catch { /* sense emmagatzematge */ }
        return
      }
      await new Promise(r => setTimeout(r, 600))
      try { now = await call<Run>(`/runs/${first.id}?since=${all.length}`) } catch (e) {
        following.current = ''
        setAuto(null)
        setError((e as Error).message)
        return
      }
    }
  }, [model.versions, model.points])  // `arch.setDrafts` és estable.
  useEffect(() => { void call<Run | null>(`/models/${model.name}/run`).then(r => { if (r) void follow(r) }, () => { /* ja es veurà en la pròxima acció */ }) }, [model.name, follow])

  const pick = (id: string) => { setSel(id); setChoice('auto'); setError(''); setNotice(null); setName('') }
  const openLayer = (l: Layer, r?: number) => { setLayerId(l.id); setRow(r ?? null); setTab('matrix') }

  const evaluate = async () => {
    const base = sel, sig = signature(draft), { changes, chain } = draft
    setError(''); setNotice(null)
    setJob({ base, id: '', progress: 0 })
    try {
      const r = await run<{ evaluation: string; val: Result }>(`/models/${model.name}/evaluate`,
        { base, changes: changes.filter(c => c.on).map(({ on: _, before: __, ...c }) => c), proposal: chain.at(-1) ?? null },
        id => setJob({ base, id, progress: 0 }), progress => setJob(j => j && { ...j, progress }))
      if (r) { update(base, d => addRound(
        // Si mentrestant s'ha recuperat una ronda ja avaluada, no se'n trepitja el resultat.
        d.evaluation && signature(d) !== sig && d.evaluation.sig === signature(d) ? d : { ...d, evaluation: { id: r.evaluation, sig, val: r.val } },
        makeRound(changes, chain, r.evaluation, r.val, version.evaluation.val, model.points.val.y, false))); setNotice({ text: `Millora avaluada: ${r.val.correct} encerts de ${r.val.total}.` }) }
      else setNotice({ text: 'Avaluació cancel·lada. La millora es conserva.' })
    } catch (e) { setError((e as Error).message) }
    setJob(null)
  }
  const save = async () => {
    if (!ev || stale) return
    setSaving(true); setError('')
    try {
      const v = await call<Version>(`/models/${model.name}/versions`, { evaluation: ev.id, name, proposals: draft.chain.slice(-200) })
      onVersion(v)
      setDrafts(ds => { const { [sel]: _, ...rest } = ds; return rest })
      pick(v.id)
      setNotice({ text: `${v.name} desada. Encerts: ${v.evaluation.val.correct} de ${v.evaluation.val.total} a validació i ${v.evaluation.test.correct} de ${v.evaluation.test.total} a la prova.` })
    } catch (e) {
      // Sense avaluació vàlida al backend, cal poder tornar a avaluar.
      update(sel, d => ({ ...d, evaluation: undefined }))
      setError((e as Error).message)
    }
    setSaving(false)
  }
  const [archName, setArchName] = useState('')
  const settled = parseSettings(arch.settings)
  /** Entrenada amb la configuració que hi ha ara al formulari. */
  const current = !!sketch.trained && (typeof settled === 'string' || recipeKey(settled.recipe) === recipeKey(sketch.trained.recipe))
  const trainArch = async () => {
    setError(''); setNotice(null)
    try {
      const t = await arch.evaluate(sel)
      setNotice({ text: t ? `Proposta sobre ${version.name} entrenada: ${t.low === t.high ? t.low : `entre ${t.low} i ${t.high}`} encerts de ${t.val.total}.` : 'Entrenament cancel·lat. La proposta es conserva.' })
    } catch (e) { setError((e as Error).message) }
  }
  const saveArch = async () => {
    setSaving(true); setError('')
    try { const base = sel, made = await arch.save(base, archName); arch.update(base, () => arch.empty); await onCreated(made) }
    catch (e) { setError((e as Error).message) }
    setSaving(false)
  }
  const discardArch = () => {
    const base = sel, old = sketch
    arch.update(base, d => ({ ...d, proposal: null, trained: undefined, reference: undefined, chain: [] })); setError('')
    setNotice({ text: 'Proposta descartada. Les rondes es conserven.', undo: () => { arch.update(base, () => old); setNotice(null) } })
  }
  const discard = () => {
    const base = sel, old = draft
    update(base, () => EMPTY); setError('')
    setNotice({ text: 'Millora descartada.', undo: () => { update(base, () => old); setNotice(null) } })
  }
  const canSave = !!ev && !stale && on > 0 && !saving
  const canEvaluate = draft.changes.length > 0 && on > 0 && !job && !canSave
  /** Ctrl o ⌘ amb Retorn avalua i amb S desa. Retorn no fa res dins d'un camp, per no trepitjar el que s'hi escriu. */
  const keys = useRef<(e: globalThis.KeyboardEvent) => void>(() => {})
  keys.current = e => {
    if (!active || design || !(e.ctrlKey || e.metaKey) || e.altKey || e.shiftKey || e.repeat) return
    const field = (e.target as HTMLElement).closest('textarea, input:not([type=checkbox]), select')
    if (e.key === 'Enter' && canEvaluate && !field) { e.preventDefault(); void evaluate() }
    if (e.key.toLowerCase() === 's' && canSave) { e.preventDefault(); void save() }
  }
  useEffect(() => {
    const f = (e: globalThis.KeyboardEvent) => keys.current(e)
    window.addEventListener('keydown', f)
    return () => window.removeEventListener('keydown', f)
  }, [])
  const tabKeys = (e: KeyboardEvent) => {
    const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0
    if (!d) return
    e.preventDefault()
    const next = TABS[(TABS.findIndex(t => t[0] === tab) + d + TABS.length) % TABS.length][0]
    setTab(next); document.getElementById(`tab-${next}`)?.focus()
  }

  if (!active) return null
  return (
    <div className="app">
      <header className="top">
        <Brand size={28} />
        <span className="crumb" aria-hidden />
        <label className="model"><span className="sr">Model</span><select value={model.name} onChange={e => onModel(e.target.value)}>{names.map(n => <option key={n}>{n}</option>)}</select></label>
        <span className="crumb" aria-hidden />
        <span className="current"><span className="sr">Versió oberta: </span>{version.name}{draft.changes.length > 0 && <span className="draft">esborrany</span>}</span>
        <a className="btn" href={`/api/models/${model.name}/versions/${sel}/export`} download><Download size={16} aria-hidden />Exporta {version.name}</a>
      </header>

      <Sidebar>
        <nav aria-label="Capes del model">
          <h2>Model</h2>
          <ul className="tree">
            {layers.map(l => {
              const n = changedIn(l, changed)
              return <li key={l.id}>
                <button aria-current={layerId === l.id || undefined} onClick={() => { setLayerId(l.id); setRow(null) }}>{l.name}{n > 0 && <span className="count"><Pencil size={11} aria-hidden />{n}<span className="sr"> {n === 1 ? 'pes canviat' : 'pesos canviats'}</span></span>}</button>
                <button className="dims" title={`Obre la matriu: pesos ${l.outputs} × ${l.inputs}, biaixos ${l.outputs}`} onClick={() => openLayer(l)}>{l.outputs} × {l.inputs}<span className="sr">, obre la matriu de {l.name}</span></button>
              </li>
            })}
          </ul>
        </nav>
        <nav aria-label="Versions">
          <h2>Versions</h2>
          <ul className="versions">
            {[...model.versions].reverse().map(v => {
              const parent = model.versions.find(p => p.id === v.parent)
              const delta = parent && v.evaluation.val.correct - parent.evaluation.val.correct
              return <li key={v.id}><button aria-current={sel === v.id || undefined} onClick={() => pick(v.id)}>
                <span className="vname">{v.name}</span>
                <span className="vmeta">{parent ? `${plural(v.changes.length, 'canvi', 'canvis')} sobre ${parent.name}` : 'No es modifica mai'}</span>
                <span className="vscore">{v.evaluation.val.correct}/{v.evaluation.val.total}{delta !== undefined && <> ({delta > 0 ? '+' : delta < 0 ? '−' : ''}{Math.abs(delta)})</>}</span>
                {!!drafts[v.id]?.changes.length && <span className="vdraft">Millora en esborrany</span>}
              </button></li>
            })}
          </ul>
          <p className="muted small">Encerts de validació</p>
        </nav>
      </Sidebar>

      <main className="centre">
        <div className="tabs" role="tablist" aria-label="Vista" onKeyDown={tabKeys}>
          {TABS.map(([id, text]) => <button key={id} id={`tab-${id}`} role="tab" aria-selected={tab === id} aria-controls="panel" tabIndex={tab === id ? 0 : -1} onClick={() => setTab(id)}>{text}{id === 'patch' && mode === 'weights' && draft.changes.length > 0 && <span className="count">{draft.changes.length}</span>}</button>)}
        </div>
        <div id="panel" className="panel" role="tabpanel" aria-labelledby={`tab-${tab}`}>
          {tab === 'structure' && <Structure model={model} version={sel} draft={draft.changes} changed={changed} against={changed.size ? against!.name : null} layer={layerId} onSelect={l => setLayerId(l.id)} onOpen={openLayer} />}
          {tab === 'matrix' && <Matrix model={model} version={sel} layer={layer} draft={draft.changes} focusRow={row} onEdit={(c, v) => { setRow(null); setNotice(null); update(sel, d => editByHand(d, c, v)) }} />}
          <div hidden={tab !== 'patch'}>
            <Patch mode={mode} names={names} arch={arch} onMode={m => { setMode(m); setError(''); setNotice(null) }}
              onRecoverArch={r => { arch.update(sel, d => recoverArch(d, r)); setError(''); setNotice({ text: r.trained ? 'Ronda recuperada.' : 'Ronda recuperada. Torna-la a entrenar per desar-la.' }) }}
              onArchProposal={(b, p, about) => { arch.update(b, d => propose(d, p, about)); setNotice({ text: "Arquitectura proposada. Revisa-la i entrena-la." }) }}
              model={model} base={sel} baseName={version.name} draft={draft} fresh={!!ev && !stale && on > 0} run={auto}
              onRun={r => void follow(r)} onError={setError}
              onRecover={r => { update(sel, d => recover(d, r)); setError(''); setNotice({ text: r.evaluation ? 'Ronda recuperada.' : 'Ronda recuperada. Torna-la a avaluar per desar-la.' }) }}
              onProposal={(b, p) => { update(b, d => mergeProposal(d, p)); setNotice({ text: `${plural(p.changes.length, 'canvi proposat', 'canvis proposats')}. Revisa'ls i avalua la millora.` }) }}
              onToggle={(ks, v) => { setNotice(null); update(sel, d => ({ ...d, changes: d.changes.map(c => ks.includes(key(c)) ? { ...c, on: v } : c) })) }}
              onRemove={k => { setNotice(null); update(sel, d => ({ ...d, changes: d.changes.filter(c => key(c) !== k) })) }} />
            {model.origin && <OriginPanel name={model.name} o={model.origin} />}
            {version.changes.length > 0 && <div className="pane history">
              <h3>Com es va fer {version.name}</h3>
              <p className="muted">{plural(version.changes.filter(c => c.author === 'llm').length, "canvi de l'LLM", "canvis de l'LLM")} i {plural(version.changes.filter(c => c.author === 'manual').length, 'canvi fet a mà', 'canvis fets a mà')}.</p>
              {version.provenance?.map((p, i) => <Provenance key={i} p={p} />)}
            </div>}
          </div>
        </div>
        <footer className="bar">
          {error ? <p className="error" role="alert">{error}</p>
            : <p className="status" role="status">{notice ? <>{notice.text}{notice.undo && <button className="link" onClick={notice.undo}>Desfés</button>}</>
              : design ? sketch.trained ? 'Proposta entrenada, sense desar' : sketch.proposal ? 'Proposta sense entrenar' : `Sense cap proposta sobre ${version.name}`
              : draft.changes.length ? `${on} de ${plural(draft.changes.length, 'canvi marcat', 'canvis marcats')}, sobre ${version.name}` : `Sense canvis sobre ${version.name}`}</p>}
          {design ? arch.job?.base === sel
              ? <><span className="muted">{arch.job.text}</span><progress value={arch.job.progress} aria-label={arch.job.text} /><button className="btn" disabled={!arch.job.id} onClick={() => void arch.cancel().catch(e => setError(e.message))}><X size={16} aria-hidden />Cancel·la</button></>
              : sketch.proposal && <>
                <button className="btn quiet" onClick={discardArch}><Trash2 size={16} aria-hidden />Descarta</button>
                {!current && <button className={sketch.trained ? 'btn' : 'btn primary'} disabled={!!arch.job || auto?.status === 'running'} onClick={() => void trainArch()}><Play size={16} aria-hidden />{sketch.trained ? 'Torna a entrenar' : 'Entrena i avalua'}</button>}
                {sketch.trained && <form className="save" onSubmit={e => { e.preventDefault(); void saveArch() }}>
                  <input aria-label="Nom del model nou" placeholder="Nom del model nou" maxLength={60} required value={archName} onChange={e => setArchName(e.target.value)} />
                  <button className="btn primary" disabled={saving || !archName.trim()}><Save size={16} aria-hidden />{saving ? 'Desant…' : 'Desa com a model'}</button>
                </form>}
              </>
            : job?.base === sel
            ? <><progress value={job.progress} aria-label="Progrés de l'avaluació" /><button className="btn" onClick={() => job.id && void call(`/jobs/${job.id}/cancel`, undefined, 'POST').catch(e => setError(e.message))}><X size={16} aria-hidden />Cancel·la</button></>
            : draft.changes.length > 0 ? <>
              <button className="btn quiet" onClick={discard}><Trash2 size={16} aria-hidden />Descarta</button>
              {ev && !stale && on > 0
                ? <form className="save" onSubmit={e => { e.preventDefault(); void save() }}>
                    <input aria-label="Nom de la versió" placeholder="Nom de la versió" maxLength={80} value={name} onChange={e => setName(e.target.value)} />
                    <button className="btn primary" disabled={saving} aria-keyshortcuts="Control+S Meta+S"><Save size={16} aria-hidden />{saving ? 'Desant…' : 'Desa la versió'}<kbd aria-hidden>{MOD} S</kbd></button>
                  </form>
                : <button className="btn primary" disabled={!on || !!job} aria-keyshortcuts="Control+Enter Meta+Enter" onClick={() => void evaluate()}><Play size={16} aria-hidden />{ev ? 'Torna a avaluar' : 'Avalua'}{on > 0 && ` ${plural(on, 'canvi', 'canvis')}`}<kbd aria-hidden>{MOD} ↵</kbd></button>}
            </> : tab !== 'patch' && <button className="btn primary" onClick={() => { setTab('patch'); setTimeout(() => document.getElementById('goal')?.focus()) }}>Demana una proposta a l'LLM</button>}
        </footer>
      </main>

      {design && sketch.trained && sketch.reference
        ? <Evaluation model={model} title="la proposta" now={{ val: sketch.trained.val }} ref_={{ name: 'la referència', evaluation: { val: sketch.reference.val } }}
            options={[]} choice="auto" auto={null} onChoice={() => {}} stale={false} pending={false} />
        : <Evaluation model={model} title={ev ? 'la millora' : version.name} now={ev ? { val: ev.val } : version.evaluation} ref_={ref}
        options={options} choice={choice} auto={model.versions.find(v => v.id === autoId)?.name ?? null}
        onChoice={setChoice} stale={stale} pending={!ev && draft.changes.length > 0} />}
    </div>
  )
}

function Sidebar({ children }: { children: React.ReactNode }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="side" data-open={open}>
      <button className="side-toggle" aria-expanded={open} onClick={() => setOpen(!open)}><ChevronDown size={16} aria-hidden />Model i versions</button>
      <div className="side-body">{children}</div>
    </div>
  )
}
