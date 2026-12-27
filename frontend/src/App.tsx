import { ChevronDown, Download, Play, Save, Trash2, X } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { LANGUAGES, lang, setLang, t, type Lang } from './i18n'
import { call, run, type Author, type DraftOp, type Layer, type Model, type AutoRound, type Parts, type Result, type Run, type Version } from './api'
import Evaluation from './Evaluation'
import { familyOf } from './families'
import { hold } from './hold'
import Matrix from './Matrix'
import { addArchRun, propose, recoverArch, recipeKey, parseSettings } from './arch'
import { OriginPanel } from './Architecture'
import Patch, { type Mode } from './Patch'
import { Provenance } from './Provenance'
import { everyNeuron, LayerList, placeOf, TOP, type At } from './Blocks'
import SettingsButton from './Settings'
import Structure from './Structure'
import { useArch } from './useArch'
import { addOp, addRound, addRun, chainOps, counted, differing, editByHand, EMPTY, fromDiff, items, key, makeRound, mergeProposal, opLabel, plural, parentOf, readDrafts, recover, refsOf, signature, writeDrafts, type Draft, type Round } from './model'

const MOD = /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘' : 'Ctrl'

type Tab = 'structure' | 'matrix' | 'patch'
const TABS: Tab[] = ['structure', 'matrix', 'patch']

/** The symbol and the name. The text already says what it is, so the image has no alternative text. */
function Brand({ size }: { size: number }) {
  return <h1 className="brand"><img src="/simbol.svg" alt="" width={size} height={size} /><span>WeightSpace <span className="lab">Lab</span></span></h1>
}

/** The running version, to quote it when reporting a result. */
function AppVersion() {
  const [version, setVersion] = useState('')
  useEffect(() => { void call<{ version: string }>('/version').then(v => setVersion(v.version), () => {}) }, [])
  return version ? <span className="app-version" title={t('Application version', 'Versió de l’aplicació')}>v{version}</span> : null
}

function LanguagePicker({ onPick }: { onPick: (l: Lang) => void }) {
  return <select className="language" aria-label="Language / Idioma" value={lang} onChange={e => onPick(e.target.value as Lang)}>
    {LANGUAGES.map(([code, name]) => <option key={code} value={code} lang={code}>{name}</option>)}
  </select>
}

export default function App() {
  const [names, setNames] = useState<string[] | null>(null)
  const [model, setModel] = useState<string | null>(null)
  /** The open models. They stay mounted when not shown, so nothing they have in progress is lost. */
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
  const [, setPicked] = useState(lang)
  useEffect(() => { document.documentElement.lang = lang })
  /** Layer names, metrics and notes come from the backend: the open models are asked again in the new language. */
  const pickLanguage = (l: Lang) => { setLang(l); setPicked(l); setError(''); reload(Object.keys(opened)) }
  const reload = (which: string[]) => {
    for (const name of which) if (opened[name]) void call<Model>(`/models/${name}`).then(
      m => setOpened(o => o[name] ? { ...o, [name]: { model: m, hello: o[name].hello } } : o), e => setError((e as Error).message))
  }
  /** A model just saved: refreshes the list and opens it. */
  const created = async (name: string) => {
    try { setNames(await call<string[]>('/models')) } catch { /* the list refreshes on reload */ }
    show(await call<Model>(`/models/${name}`), t(`Model ${name} saved, with its validation and test results.`, `Model ${name} desat, amb el resultat a validació i a la prova.`))
  }
  const example = async () => {
    setBusy(true); setError('')
    try { await call('/models/example', undefined, 'POST'); await start() } catch (e) { setError((e as Error).message) }
    setBusy(false)
  }

  const explorers = Object.values(opened).map(({ model: m, hello }) => <Explorer key={m.name + m.sha256} active={m.name === model} model={m} names={names ?? []} hello={hello} picker={<><LanguagePicker onPick={pickLanguage} /><SettingsButton onVersions={reload} /></>} onModel={open} onCreated={created}
    onVersion={v => setOpened(o => ({ ...o, [m.name]: { ...o[m.name], model: { ...o[m.name].model, versions: [...o[m.name].model.versions, v] } } }))} />)
  return <>{explorers}{!model && (
    <main className="welcome">
      <Brand size={40} />
      <LanguagePicker onPick={pickLanguage} />
      <AppVersion />
      {error ? <><p className="error" role="alert">{error}</p><button className="btn" onClick={() => void start()}>{t('Try again', 'Torna-ho a provar')}</button></>
        : names === null || names.length ? <p role="status">{t('Loading the model…', 'Carregant el model…')}</p>
        : <>
          <h2>{t('There is no model yet', 'Encara no hi ha cap model')}</h2>
          <ol className="steps">
            <li>{t("Look at the model's weights, layer by layer.", 'Mira els pesos del model, capa a capa.')}</li>
            <li>{t('Change them by hand or ask an LLM to.', "Canvia'ls a mà o demana-ho a un LLM.")}</li>
            <li>{t('Measure what gets better and what gets worse. The original is never touched.', "Mesura què millora i què empitjora. L'original no es toca mai.")}</li>
          </ol>
          <p>{t('Train the example MLP, which classifies points into two classes. It takes a few seconds and stays on this computer.', "Entrena l'MLP d'exemple, que classifica punts en dues classes. Triga uns segons i es queda en aquest ordinador.")}</p>
          <button className="btn primary" disabled={busy} onClick={() => void example()}><Play size={16} aria-hidden />{busy ? t('Training…', 'Entrenant…') : t('Train the example MLP', "Entrena l'MLP d'exemple")}</button>
          <p className="muted small">{t('If you already have a 2D MLP saved by WeightSpace Lab, copy it to', "Si ja tens un MLP 2D desat per WeightSpace Lab, copia'l a")} <code>data/models</code> {t('and reload the page.', 'i recarrega la pàgina.')}</p>
        </>}
    </main>
  )}</>
}

function Explorer({ active, model, names, hello, picker, onModel, onCreated, onVersion }: { active: boolean; model: Model; names: string[]; hello: string; picker: React.ReactNode; onModel: (n: string) => void; onCreated: (n: string) => Promise<void>; onVersion: (v: Version) => void }) {
  const store = `weightspace-drafts-${model.sha256}`
  const { layers } = model.structure
  const family = familyOf(model)
  const [picked, setSel] = useState('original')
  /** The open version may have been deleted in the settings. */
  const sel = model.versions.some(v => v.id === picked) ? picked : 'original'
  const [tab, setTab] = useState<Tab>(hello ? 'patch' : 'structure')
  const [layerId, setLayerId] = useState(layers[0].id)
  const [row, setRow] = useState<number | null>(null)
  const [at, setAt] = useState<At>(TOP)
  const [chosen, setChoice] = useState('auto')
  const choice = model.versions.some(v => v.id === chosen) ? chosen : 'auto'
  const [drafts, setDrafts] = useState<Record<string, Draft>>(() => readDrafts(localStorage.getItem(store)))
  const [auto, setAuto] = useState<Run | null>(null)
  const [job, setJob] = useState<{ base: string; id: string; progress: number } | null>(null)
  const [name, setName] = useState('')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState<{ text: string; undo?: () => void; holds?: string[] } | null>(hello ? { text: hello } : null)
  const [mode, setMode] = useState<Mode>('weights')
  const arch = useArch(model)
  // Messages already on screen were written in the previous language.
  const spoken = useRef(lang)
  useEffect(() => { if (spoken.current !== lang) { spoken.current = lang; setNotice(null); setError('') } })

  useEffect(() => {
    try { localStorage.setItem(store, writeDrafts(drafts)) } catch { /* no storage */ }
  }, [drafts, store])

  /** What the drafts use, and what can still be undone, is not deleted: matrices, the version they start from and their entries in the log. */
  const held = useMemo(() => JSON.stringify([...new Set([
    ...Object.entries(drafts).flatMap(([base, d]) => items(d).length ? inUse(model.name, base, d) : []),
    ...Object.entries(arch.drafts).flatMap(([base, d]) => d.proposal ? inUse(model.name, base, { ops: [], chain: d.chain }) : [])])].sort()), [drafts, arch.drafts, model.name])
  const undoable = JSON.stringify(notice?.holds ?? [])
  useEffect(() => hold(model.name, JSON.parse(held), true), [held, model.name])
  useEffect(() => { if (undoable !== '[]') hold(model.name, [...JSON.parse(held), ...JSON.parse(undoable)], false); else hold(model.name, JSON.parse(held), false) }, [undoable, held, model.name])

  // A reply may arrive for a version deleted in another tab: nobody could reach it, and it would hold its entries for ever.
  useEffect(() => { setDrafts(ds => still(model, ds)); arch.setDrafts(ds => still(model, ds)) }, [model, drafts, arch.drafts])

  const version = model.versions.find(v => v.id === sel)!
  const sketch = arch.drafts[sel] ?? arch.empty
  /** The architecture proposal is only mixed in on its own tab: the others show the version. */
  const design = tab === 'patch' && mode === 'architecture'
  const draft = drafts[sel] ?? EMPTY
  const update = (base: string, f: (d: Draft) => Draft) => setDrafts(ds => ({ ...ds, [base]: f(ds[base] ?? EMPTY) }))
  const layer = layers.find(l => l.id === layerId)!
  const listed = items(draft).length
  const on = items(draft).filter(c => c.on).length
  const ev = listed ? draft.evaluation : undefined
  const stale = !!ev && ev.sig !== signature(draft)
  const autoId = ev ? sel : version.parent
  const refId = choice === 'auto' ? autoId : choice
  const ref = model.versions.find(v => v.id === refId && (ev || v.id !== sel)) ?? null
  const options = model.versions.filter(v => ev || v.id !== sel)
  const against = ref ?? (on ? version : null)
  const keysChanged = useMemo(() => differing(model.versions, sel, against?.id ?? sel, draft.changes), [model.versions, sel, against, draft.changes])
  const onOps = useMemo(() => draft.ops.filter(o => o.on), [draft.ops])
  const ops = useMemo(() => [...chainOps(model.versions, sel, against?.id ?? sel), ...onOps], [model.versions, sel, against, onOps])
  /** With operations, the changes are counted by the backend. */
  const asked = ops.length ? JSON.stringify({ base: sel, against: against?.id ?? sel, ops: onOps.map(plain),
    changes: draft.changes.filter(c => c.on).map(plain), excluded: draft.changes.filter(c => !c.on).map(plain) }) : ''
  const [diff, setDiff] = useState<{ of: string; params: Record<string, { count: number; zones: number[][] }> } | null>(null)
  useEffect(() => {
    if (!asked) return
    let live = true
    call<{ params: Record<string, { count: number; zones: number[][] }> }>(`/models/${model.name}/diff`, JSON.parse(asked))
      .then(r => live && setDiff({ of: asked, params: r.params }), e => live && setError(e.message))
    return () => { live = false }
  }, [asked, model.name])
  const changed = useMemo(() => asked ? fromDiff(diff?.of === asked ? diff.params : {}, keysChanged, ops) : counted(keysChanged), [asked, diff, keysChanged, ops])

  const following = useRef('')
  /** Follows an automatic iteration. The backend carries on even if the page is closed. */
  const follow = useCallback(async (first: Run) => {
    if (following.current === first.id) return
    following.current = first.id
    const seen = `weightspace-run-${first.id}`
    const base = model.versions.find(v => v.id === first.base)
    if (!base) return  // Deleted after the iteration ended.
    const figures = (val: Result) => familyOf(model).round?.(val, base.evaluation.val, model) ?? {}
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
      else if (news.length) setDrafts(ds => ({ ...ds, [run.base]: addRun(ds[run.base] ?? EMPTY, run, news, figures) }))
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
        try { localStorage.setItem(seen, '1') } catch { /* no storage */ }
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
  }, [model.versions, model.points])  // `arch.setDrafts` is stable.
  useEffect(() => { void call<Run | null>(`/models/${model.name}/run`).then(r => { if (r) void follow(r) }, () => { /* the next action will show it */ }) }, [model.name, follow])

  const pick = (id: string) => { setSel(id); setChoice('auto'); setError(''); setNotice(null); setName('') }
  const openLayer = (l: Layer, r?: number) => { setLayerId(l.id); setRow(r ?? null); setTab('matrix') }

  const evaluate = async () => {
    const base = sel, sig = signature(draft), { changes, chain } = draft
    setError(''); setNotice(null)
    setJob({ base, id: '', progress: 0 })
    try {
      const ops = draft.ops
      const r = await run<{ evaluation: string; val: Result; parts?: Parts }>(`/models/${model.name}/evaluate`,
        { base, ops: ops.filter(o => o.on).map(plain), changes: changes.filter(c => c.on).map(plain), excluded: changes.filter(c => !c.on).map(plain), proposal: chain.at(-1) ?? null },
        id => setJob({ base, id, progress: 0 }), progress => setJob(j => j && { ...j, progress }))
      // The halves only matter for a patch from an LLM that saw one of them.
      const parts = draft.library[chain.at(-1) ?? '']?.tools ? r?.parts : undefined
      if (r) { update(base, d => addRound(
        // If an already evaluated round was restored meanwhile, its result is not overwritten.
        d.evaluation && signature(d) !== sig && d.evaluation.sig === signature(d) ? d : { ...d, evaluation: { id: r.evaluation, sig, val: r.val, parts } },
        makeRound(changes, ops, chain, r.evaluation, r.val, { ...family.round?.(r.val, version.evaluation.val, model), parts }, false))); setNotice({ text: family.evaluated(r.val) }) }
      else setNotice({ text: t('Evaluation cancelled. The patch is kept.', 'Avaluació cancel·lada. La millora es conserva.') })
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
      setNotice({ text: family.saved(v) })
    } catch (e) {
      // Without a valid evaluation in the backend, it must be possible to evaluate again.
      update(sel, d => ({ ...d, evaluation: undefined }))
      setError((e as Error).message)
    }
    setSaving(false)
  }
  const [archName, setArchName] = useState('')
  const settled = parseSettings(arch.settings)
  /** Trained with the configuration now in the form. */
  const current = !!sketch.trained && (typeof settled === 'string' || recipeKey(settled.recipe) === recipeKey(sketch.trained.recipe))
  const trainArch = async () => {
    setError(''); setNotice(null)
    try {
      const trained = await arch.evaluate(sel)
      setNotice({ text: trained ? t(`Proposal on ${version.name} trained: ${trained.low === trained.high ? trained.low : `between ${trained.low} and ${trained.high}`} correct out of ${trained.val.total}.`,
        `Proposta sobre ${version.name} entrenada: ${trained.low === trained.high ? trained.low : `entre ${trained.low} i ${trained.high}`} encerts de ${trained.val.total}.`)
        : t('Training cancelled. The proposal is kept.', 'Entrenament cancel·lat. La proposta es conserva.') })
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
    setNotice({ text: t('Proposal discarded. The rounds are kept.', 'Proposta descartada. Les rondes es conserven.'), holds: inUse(model.name, base, { ops: [], chain: old.chain }), undo: () => { arch.update(base, () => old); setNotice(null) } })
  }
  /** If its matrices were deleted, the present draft stays as it was. */
  const restore = async (r: Round) => {
    const base = sel
    setError('')
    try { await Promise.all(refsOf(r).map(ref => call(`/models/${model.name}/matrices/${ref}/map?rows=1&cols=1`))) } catch (e) { setNotice(null); setError((e as Error).message); return }
    update(base, d => recover(d, r))
    setNotice({ text: r.evaluation ? t('Round restored.', 'Ronda recuperada.') : t('Round restored. Evaluate it again to save it.', 'Ronda recuperada. Torna-la a avaluar per desar-la.') })
  }
  const discard = () => {
    const base = sel, old = draft
    update(base, () => EMPTY); setError('')
    setNotice({ text: t('Patch discarded.', 'Millora descartada.'), holds: inUse(model.name, base, old), undo: () => { update(base, () => old); setNotice(null) } })
  }
  const canSave = !!ev && !stale && on > 0 && !saving
  const canEvaluate = listed > 0 && on > 0 && !job && !canSave
  const addByHand = (ops: DraftOp[]) => {
    const base = sel, old = draft
    update(base, d => ops.reduce(addOp, d)); setError('')
    setNotice({ text: t('Added to the patch.', 'Afegit a la millora.'), holds: inUse(model.name, base, old), undo: () => { update(base, () => old); setNotice(null) } })
  }
  /** Ctrl or ⌘ with Enter evaluates and with S saves. Enter does nothing inside a field, so typing is not overridden. */
  const keys = useRef<(e: globalThis.KeyboardEvent) => void>(() => {})
  keys.current = e => {
    if (!active || design || document.querySelector('dialog[open]') || !(e.ctrlKey || e.metaKey) || e.altKey || e.shiftKey || e.repeat) return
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
    const next = TABS[(TABS.indexOf(tab) + d + TABS.length) % TABS.length]
    setTab(next); document.getElementById(`tab-${next}`)?.focus()
  }

  if (!active) return null
  return (
    <div className="app">
      <header className="top">
        <Brand size={28} />
        <span className="crumb" aria-hidden />
        <label className="model"><span className="sr">{t('Model', 'Model')}</span><select value={model.name} onChange={e => onModel(e.target.value)}>{names.map(n => <option key={n}>{n}</option>)}</select></label>
        <span className="crumb" aria-hidden />
        <span className="current"><span className="sr">{t('Open version', 'Versió oberta')}: </span>{version.name}{listed > 0 && <span className="draft">{t('draft', 'esborrany')}</span>}</span>
        <a className="btn" href={`/api/models/${model.name}/versions/${sel}/export?lang=${lang}`} download><Download size={16} aria-hidden /><span>{t('Export', 'Exporta')}<span className="export-name"> {version.name}</span></span></a>
        <AppVersion />
        {picker}
      </header>

      <Sidebar>
        <nav aria-label={t('Model layers', 'Capes del model')}>
          <h2>{t('Model', 'Model')}</h2>
          <LayerList model={model} changed={changed} current={tab === 'structure' && !everyNeuron(model) ? at.sel ?? at.open ?? layerId : layerId} onPick={l => { setLayerId(l.id); setRow(null); setAt(placeOf(model, l.id)) }} onMatrix={openLayer} />
        </nav>
        <nav aria-label={t('Versions', 'Versions')}>
          <h2>{t('Versions', 'Versions')}</h2>
          <ul className="versions">
            {[...model.versions].reverse().map(v => {
              const from = v.parent ? parentOf(model.versions, v) : null, parent = from?.there
              const score = family.score(v.evaluation.val)
              return <li key={v.id}><button aria-current={sel === v.id || undefined} onClick={() => pick(v.id)}>
                <span className="vname">{v.name}</span>
                <span className="vmeta">{from ? t(`${plural(size(v), 'change', 'changes')} on ${from.name}`, `${plural(size(v), 'canvi', 'canvis')} sobre ${from.name}`) : t('Never modified', 'No es modifica mai')}</span>
                {score && <span className="vscore">{score}{parent && family.delta(v.evaluation.val, parent.evaluation.val)}</span>}
                {!!drafts[v.id] && items(drafts[v.id]).length > 0 && <span className="vdraft">{t('Patch in draft', 'Millora en esborrany')}</span>}
              </button></li>
            })}
          </ul>
          {family.caption() && <p className="muted small">{family.caption()}</p>}
        </nav>
      </Sidebar>

      <main className="centre">
        <div className="tabs" role="tablist" aria-label={t('View', 'Vista')} onKeyDown={tabKeys}>
          {TABS.map(id => <button key={id} id={`tab-${id}`} role="tab" aria-selected={tab === id} aria-controls="panel" tabIndex={tab === id ? 0 : -1} onClick={() => setTab(id)}>{id === 'structure' ? t('Structure', 'Estructura') : id === 'matrix' ? t('Matrix', 'Matriu') : t('Proposal', 'Proposta')}{id === 'patch' && mode === 'weights' && listed > 0 && <span className="count">{listed}</span>}</button>)}
        </div>
        <div id="panel" className="panel" role="tabpanel" aria-labelledby={`tab-${tab}`}>
          {tab === 'structure' && <Structure model={model} version={sel} draft={draft} changed={changed} against={changed.count.size ? against!.name : null} onAdd={addByHand} layer={layerId} onSelect={l => setLayerId(l.id)} onOpen={openLayer} at={at} onAt={setAt} />}
          {tab === 'matrix' && <Matrix model={model} version={sel} layer={layer} draft={draft} onAdd={addByHand} focusRow={row} onEdit={(c, v) => { setRow(null); setNotice(null); update(sel, d => editByHand(d, c, v)) }} />}
          <div hidden={tab !== 'patch'}>
            <Patch mode={mode} names={names} arch={arch} onMode={m => { setMode(m); setError(''); setNotice(null) }}
              onRecoverArch={r => { arch.update(sel, d => recoverArch(d, r)); setError(''); setNotice({ text: r.trained ? t('Round restored.', 'Ronda recuperada.') : t('Round restored. Train it again to save it.', 'Ronda recuperada. Torna-la a entrenar per desar-la.') }) }}
              onArchProposal={(b, p, about) => { arch.update(b, d => propose(d, p, about)); setNotice({ text: t('Architecture proposed. Review it and train it.', 'Arquitectura proposada. Revisa-la i entrena-la.') }) }}
              model={model} base={sel} baseName={version.name} draft={draft} fresh={!!ev && !stale && on > 0} run={auto}
              onRun={r => void follow(r)} onError={setError}
              onRecover={r => void restore(r)}
              onProposal={(b, p) => { update(b, d => mergeProposal(d, p)); setNotice({ text: t(`${plural(size(p), 'change proposed', 'changes proposed')}. Review them and evaluate the patch.`, `${plural(size(p), 'canvi proposat', 'canvis proposats')}. Revisa'ls i avalua la millora.`) }) }}
              onToggle={(ks, v) => { setNotice(null); update(sel, d => ({ ...d, changes: d.changes.map(c => ks.includes(key(c)) ? { ...c, on: v } : c), ops: d.ops.map((o, i) => ks.includes(`op#${i}`) ? { ...o, on: v } : o) })) }}
              onRemove={k => { setNotice(null); update(sel, d => ({ ...d, changes: d.changes.filter(c => key(c) !== k), ops: d.ops.filter((_, i) => `op#${i}` !== k) })) }} />
            {model.trainable && model.origin && <OriginPanel name={model.name} o={model.origin} />}
            {size(version) > 0 && <div className="pane history">
              <h3>{t(`How ${version.name} was made`, `Com es va fer ${version.name}`)}</h3>
              <p className="muted">{t(plural(by(version, 'llm'), 'change by the LLM', 'changes by the LLM'), plural(by(version, 'llm'), "canvi de l'LLM", "canvis de l'LLM"))} {t('and', 'i')} {t(plural(by(version, 'manual'), 'change made by hand', 'changes made by hand'), plural(by(version, 'manual'), 'canvi fet a mà', 'canvis fets a mà'))}.</p>
              {!!version.ops?.length && <ul className="note">{version.ops.map((o, i) => <li key={i}>{opLabel(model, o).text} ({o.author === 'llm' ? 'LLM' : t('by hand', 'a mà')})</li>)}</ul>}
              {!!version.trace?.length && <><p className="muted">{t('It starts from these changes, which it keeps even if the versions are deleted:', "Parteix d'aquests canvis, que conserva encara que s'esborrin les versions:")}</p>
                <ol className="trace">{version.trace.map(s => <li key={s.id}>{s.name}{!model.versions.some(v => v.id === s.id) && ` ${t('(deleted)', '(esborrada)')}`}: {t(plural(size(s), 'change', 'changes'), plural(size(s), 'canvi', 'canvis'))}</li>)}</ol></>}
              {version.provenance?.map((p, i) => <Provenance key={i} p={p} />)}
            </div>}
          </div>
        </div>
        <footer className="bar">
          {error ? <p className="error" role="alert">{error}</p>
            : <p className="status" role="status">{notice ? <>{notice.text}{notice.undo && <button className="link" onClick={notice.undo}>{t('Undo', 'Desfés')}</button>}</>
              : design ? sketch.trained ? t('Proposal trained, not saved', 'Proposta entrenada, sense desar') : sketch.proposal ? t('Proposal not trained', 'Proposta sense entrenar') : t(`No proposal on ${version.name}`, `Sense cap proposta sobre ${version.name}`)
              : listed ? t(`${on} of ${plural(listed, 'change ticked', 'changes ticked')}, on ${version.name}`, `${on} de ${plural(listed, 'canvi marcat', 'canvis marcats')}, sobre ${version.name}`) : t(`No changes on ${version.name}`, `Sense canvis sobre ${version.name}`)}</p>}
          {design ? arch.job?.base === sel
              ? <><span className="muted">{arch.job.text}</span><progress value={arch.job.progress} aria-label={arch.job.text} /><button className="btn" disabled={!arch.job.id} onClick={() => void arch.cancel().catch(e => setError(e.message))}><X size={16} aria-hidden />{t('Cancel', 'Cancel·la')}</button></>
              : sketch.proposal && <>
                <button className="btn quiet" onClick={discardArch}><Trash2 size={16} aria-hidden />{t('Discard', 'Descarta')}</button>
                {!current && <button className={sketch.trained ? 'btn' : 'btn primary'} disabled={!!arch.job || auto?.status === 'running'} onClick={() => void trainArch()}><Play size={16} aria-hidden />{sketch.trained ? t('Train again', 'Torna a entrenar') : t('Train and evaluate', 'Entrena i avalua')}</button>}
                {sketch.trained && <form className="save" onSubmit={e => { e.preventDefault(); void saveArch() }}>
                  <input aria-label={t('Name of the new model', 'Nom del model nou')} placeholder={t('Name of the new model', 'Nom del model nou')} maxLength={60} required value={archName} onChange={e => setArchName(e.target.value)} />
                  <button className="btn primary" disabled={saving || !archName.trim()}><Save size={16} aria-hidden />{saving ? t('Saving…', 'Desant…') : t('Save as a model', 'Desa com a model')}</button>
                </form>}
              </>
            : job?.base === sel
            ? <><progress value={job.progress} aria-label={t('Evaluation progress', "Progrés de l'avaluació")} /><button className="btn" onClick={() => job.id && void call(`/jobs/${job.id}/cancel`, undefined, 'POST').catch(e => setError(e.message))}><X size={16} aria-hidden />{t('Cancel', 'Cancel·la')}</button></>
            : listed > 0 ? <>
              <button className="btn quiet" onClick={discard}><Trash2 size={16} aria-hidden />{t('Discard', 'Descarta')}</button>
              {ev && !stale && on > 0
                ? <form className="save" onSubmit={e => { e.preventDefault(); void save() }}>
                    <input aria-label={t('Version name', 'Nom de la versió')} placeholder={t('Version name', 'Nom de la versió')} maxLength={80} value={name} onChange={e => setName(e.target.value)} />
                    <button className="btn primary" disabled={saving} aria-keyshortcuts="Control+S Meta+S"><Save size={16} aria-hidden />{saving ? t('Saving…', 'Desant…') : t('Save the version', 'Desa la versió')}<kbd aria-hidden>{MOD} S</kbd></button>
                  </form>
                : <button className="btn primary" disabled={!on || !!job} aria-keyshortcuts="Control+Enter Meta+Enter" onClick={() => void evaluate()}><Play size={16} aria-hidden />{ev ? t('Evaluate again', 'Torna a avaluar') : t('Evaluate', 'Avalua')}{on > 0 && ` ${t(plural(on, 'change', 'changes'), plural(on, 'canvi', 'canvis'))}`}<kbd aria-hidden>{MOD} ↵</kbd></button>}
            </> : tab !== 'patch' && <button className="btn primary" onClick={() => { setTab('patch'); setTimeout(() => document.getElementById('goal')?.focus()) }}>{t('Ask the LLM for a proposal', "Demana una proposta a l'LLM")}</button>}
        </footer>
      </main>

      {design && sketch.trained && sketch.reference
        ? <Evaluation model={model} title={t('the proposal', 'la proposta')} now={{ val: sketch.trained.val }} ref_={{ name: t('the reference', 'la referència'), evaluation: { val: sketch.reference.val } }}
            options={[]} choice="auto" auto={null} onChoice={() => {}} stale={false} pending={false} />
        : <Evaluation model={model} title={ev ? t('the patch', 'la millora') : version.name} now={ev ? { val: ev.val } : version.evaluation} parts={ev?.parts} ref_={ref}
        options={options} choice={choice} auto={model.versions.find(v => v.id === autoId)?.name ?? null}
        onChoice={setChoice} stale={stale} pending={!ev && listed > 0} />}
    </div>
  )
}

/** Without those of versions that are no longer there. */
function still<T>(model: Model, drafts: Record<string, T>) {
  const there = Object.entries(drafts).filter(([base]) => model.versions.some(v => v.id === base))
  return there.length === Object.keys(drafts).length ? drafts : Object.fromEntries(there)
}
/** What a draft needs that somebody could delete. */
const inUse = (model: string, base: string, d: Pick<Draft, 'ops' | 'chain'>) => [...refsOf(d), `base:${model}/${base}`, ...d.chain.map(id => `log:${id}`)]

/** What a request carries of a change or an operation: the backend reads the previous values from the model. */
const plain = <T extends { on?: boolean; before?: number }>({ on: _, before: __, ...c }: T) => c

const size = (v: { changes: unknown[]; ops?: unknown[] }) => v.changes.length + (v.ops?.length ?? 0)
const by = (v: Version, author: Author) => [...v.changes, ...v.ops ?? []].filter(c => c.author === author).length

function Sidebar({ children }: { children: React.ReactNode }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="side" data-open={open}>
      <button className="side-toggle" aria-expanded={open} onClick={() => setOpen(!open)}><ChevronDown size={16} aria-hidden />{t('Model and versions', 'Model i versions')}</button>
      <div className="side-body">{children}</div>
    </div>
  )
}
