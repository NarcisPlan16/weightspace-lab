import { ChevronDown, FileText, FolderInput, Play, Save, Trash2, TriangleAlert, X } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { LANGUAGES, lang, setLang, t, type Lang } from './i18n'
import { call, run, watch, type Author, type DraftOp, type Layer, type Model, type AutoRound, type OutputChange, type Parts, type Result, type Run, type Split, type Version } from './api'
import { assumed, CardDialog } from './Card'
import Evaluation from './Evaluation'
import Evaluations from './Evaluations'
import { hold } from './hold'
import ImportDialog, { ExportButton } from './Import'
import Matrix from './Matrix'
import { lacking, measurable, type Measuring, type Unmeasured } from './Measures'
import OriginPanel from './Origin'
import Patch from './Patch'
import { Provenance } from './Provenance'
import { everyNeuron, LayerList, placeOf, TOP, type At } from './Blocks'
import SettingsButton from './Settings'
import { useSlices } from './Slices'
import Structure from './Structure'
import { addOp, addRound, addRun, chainOps, counted, differing, editByHand, EMPTY, fromDiff, figuresOf, items, key, makeRound, mergeProposal, opLabel, plural, parentOf, readDrafts, recover, refsOf, signature, unmeasure, writeDrafts, type Draft, type Round } from './model'
import { caption, delta, evaluated, saved, score } from './views'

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
  const [opened, setOpened] = useState<Record<string, Model>>({})
  const show = useCallback((m: Model) => {
    setOpened(o => o[m.name]?.sha256 === m.sha256 ? o : { ...o, [m.name]: m })
    setModel(m.name)
  }, [])
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [importing, setImporting] = useState(false)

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
      m => setOpened(o => o[name] ? { ...o, [name]: m } : o), e => setError((e as Error).message))
  }
  const example = async () => {
    setBusy(true); setError('')
    try { await call('/models/example', undefined, 'POST'); await start() } catch (e) { setError((e as Error).message) }
    setBusy(false)
  }

  const imported = async (name: string) => {
    setError('')
    try { setNames(await call<string[]>('/models')) } catch (e) { setError((e as Error).message) }
    await open(name)
    setTimeout(() => document.querySelector<HTMLElement>('.top .model select')?.focus())
  }

  const explorers = Object.values(opened).map(m => <Explorer key={m.name + m.sha256} active={m.name === model} model={m} names={names ?? []} picker={<><LanguagePicker onPick={pickLanguage} /><SettingsButton onVersions={reload} /></>} onModel={open}
    onImport={() => setImporting(true)} onCard={next => setOpened(o => ({ ...o, [m.name]: next }))}
    onVersion={v => setOpened(o => ({ ...o, [m.name]: { ...o[m.name], versions: [...o[m.name].versions, v] } }))} />)
  return <>{explorers}{importing && <ImportDialog onClose={() => setImporting(false)} onImported={n => void imported(n)} />}{!model && (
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
          <p>{t('Open the example MLP, which classifies points into two classes. It is already trained and stays on this computer.', "Obre l'MLP d'exemple, que classifica punts en dues classes. Ja ve entrenat i es queda en aquest ordinador.")}</p>
          <button className="btn primary" disabled={busy} onClick={() => void example()}><Play size={16} aria-hidden />{busy ? t('Opening…', 'Obrint…') : t('Open the example MLP', "Obre l'MLP d'exemple")}</button>
          <button className="btn" aria-haspopup="dialog" onClick={() => setImporting(true)}><FolderInput size={16} aria-hidden />{t('Import your own model', 'Importa un model teu')}</button>
          <p className="muted small">{t('Any file of PyTorch weights: .pt, .pth, .safetensors, a .zip package or a folder.', 'Qualsevol fitxer de pesos de PyTorch: .pt, .pth, .safetensors, un paquet .zip o una carpeta.')}</p>
        </>}
    </main>
  )}</>
}

function Explorer({ active, model, names, picker, onModel, onVersion, onImport, onCard }: { active: boolean; model: Model; names: string[]; picker: React.ReactNode; onModel: (n: string) => void; onVersion: (v: Version) => void
  onImport: () => void; onCard: (m: Model) => void }) {
  const store = `weightspace-drafts-${model.sha256}`
  const { layers } = model.structure
  const { measure } = model.can
  const [carding, setCarding] = useState(false)
  const [evaluations, setEvaluations] = useState(false)
  /** By version, so that they carry on while another one is looked at. */
  const [measuring, setMeasuring] = useState<Record<string, Measuring>>({})
  const [unmeasured, setUnmeasured] = useState<Record<string, Unmeasured>>({})
  const [comparing, setComparing] = useState(false)
  const [picked, setSel] = useState('original')
  /** The open version may have been deleted in the settings. */
  const sel = model.versions.some(v => v.id === picked) ? picked : 'original'
  const [tab, setTab] = useState<Tab>('structure')
  const [layerId, setLayerId] = useState(layers[0]?.id ?? '')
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
  const [notice, setNotice] = useState<{ text: string; undo?: () => void; holds?: string[] } | null>(null)
  // Messages already on screen were written in the previous language.
  const spoken = useRef(lang)
  useEffect(() => { if (spoken.current !== lang) { spoken.current = lang; setNotice(null); setError(''); setUnmeasured({}) } })

  useEffect(() => {
    try { localStorage.setItem(store, writeDrafts(drafts)) } catch { /* no storage */ }
  }, [drafts, store])

  /** What the drafts use, and what can still be undone, is not deleted: matrices, the version they start from and their entries in the log. */
  const held = useMemo(() => JSON.stringify([...new Set(Object.entries(drafts).flatMap(([base, d]) => items(d).length ? inUse(model.name, base, d) : []))].sort()), [drafts, model.name])
  const undoable = JSON.stringify(notice?.holds ?? [])
  useEffect(() => hold(model.name, JSON.parse(held), true), [held, model.name])
  useEffect(() => { if (undoable !== '[]') hold(model.name, [...JSON.parse(held), ...JSON.parse(undoable)], false); else hold(model.name, JSON.parse(held), false) }, [undoable, held, model.name])

  // A reply may arrive for a version deleted in another tab: nobody could reach it, and it would hold its entries for ever.
  useEffect(() => setDrafts(ds => still(model, ds)), [model, drafts])

  // What was measured with another evaluation or network says nothing now.
  const chosenEvaluation = model.evaluating?.id ?? null, measuredWith = model.evaluating?.key ?? null
  const was = useRef<{ id: string | null; key: string | null }>(undefined)
  useEffect(() => {
    const before = was.current
    was.current = { id: chosenEvaluation, key: measuredWith }
    // A key that was not known yet is only being learnt, perhaps by the measurement that has just failed: nothing goes.
    if (before && before.id === chosenEvaluation && (before.key === measuredWith || before.key === null)) return
    setDrafts(ds => Object.fromEntries(Object.entries(ds).map(([k, d]) => [k, unmeasure(d, measuredWith)])))
    setUnmeasured({})
  }, [chosenEvaluation, measuredWith])

  const version = model.versions.find(v => v.id === sel)!
  const draft = drafts[sel] ?? EMPTY
  const draftsRef = useRef(drafts)
  draftsRef.current = drafts
  const update = (base: string, f: (d: Draft) => Draft) => setDrafts(ds => ({ ...ds, [base]: f(ds[base] ?? EMPTY) }))
  // Saving the card may change the layers.
  const layer = layers.find(l => l.id === layerId) ?? layers[0]
  const listed = items(draft).length
  const on = items(draft).filter(c => c.on).length
  // Without measures, the backend keeping a patch says nothing to show.
  const ev = listed && measure ? draft.evaluation : undefined
  const stale = !!ev && ev.sig !== signature(draft)
  const change = !measure && on > 0 && draft.evaluation?.sig === signature(draft) ? draft.evaluation.change : undefined
  const autoId = ev ? sel : version.parent
  const refId = choice === 'auto' ? autoId : choice
  const ref = model.versions.find(v => v.id === refId && (ev || v.id !== sel)) ?? null
  const options = model.versions.filter(v => ev || v.id !== sel)
  const against = ref ?? (on ? version : null)
  const keysChanged = useMemo(() => differing(model.versions, sel, against?.id ?? sel, draft.changes), [model.versions, sel, against, draft.changes])
  const onOps = useMemo(() => draft.ops.filter(o => o.on), [draft.ops])
  const ops = useMemo(() => [...chainOps(model.versions, sel, against?.id ?? sel), ...onOps], [model.versions, sel, against, onOps])
  const slices = useSlices(model)
  /** With operations, the changes are counted by the backend: the zones, in the slices on screen. */
  const asked = ops.length ? JSON.stringify({ base: sel, against: against?.id ?? sel, ops: onOps.map(plain),
    changes: draft.changes.filter(c => c.on).map(plain), excluded: draft.changes.filter(c => !c.on).map(plain), at: Object.keys(slices).length ? slices : undefined }) : ''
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
    const figures = (val: Result) => figuresOf(val, base.evaluation.val)
    let all: AutoRound[] = [], now = first, before = ''
    setDrafts(ds => { before = signature(ds[first.base] ?? EMPTY); return ds })
    for (;;) {
      const news = now.rounds, run: Run = { ...first, ...now, rounds: [...all, ...news] }
      all = run.rounds
      setAuto(run)
      if (localStorage.getItem(seen)) return
      if (news.length) setDrafts(ds => ({ ...ds, [run.base]: addRun(ds[run.base] ?? EMPTY, run, news, figures) }))
      if (run.status === 'done' && all.length === run.total) {
        // It may have ended because what measures changed.
        if (run.reason === 'error') void refresh()
        const best = all.find(r => r.n === run.best)
        if (best) setDrafts(ds => {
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
  }, [model.versions])
  useEffect(() => { void call<Run | null>(`/models/${model.name}/run`).then(r => { if (r) void follow(r) }, () => { /* the next action will show it */ }) }, [model.name, follow])

  /** What measuring adds to the versions comes with the model, and with it whether the known figure matches. */
  const refresh = () => call<Model>(`/models/${model.name}`).then(onCard, e => setError((e as Error).message))
  const without = <T,>(all: Record<string, T>, vid: string) => { const { [vid]: _, ...rest } = all; return rest }
  /** One measurement at a time per version: whoever asks while it runs waits for it. */
  const pending = useRef<Record<string, Promise<string>>>({})
  /** Resolves to why it failed, or to nothing. `saved`: the name of a version just saved, to say that it is there even if this fails.
      `job`: one that was already running when the page was opened. */
  const measureVersion = (vid: string, splits: Split[], saved = '', job = '') => pending.current[vid] ??= (async () => {
    setUnmeasured(f => without(f, vid))
    setMeasuring(m => ({ ...m, [vid]: { id: job, progress: 0 } }))
    let why = ''
    const progress = (progress: number) => setMeasuring(m => m[vid] ? { ...m, [vid]: { ...m[vid], progress } } : m)
    try {
      const r = job ? await watch<Version>(job, progress)
        : await run<Version>(`/models/${model.name}/versions/${vid}/measure`, { splits }, id => setMeasuring(m => ({ ...m, [vid]: { id, progress: 0 } })), progress)
      if (!r) why = t('Measurement cancelled.', 'Mesura cancel·lada.')
    } catch (e) { why = (e as Error).message }
    if (why) setUnmeasured(f => ({ ...f, [vid]: { error: why, splits, saved } }))
    // Each split is stored as soon as it is ready, also when a later one fails.
    await refresh()
    setMeasuring(m => without(m, vid))
    delete pending.current[vid]
    return why
  })()
  // After a reload, what is being measured is followed, on the version it belongs to.
  useEffect(() => {
    const [first] = model.measuring ?? []
    if (first) setSel(first.version)
    for (const j of model.measuring ?? []) void measureVersion(j.version, j.splits, '', j.job)
  }, [])
  const cancelMeasure = () => { const j = measuring[sel]; if (j?.id) void call(`/jobs/${j.id}/cancel`, undefined, 'POST').catch(e => setError(e.message)) }
  const compareOutput = async () => {
    setComparing(true); setError('')
    try { await keep(sel, draft) } catch (e) { setError((e as Error).message) }
    setComparing(false)
  }
  const pick = (id: string) => { setSel(id); setChoice('auto'); setError(''); setNotice(null); setName('') }
  const openLayer = (l: Layer, r?: number) => { setLayerId(l.id); setRow(r ?? null); setTab('matrix') }

  /** What a request to evaluate a patch carries. */
  const patch = (base: string, { ops, changes, chain }: Draft) => ({ base, ops: ops.filter(o => o.on).map(plain), changes: changes.filter(c => c.on).map(plain),
    excluded: changes.filter(c => !c.on).map(plain), proposal: chain.at(-1) ?? null })
  /** Without measures, evaluating only checks a patch and keeps it in the backend, to save it or to send it to the LLM. */
  const keep = async (base: string, d: Draft) => {
    const sig = signature(d)
    const r = await run<{ evaluation: string; change?: OutputChange }>(`/models/${model.name}/evaluate`, patch(base, d), () => {})
    if (!r) throw new Error(t('The patch could not be prepared. Try again.', "No s'ha pogut preparar la millora. Torna-ho a provar."))
    const evaluation = { id: r.evaluation, sig, val: null, change: r.change }
    update(base, now => ({ ...now, ...(signature(now) === sig && { evaluation }), rounds: now.rounds.map(x => x.sig === sig ? { ...x, evaluation } : x) }))
    return r.evaluation
  }
  /** Without measures no evaluation makes a round, so each proposal does, as it arrives. */
  const propose = (base: string, p: Parameters<typeof mergeProposal>[1]) => {
    if (measure) {
      update(base, d => mergeProposal(d, p))
      setNotice({ text: t(`${plural(size(p), 'change proposed', 'changes proposed')}. Review them and evaluate the patch.`, `${plural(size(p), 'canvi proposat', 'canvis proposats')}. Revisa'ls i avalua la millora.`) })
      return
    }
    const take = (d: Draft) => {
      const m = mergeProposal(d, p)
      return addRound(m, { ...makeRound(m.changes, m.ops, m.chain, '', null, {}, false), evaluation: undefined })
    }
    const next = take(draftsRef.current[base] ?? EMPTY)
    update(base, take)
    setNotice({ text: t(`${plural(size(p), 'change proposed', 'changes proposed')}. Review them and save the version.`, `${plural(size(p), 'canvi proposat', 'canvis proposats')}. Revisa'ls i desa la versió.`) })
    // If it fails, this round is only missing from what later requests tell the LLM.
    if (items(next).some(c => c.on)) void keep(base, next).catch(() => {})
  }
  const evaluate = async () => {
    const base = sel, sig = signature(draft), { changes, chain } = draft
    setError(''); setNotice(null)
    setJob({ base, id: '', progress: 0 })
    try {
      const ops = draft.ops
      const r = await run<{ evaluation: string; val: Result; parts?: Parts }>(`/models/${model.name}/evaluate`, patch(base, draft),
        id => setJob({ base, id, progress: 0 }), progress => setJob(j => j && { ...j, progress }))
      // The halves only matter for a patch from an LLM that saw one of them.
      const parts = draft.library[chain.at(-1) ?? '']?.tools ? r?.parts : undefined
      if (r) { update(base, d => addRound(
        // If an already evaluated round was restored meanwhile, its result is not overwritten.
        d.evaluation && signature(d) !== sig && d.evaluation.sig === signature(d) ? d : { ...d, evaluation: { id: r.evaluation, sig, val: r.val, parts } },
        { ...makeRound(changes, ops, chain, r.evaluation, r.val, { ...figuresOf(r.val, version.evaluation.val), parts }, false), with: measuredWith })); setNotice({ text: evaluated(model, r.val) }) }
      else setNotice({ text: t('Evaluation cancelled. The patch is kept.', 'Avaluació cancel·lada. La millora es conserva.') })
    } catch (e) { setError((e as Error).message) }
    setJob(null)
  }
  const save = async () => {
    if (!canSave) return
    const base = sel
    setSaving(true); setError('')
    try {
      const evaluation = measure ? ev!.id : await keep(base, draft)
      const v = await call<Version>(`/models/${model.name}/versions`, { evaluation, name, proposals: draft.chain.slice(-200) })
      onVersion(v)
      setDrafts(ds => { const { [base]: _, ...rest } = ds; return rest })
      pick(v.id)
      setNotice({ text: saved(model, v) })
      justSaved.current = true
      if (model.can.on_demand && measurable(model) && lacking(model, v).length) void measureVersion(v.id, lacking(model, v), v.name)
    } catch (e) {
      // Without a valid evaluation in the backend, it must be possible to evaluate again.
      update(base, d => ({ ...d, evaluation: undefined }))
      setError((e as Error).message)
    }
    setSaving(false)
  }
  /** The form that had the focus goes away once the version is saved. */
  const justSaved = useRef(false)
  useEffect(() => {
    if (saving || !justSaved.current) return
    justSaved.current = false
    keepFocus('footer.bar button.primary', '[role=tab][aria-selected=true]')
  }, [saving])
  /** If its matrices were deleted, the present draft stays as it was. */
  const restore = async (r: Round) => {
    const base = sel
    setError('')
    try { await Promise.all(refsOf(r).map(ref => call(`/models/${model.name}/matrices/${ref}/map?rows=1&cols=1`))) } catch (e) { setNotice(null); setError((e as Error).message); return }
    update(base, d => recover(d, r))
    setNotice({ text: r.evaluation || !measure ? t('Round restored.', 'Ronda recuperada.') : t('Round restored. Evaluate it again to save it.', 'Ronda recuperada. Torna-la a avaluar per desar-la.') })
  }
  const discard = () => {
    const base = sel, old = draft
    update(base, () => EMPTY); setError('')
    setNotice({ text: t('Patch discarded.', 'Millora descartada.'), holds: inUse(model.name, base, old), undo: () => { update(base, () => old); setNotice(null) } })
  }
  /** Saving is the next step: the patch is evaluated or cannot be. */
  const ready = on > 0 && (!measure || !!ev && !stale)
  const canSave = ready && !saving
  const canEvaluate = measure && listed > 0 && on > 0 && !job && !canSave
  const addByHand = (ops: DraftOp[]) => {
    const base = sel, old = draft
    update(base, d => ops.reduce(addOp, d)); setError('')
    setNotice({ text: t('Added to the patch.', 'Afegit a la millora.'), holds: inUse(model.name, base, old), undo: () => { update(base, () => old); setNotice(null) } })
  }
  /** Ctrl or ⌘ with Enter evaluates and with S saves. Enter does nothing inside a field, so typing is not overridden. */
  const keys = useRef<(e: globalThis.KeyboardEvent) => void>(() => {})
  keys.current = e => {
    if (!active || document.querySelector('dialog[open]') || !(e.ctrlKey || e.metaKey) || e.altKey || e.shiftKey || e.repeat) return
    const field = (e.target as HTMLElement).closest('textarea, input:not([type=checkbox]), select')
    if (e.key === 'Enter' && canEvaluate && !field) { e.preventDefault(); void evaluate() }
    // Where there is nothing to evaluate, it must not press the focused button.
    if (e.key === 'Enter' && !measure && !field) e.preventDefault()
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
        <button type="button" className="btn quiet import" aria-haspopup="dialog" title={t('Import a model', 'Importa un model')} onClick={onImport}><FolderInput size={16} aria-hidden /><span>{t('Import', 'Importa')}<span className="sr"> {t('a model', 'un model')}</span></span></button>
        <span className="crumb" aria-hidden />
        <span className="current"><span className="sr">{t('Open version', 'Versió oberta')}: </span>{version.name}{listed > 0 && <span className="draft">{t('draft', 'esborrany')}</span>}</span>
        <ExportButton model={model} version={version} />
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
              const figure = score(model, v.evaluation.val)
              return <li key={v.id}><button aria-current={sel === v.id || undefined} onClick={() => pick(v.id)}>
                <span className="vname">{v.name}</span>
                <span className="vmeta">{from ? t(`${plural(size(v), 'change', 'changes')} on ${from.name}`, `${plural(size(v), 'canvi', 'canvis')} sobre ${from.name}`) : t('Never modified', 'No es modifica mai')}</span>
                {figure && <span className="vscore">{figure}{parent && delta(model, v.evaluation.val, parent.evaluation.val)}</span>}
                {!!drafts[v.id] && items(drafts[v.id]).length > 0 && <span className="vdraft">{t('Patch in draft', 'Millora en esborrany')}</span>}
              </button></li>
            })}
          </ul>
          {caption(model) && <p className="muted small">{caption(model)}</p>}
        </nav>
      </Sidebar>

      <main className="centre">
        <div className="tabs" role="tablist" aria-label={t('View', 'Vista')} onKeyDown={tabKeys}>
          {TABS.map(id => <button key={id} id={`tab-${id}`} role="tab" aria-selected={tab === id} aria-controls="panel" tabIndex={tab === id ? 0 : -1} onClick={() => setTab(id)}>{id === 'structure' ? t('Structure', 'Estructura') : id === 'matrix' ? t('Matrix', 'Matriu') : t('Proposal', 'Proposta')}{id === 'patch' && listed > 0 && <span className="count">{listed}</span>}</button>)}
        </div>
        <div id="panel" className="panel" role="tabpanel" aria-labelledby={`tab-${tab}`}>
          {tab === 'structure' && model.card && <div className="card-bar">
            {assumed(model.card, model.notes) && <p className="note"><TriangleAlert size={16} aria-hidden /><span>{t('Some of what is shown of this network is assumed.', "Part del que es mostra d'aquesta xarxa és suposat.")}<button className="link" onClick={() => setCarding(true)}>{t('Review it', 'Revisa-ho')}</button></span></p>}
            <button className="btn" aria-haspopup="dialog" onClick={() => setCarding(true)}><FileText size={16} aria-hidden />{t('Card', 'Fitxa')}</button>
          </div>}
          {tab === 'structure' && <Structure model={model} version={sel} draft={draft} changed={changed} against={changed.count.size ? against!.name : null} onAdd={addByHand} layer={layerId} onSelect={l => setLayerId(l.id)} onOpen={openLayer} at={at} onAt={setAt} />}
          {tab === 'matrix' && layer && <Matrix model={model} version={sel} layer={layer} draft={draft} changed={changed} onAdd={addByHand} focusRow={row} onEdit={(c, v) => { setRow(null); setNotice(null); update(sel, d => editByHand(d, c, v)) }} />}
          <div hidden={tab !== 'patch'}>
            <Patch model={model} base={sel} baseName={version.name} draft={draft} fresh={!!ev && !stale && on > 0} run={auto} keep={() => keep(sel, draft)}
              measuring={measuring[sel]} onMeasure={splits => measureVersion(sel, splits)} onCancelMeasure={cancelMeasure} onRefresh={refresh}
              onRun={r => void follow(r)} onError={setError}
              onRecover={r => void restore(r)}
              onProposal={propose}
              onToggle={(ks, v) => { setNotice(null); update(sel, d => ({ ...d, changes: d.changes.map(c => ks.includes(key(c)) ? { ...c, on: v } : c), ops: d.ops.map((o, i) => ks.includes(`op#${i}`) ? { ...o, on: v } : o) })) }}
              onRemove={k => { setNotice(null); update(sel, d => ({ ...d, changes: d.changes.filter(c => key(c) !== k), ops: d.ops.filter((_, i) => `op#${i}` !== k) })) }} />
            {model.origin && <OriginPanel name={model.name} o={model.origin} />}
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
              : listed ? t(`${on} of ${plural(listed, 'change ticked', 'changes ticked')}, on ${version.name}`, `${on} de ${plural(listed, 'canvi marcat', 'canvis marcats')}, sobre ${version.name}`) : t(`No changes on ${version.name}`, `Sense canvis sobre ${version.name}`)}
              {!measure && listed > 0 && <span className="unmeasured">{t('Nothing has been measured.', "No s'ha mesurat res.")}</span>}</p>}
          {job?.base === sel
            ? <><progress value={job.progress} aria-label={t('Evaluation progress', "Progrés de l'avaluació")} /><button className="btn" onClick={() => job.id && void call(`/jobs/${job.id}/cancel`, undefined, 'POST').catch(e => setError(e.message))}><X size={16} aria-hidden />{t('Cancel', 'Cancel·la')}</button></>
            : listed > 0 ? <>
              <button className="btn quiet" onClick={discard}><Trash2 size={16} aria-hidden />{t('Discard', 'Descarta')}</button>
              {ready
                ? <form className="save" onSubmit={e => { e.preventDefault(); void save() }}>
                    <input aria-label={t('Version name', 'Nom de la versió')} placeholder={t('Version name', 'Nom de la versió')} maxLength={80} value={name} onChange={e => setName(e.target.value)} />
                    <button className="btn primary" disabled={saving} aria-keyshortcuts="Control+S Meta+S"><Save size={16} aria-hidden />{saving ? t('Saving…', 'Desant…') : t('Save the version', 'Desa la versió')}<kbd aria-hidden>{MOD} S</kbd></button>
                  </form>
                : <button className="btn primary" disabled={!on || !!job} aria-keyshortcuts="Control+Enter Meta+Enter" onClick={() => void evaluate()}><Play size={16} aria-hidden />{ev ? t('Evaluate again', 'Torna a avaluar') : t('Evaluate', 'Avalua')}{on > 0 && ` ${t(plural(on, 'change', 'changes'), plural(on, 'canvi', 'canvis'))}`}<kbd aria-hidden>{MOD} ↵</kbd></button>}
            </> : tab !== 'patch' && <button className="btn primary" onClick={() => { setTab('patch'); setTimeout(() => document.getElementById('goal')?.focus()) }}>{t('Ask the LLM for a proposal', "Demana una proposta a l'LLM")}</button>}
        </footer>
      </main>

      <Evaluation model={model} title={ev || !measure && on > 0 ? t('the patch', 'la millora') : version.name} version={version}
        now={ev ? { val: ev.val! } : version.evaluation} draft={!!ev || !measure && on > 0} parts={ev?.parts} ref_={ref}
        options={options} choice={choice} auto={model.versions.find(v => v.id === autoId)?.name ?? null}
        onChoice={setChoice} stale={stale} pending={measure && !ev && listed > 0}
        job={measuring[sel]} failed={unmeasured[sel]} onMeasure={splits => void measureVersion(sel, splits, unmeasured[sel]?.saved)} onCancel={cancelMeasure}
        change={change} canCompare={model.can.run && !measure && on > 0} comparing={comparing} onCompare={() => void compareOutput()}
        onEvaluations={() => setEvaluations(true)} onCard={() => setCarding(true)} onRefresh={refresh} />
      {evaluations && <Evaluations model={model} onClose={() => { setEvaluations(false); keepFocus('.eval-with button, .evaluation .choose') }} onModel={onCard} />}
      {carding && <CardDialog model={model} onClose={() => { setCarding(false); keepFocus('.card-bar button, .eval-with button, .evaluation .choose') }} onSaved={m => { setAt(TOP); onCard(m) }} />}
    </div>
  )
}

/** After a dialog closes: if what opened it is no longer there, the focus goes to what is in its place. */
const keepFocus = (...selectors: string[]) => setTimeout(() => {
  if (document.activeElement === document.body) selectors.map(s => document.querySelector<HTMLElement>(s)).find(Boolean)?.focus()
})

/** Without those of versions that are no longer there. */
function still<T>(model: Model, drafts: Record<string, T>) {
  const there = Object.entries(drafts).filter(([base]) => model.versions.some(v => v.id === base))
  return there.length === Object.keys(drafts).length ? drafts : Object.fromEntries(there)
}
/** What a draft needs that somebody could delete. */
const inUse = (model: string, base: string, d: Draft) => [...refsOf(d), `base:${model}/${base}`, ...d.chain.map(id => `log:${id}`)]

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
