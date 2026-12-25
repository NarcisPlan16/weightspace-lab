import type { AutoRound, Change, DraftChange, Layer, Metric, Model, Proposal, Result, Run, Version } from './api'
import { decimal, t } from './i18n'

export interface Draft {
  changes: DraftChange[]
  /** Proposals that led to the current patch, in order. Their content is in `library`. */
  chain: string[]
  library: Record<string, Proposal>
  rounds: Round[]
  evaluation?: Evaluated
}
export interface Evaluated { id: string; sig: string; val: Result }
/** An evaluated patch with at least one LLM proposal behind it. */
export interface Round {
  sig: string; chain: string[]; changes: DraftChange[]; auto: boolean
  correct: number; total: number; fixed: number; broken: number; evaluation?: Evaluated
  /** The criteria of the automatic iteration, already written out. */
  criteria?: { text: string; ok: boolean }[]
}
export const EMPTY: Draft = { changes: [], chain: [], library: {}, rounds: [] }

/** Reads the stored drafts. Those from before rounds have no `chain`. */
export function readDrafts(text: string | null): Record<string, Draft> {
  try {
    const all = JSON.parse(text ?? '{}') as Record<string, Partial<Draft> & { proposals?: Proposal[] }>
    return Object.fromEntries(Object.entries(all).map(([k, { proposals, ...d }]) => {
      const old = (proposals ?? []).filter(p => p.id)
      return [k, { ...EMPTY, chain: old.map(p => p.id), library: Object.fromEntries(old.map(p => [p.id, p])), ...d }]
    }))
  } catch { return {} }
}
/** Evaluations live in the backend's memory, so they are not stored. */
export const writeDrafts = (ds: Record<string, Draft>) => JSON.stringify(Object.fromEntries(Object.entries(ds)
  .filter(([, d]) => d.changes.length || d.rounds.length)
  .map(([k, d]) => [k, { ...d, evaluation: undefined, rounds: d.rounds.map(r => ({ ...r, evaluation: undefined })) }])))

export const key = (c: { param: string; index: number[] }) => `${c.param}[${c.index.join(',')}]`
export const signature = (d: { changes: DraftChange[] }) => d.changes.filter(c => c.on).map(c => `${key(c)}=${c.after}`).sort().join(';')

export const fmt = (n: number, d = 3) => decimal(n.toFixed(d).replace('-', '−'))
export const signed = (n: number, d = 0) => (n > 0 ? '+' : '') + fmt(n, d)
/** The Catalan «de», with an apostrophe when needed: d'Original, de Versió 1. */
export const de = (name: string) => /^h?[aeiouàèéíòóú]/i.test(name) ? `d'${name}` : `de ${name}`
export const plural = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`

export function parseNumber(s: string): number | null {
  const text = s.trim().replace('−', '-').replace(',', '.')
  const n = Number(text)
  return text !== '' && Number.isFinite(n) && Math.abs(n) <= 100 ? n : null
}

export const layerOf = (m: Model, param: string) => m.structure.layers.find(l => l.weight === param || l.bias === param)!
export function inputName(m: Model, l: Layer, j: number) {
  const k = m.structure.layers.indexOf(l)
  return k === 0 ? m.structure.inputs[j] : t(`neuron ${j + 1}`, `neurona ${j + 1}`)
}
export function label(m: Model, c: { param: string; index: number[] }) {
  const l = layerOf(m, c.param)
  const where = l.outputs === 1 ? l.name : `${l.name}, ${t('neuron', 'neurona')} ${c.index[0] + 1}`
  const from = () => inputName(m, l, c.index[1])
  return { where, what: c.param === l.bias ? t('bias', 'biaix')
    : t(`weight from ${from()}`, `pes de ${l === m.structure.layers[0] ? '' : 'la '}${from()}`) }
}

/** Values that differ from the original in a version, with the original value. */
function overrides(versions: Version[], id: string) {
  const byId = new Map(versions.map(v => [v.id, v]))
  const chain: Change[][] = []
  for (let v = byId.get(id); v?.parent; v = byId.get(v.parent)) chain.unshift(v.changes)
  const out = new Map<string, { param: string; original: number; value: number }>()
  for (const c of chain.flat()) {
    const k = key(c)
    out.set(k, { param: c.param, original: out.get(k)?.original ?? c.before, value: c.after })
  }
  return out
}

/** Keys of the weights that differ between two versions, with the draft applied to the first. */
export function differing(versions: Version[], a: string, b: string, draft: DraftChange[]) {
  const A = overrides(versions, a), B = overrides(versions, b)
  for (const c of draft) if (c.on) A.set(key(c), { param: c.param, original: A.get(key(c))?.original ?? c.before, value: c.after })
  const out = new Map<string, string>()
  for (const k of new Set([...A.keys(), ...B.keys()])) {
    const x = A.get(k), y = B.get(k), o = (x ?? y)!
    if ((x?.value ?? o.original) !== (y?.value ?? o.original)) out.set(k, o.param)
  }
  return out
}

/** A new proposal replaces the LLM's previous one but keeps hand-made and unticked changes. */
export function mergeProposal(d: Draft, p: Proposal & { changes: Change[] }): Draft {
  const { changes, ...proposal } = p
  const manual = new Map(d.changes.filter(c => c.author === 'manual').map(c => [key(c), c]))
  const off = new Set(d.changes.filter(c => !c.on).map(key))
  const fresh = changes.filter(c => !manual.has(key(c))).map(c => ({ ...c, author: 'llm' as const, proposed: null, on: !off.has(key(c)) }))
  const kept = [...manual.values()].map(c => {
    const hit = changes.find(x => key(x) === key(c))
    return hit ? { ...c, proposed: hit.after, reason: hit.reason } : c
  })
  return { ...d, changes: [...fresh, ...kept], chain: [...d.chain, proposal.id], library: { ...d.library, [proposal.id]: proposal } }
}

export function editByHand(d: Draft, c: { param: string; index: number[]; before: number }, after: number): Draft {
  const old = d.changes.find(x => key(x) === key(c))
  if (old ? old.after === after : c.before === after) return d
  const rest = d.changes.filter(x => key(x) !== key(c))
  if (after === c.before) return { ...d, changes: rest }
  const next: DraftChange = {
    ...c, after, on: true, author: 'manual', reason: old?.reason ?? '',
    proposed: old ? (old.author === 'llm' ? old.after : old.proposed) : null,
  }
  return { ...d, changes: old ? d.changes.map(x => x === old ? next : x) : [...d.changes, next] }
}

export function compare(now: Result, ref: Result, y: number[]) {
  const fixed: number[] = [], broken: number[] = []
  now.pred.forEach((p, i) => {
    if (p === y[i] && ref.pred[i] !== y[i]) fixed.push(i)
    if (p !== y[i] && ref.pred[i] === y[i]) broken.push(i)
  })
  return { fixed, broken }
}

/** Adds a round. If the same patch was already there, only its evaluation is refreshed. */
export function addRound(d: Draft, r: Round): Draft {
  if (!r.chain.length) return d
  const i = d.rounds.findIndex(x => x.sig === r.sig)
  return { ...d, rounds: i < 0 ? [...d.rounds, r] : d.rounds.map((x, j) => j === i ? { ...x, evaluation: r.evaluation } : x) }
}
export function makeRound(changes: DraftChange[], chain: string[], id: string, val: Result, ref: Result, y: number[], auto: boolean): Round {
  const { fixed, broken } = compare(val, ref, y), sig = signature({ changes })
  return { sig, chain, changes, auto, correct: val.correct, total: val.total, fixed: fixed.length, broken: broken.length, evaluation: { id, sig, val } }
}

/** Takes in the new rounds of an automatic iteration without touching the patch on screen. */
export function addRun(d: Draft, run: Run, news: AutoRound[], ref: Result, y: number[]): Draft {
  let out = d, chain = [...run.chain, ...run.rounds.filter(r => r.n < (news[0]?.n ?? 0)).map(r => r.proposal.id)]
  for (const r of news) {
    chain = [...chain, r.proposal.id]
    out = { ...out, library: { ...out.library, [r.proposal.id]: r.proposal } }
    if (r.val && r.evaluation) out = addRound(out, {
      ...makeRound(r.changes.map(c => ({ ...c, on: true })), chain, r.evaluation, r.val, ref, y, true),
      criteria: run.criteria.map((c, i) => ({ text: `${c.label}: ${amount(c, r.scores![i].value)}`, ok: r.scores![i].ok })),
    })
  }
  return out
}
export const recover = (d: Draft, r: Round): Draft => ({ ...d, changes: r.changes, chain: r.chain, evaluation: r.evaluation })

/** A value with the unit and decimals its metric needs. */
export const amount = (m: Metric, v: number) => `${m.integer ? v : fmt(v, m.unit === '%' ? 1 : 4)} ${v === 1 && (m.unit === 'punts' || m.unit === 'points') ? m.unit.slice(0, -1) : m.unit}`.trim()
export const sign = (m: Metric) => m.better === 'max' ? '≥' : '≤'
export const usd = (n: number) => { const v = fmt(n, n < 0.1 ? 4 : 2); return t(`$${v}`, `${v} $`) }
export const clock = (s: number) => s < 60 ? `${Math.floor(s)} s` : `${Math.floor(s / 60)} min ${Math.floor(s % 60)} s`
