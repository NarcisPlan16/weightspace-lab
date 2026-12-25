import type { AutoRound, Change, DraftChange, Layer, Metric, Model, Proposal, Result, Run, Version } from './api'

export interface Draft {
  changes: DraftChange[]
  /** Propostes que han portat fins a la millora actual, per ordre. El contingut és a `library`. */
  chain: string[]
  library: Record<string, Proposal>
  rounds: Round[]
  evaluation?: Evaluated
}
export interface Evaluated { id: string; sig: string; val: Result }
/** Una millora avaluada amb almenys una proposta de l'LLM al darrere. */
export interface Round {
  sig: string; chain: string[]; changes: DraftChange[]; auto: boolean
  correct: number; total: number; fixed: number; broken: number; evaluation?: Evaluated
  /** Els criteris de la iteració automàtica, ja escrits. */
  criteria?: { text: string; ok: boolean }[]
}
export const EMPTY: Draft = { changes: [], chain: [], library: {}, rounds: [] }

/** Llegeix els esborranys desats. Els d'abans de les rondes no porten `chain`. */
export function readDrafts(text: string | null): Record<string, Draft> {
  try {
    const all = JSON.parse(text ?? '{}') as Record<string, Partial<Draft> & { proposals?: Proposal[] }>
    return Object.fromEntries(Object.entries(all).map(([k, { proposals, ...d }]) => {
      const old = (proposals ?? []).filter(p => p.id)
      return [k, { ...EMPTY, chain: old.map(p => p.id), library: Object.fromEntries(old.map(p => [p.id, p])), ...d }]
    }))
  } catch { return {} }
}
/** Les avaluacions viuen a la memòria del backend, o sigui que no es desen. */
export const writeDrafts = (ds: Record<string, Draft>) => JSON.stringify(Object.fromEntries(Object.entries(ds)
  .filter(([, d]) => d.changes.length || d.rounds.length)
  .map(([k, d]) => [k, { ...d, evaluation: undefined, rounds: d.rounds.map(r => ({ ...r, evaluation: undefined })) }])))

export const key = (c: { param: string; index: number[] }) => `${c.param}[${c.index.join(',')}]`
export const signature = (d: { changes: DraftChange[] }) => d.changes.filter(c => c.on).map(c => `${key(c)}=${c.after}`).sort().join(';')

export const fmt = (n: number, d = 3) => n.toFixed(d).replace('-', '−').replace('.', ',')
export const signed = (n: number, d = 0) => (n > 0 ? '+' : '') + fmt(n, d)
/** «de» amb apòstrof quan toca: d'Original, de Versió 1. */
export const de = (name: string) => /^h?[aeiouàèéíòóú]/i.test(name) ? `d'${name}` : `de ${name}`
export const plural = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`

export function parseNumber(s: string): number | null {
  const t = s.trim().replace('−', '-').replace(',', '.')
  const n = Number(t)
  return t !== '' && Number.isFinite(n) && Math.abs(n) <= 100 ? n : null
}

export const layerOf = (m: Model, param: string) => m.structure.layers.find(l => l.weight === param || l.bias === param)!
export function inputName(m: Model, l: Layer, j: number) {
  const k = m.structure.layers.indexOf(l)
  return k === 0 ? m.structure.inputs[j] : `neurona ${j + 1}`
}
export function label(m: Model, c: { param: string; index: number[] }) {
  const l = layerOf(m, c.param)
  const where = l.outputs === 1 ? l.name : `${l.name}, neurona ${c.index[0] + 1}`
  return { where, what: c.param === l.bias ? 'biaix' : `pes de ${l === m.structure.layers[0] ? '' : 'la '}${inputName(m, l, c.index[1])}` }
}

/** Valors que una versió té diferents de l'original, amb el valor original. */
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

/** Claus dels pesos que difereixen entre dues versions, amb l'esborrany aplicat a la primera. */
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

/** Una proposta nova substitueix l'anterior de l'LLM, però respecta els canvis fets a mà i els desmarcats. */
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

/** Afegeix una ronda. Si ja hi havia la mateixa millora, només en refresca l'avaluació. */
export function addRound(d: Draft, r: Round): Draft {
  if (!r.chain.length) return d
  const i = d.rounds.findIndex(x => x.sig === r.sig)
  return { ...d, rounds: i < 0 ? [...d.rounds, r] : d.rounds.map((x, j) => j === i ? { ...x, evaluation: r.evaluation } : x) }
}
export function makeRound(changes: DraftChange[], chain: string[], id: string, val: Result, ref: Result, y: number[], auto: boolean): Round {
  const { fixed, broken } = compare(val, ref, y), sig = signature({ changes })
  return { sig, chain, changes, auto, correct: val.correct, total: val.total, fixed: fixed.length, broken: broken.length, evaluation: { id, sig, val } }
}

/** Incorpora les rondes noves d'una iteració automàtica, sense tocar la millora que hi ha en pantalla. */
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

/** Un valor amb la unitat i els decimals que calen per a la seva mètrica. */
export const amount = (m: Metric, v: number) => `${m.integer ? v : fmt(v, m.unit === '%' ? 1 : 4)} ${m.unit === 'punts' && v === 1 ? 'punt' : m.unit}`.trim()
export const sign = (m: Metric) => m.better === 'max' ? '≥' : '≤'
export const usd = (n: number) => `${fmt(n, n < 0.1 ? 4 : 2)} $`
export const clock = (s: number) => s < 60 ? `${Math.floor(s)} s` : `${Math.floor(s / 60)} min ${Math.floor(s % 60)} s`
