import { matrixValue, revive, spell, type AutoRound, type Change, type DraftChange, type DraftOp, type Layer, type Metric, type Model, type Op, type OutputChange, type Param, type Parts, type Proposal, type Result, type Run, type Summary, type TraceStep, type Version } from './api'
import { decimal, t } from './i18n'
import { say } from './views/common'

export interface Draft {
  changes: DraftChange[]
  /** Applied in order, before the changes. */
  ops: DraftOp[]
  /** Proposals that led to the current patch, in order. Their content is in `library`. */
  chain: string[]
  library: Record<string, Proposal>
  rounds: Round[]
  evaluation?: Evaluated
}
/** `val` is null for a model that is not measured. */
export interface Evaluated { id: string; sig: string; val: Result | null; parts?: Parts; change?: OutputChange }
/** How a round did against its starting version: what its result allows. */
export interface Figures { metrics?: Summary['metrics']; examples?: Summary['examples']; fixed?: number; broken?: number; parts?: Parts }
/** An evaluated patch with at least one LLM proposal behind it. */
export interface Round extends Figures {
  sig: string; chain: string[]; changes: DraftChange[]; ops: DraftOp[]; auto: boolean
  evaluation?: Evaluated
  /** The key of what its figures were measured with: they are only shown while it is still the one in use. */
  with?: string | null
  /** The criteria of the automatic iteration, already written out. */
  criteria?: { text: string; ok: boolean }[]
}
export const EMPTY: Draft = { changes: [], ops: [], chain: [], library: {}, rounds: [] }

/** The examples that say how they did: how many, and how many of them right. */
export function tally(r: Result): Summary['examples'] {
  const marks = r.examples?.filter(x => x.ok !== undefined)
  return marks?.length ? { ok: marks.filter(x => x.ok).length, total: marks.length } : undefined
}
/** The ids of the examples that one result gets right and the other wrong. */
export function compare(now: Result, ref: Result) {
  const before = new Map(ref.examples?.map(x => [x.id, x.ok]))
  const turned = (ok: boolean) => (now.examples ?? []).filter(x => x.ok === ok && before.get(x.id) === !ok).map(x => x.id)
  return { fixed: turned(true), broken: turned(false) }
}
export function figuresOf(val: Result, ref: Result | undefined): Figures {
  const examples = tally(val)
  if (!examples || !ref || !tally(ref)) return { metrics: val.metrics, examples }
  const { fixed, broken } = compare(val, ref)
  return { metrics: val.metrics, examples, fixed: fixed.length, broken: broken.length }
}

/** Stored drafts may count hits as `correct` out of `total`, in a round and in each half of its `parts`. */
function readRound({ correct, total, parts, ...r }: Round & { correct?: number; total?: number }): Round {
  const half = (h: Summary & { correct?: number; total?: number }): Summary =>
    h.correct === undefined ? h : { metrics: {}, examples: { ok: h.correct, total: h.total! } }
  return { ...r, ops: r.ops ?? [], ...(correct === undefined ? {} : { examples: { ok: correct, total: total! } }),
    ...(parts && { parts: { explore: half(parts.explore), confirm: half(parts.confirm) } }) }
}
/** Reads the stored drafts. Those from before rounds have no `chain`, and those from before operations no `ops`. */
export function readDrafts(text: string | null): Record<string, Draft> {
  try {
    const all = JSON.parse(text ?? '{}', revive) as Record<string, Partial<Draft> & { proposals?: Proposal[] }>
    return Object.fromEntries(Object.entries(all).map(([k, { proposals, ...d }]) => {
      const old = (proposals ?? []).filter(p => p.id)
      const draft: Draft = { ...EMPTY, chain: old.map(p => p.id), library: Object.fromEntries(old.map(p => [p.id, p])), ...d }
      return [k, { ...draft, rounds: draft.rounds.map(readRound) }]
    }))
  } catch { return {} }
}
/** Evaluations live in the backend's memory, so they are not stored. */
export const writeDrafts = (ds: Record<string, Draft>) => JSON.stringify(Object.fromEntries(Object.entries(ds)
  .filter(([, d]) => items(d).length || d.rounds.length)
  .map(([k, d]) => [k, { ...d, evaluation: undefined, rounds: d.rounds.map(r => ({ ...r, evaluation: undefined })) }])), spell)

export const key = (c: { param: string; index: number[] }) => `${c.param}[${c.index.join(',')}]`
/** Everything a patch lists, each with its box. */
export const items = (d: { changes: DraftChange[]; ops: DraftOp[] }) => [...d.ops, ...d.changes]
export const opKey = (o: Op) => JSON.stringify([o.param, o.rows, o.cols, o.op, o.op === 'matrix' ? o.ref : o.value, ...o.rest ? [o.rest] : []])

/** The ranges of an operation, one per dimension. */
const spansOf = (o: Pick<Op, 'rows' | 'cols' | 'rest'>) => [o.rows, ...o.cols ? [o.cols] : [], ...o.rest ?? []]
export const covers = (o: Op, param: string, index: number[]) => o.param === param && spansOf(o).every(([a, b], d) => index[d] >= a && index[d] < b)
export const opSize = (o: Pick<Op, 'rows' | 'cols' | 'rest'>) => spansOf(o).reduce((n, [a, b]) => n * (b - a), 1)

/** The matrix that decides the values of a parameter: the last one ticked. The operations before it do not matter. */
export const matrixOf = (ops: DraftOp[], param: string) => {
  const o = ops.filter(o => o.on && o.op === 'matrix' && o.param === param).at(-1)
  return o?.op === 'matrix' ? o.ref : null
}

/** What the ticked operations make of a weight that had the value `from`. Undefined while the value of a matrix is not here yet. */
export function valueAt(ops: DraftOp[], param: string, index: number[], from: number) {
  let v: number | undefined = from
  for (const o of ops) if (o.on && covers(o, param, index)) {
    if (o.op === 'matrix') { v = matrixValue(o.ref, index[0], index[1], index.slice(2)); continue }
    // A list runs along the only side of the range with more than one weight.
    const k = spansOf(o).reduce((sum, [a], d) => sum + index[d] - a, 0)
    const x = Array.isArray(o.value) ? o.value[k] : o.value
    v = o.op === 'set' ? x : v === undefined ? v : o.op === 'mul' ? v * x : v + x
  }
  return v
}

/** What tells one evaluated patch from another. A discarded weight counts when an operation would touch it. */
export function signature(d: { changes: DraftChange[]; ops: DraftOp[] }) {
  const ops = d.ops.filter(o => o.on)
  const held = d.changes.filter(c => !c.on && ops.some(o => covers(o, c.param, c.index))).map(c => `-${key(c)}`)
  return [...d.changes.filter(c => c.on).map(c => `${key(c)}=${c.after}`).sort(), ...ops.map(opKey), ...held.sort()].join(';')
}

export const fmt = (n: number, d = 3) => Number.isFinite(n) ? decimal(n.toFixed(d).replace('-', '−')) : Number.isNaN(n) ? 'NaN' : n > 0 ? '∞' : '−∞'
/** Whether two weights hold different values. NaN, unequal to itself, is the same as NaN. */
export const differs = (a: number, b: number) => a !== b && !(Number.isNaN(a) && Number.isNaN(b))
export const signed = (n: number, d = 0) => (n > 0 ? '+' : '') + fmt(n, d)
/** The Catalan «de», with an apostrophe when needed: d'Original, de Versió 1. */
export const de = (name: string) => /^h?[aeiouàèéíòóú]/i.test(name) ? `d'${name}` : `de ${name}`
export const plural = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`

export function parseNumber(s: string): number | null {
  const text = s.trim().replace('−', '-').replace(',', '.')
  const n = Number(text)
  return text !== '' && Number.isFinite(n) && Math.abs(n) <= 100 ? n : null
}

export const layerOf = (m: Model, param: string) => m.structure.layers.find(l => l.params.some(p => p.name === param))!
export const paramOf = (m: Model, param: string) => layerOf(m, param).params.find(p => p.name === param)!
export const paramIn = (l: Layer, role: string) => l.params.find(p => p.role === role)
/** The weights of a Linear layer, which join inputs and neurons: only then can it be drawn. */
export const matrixWeight = (l: Layer) => { const w = paramIn(l, 'weight'); return l.type === 'Linear' && w?.shape.length === 2 ? w : undefined }
/** The parameter that stands for its layer: the weights, if it has them. A layer may have none of its own. */
export const mainParam = (l: Layer): Param | undefined => paramIn(l, 'weight') ?? l.params[0]
export const paramTitle = (role: string) => role === 'weight' ? t('Weights', 'Pesos') : role === 'bias' ? t('Biases', 'Biaixos') : role
/** What one value of a vector is called. */
export const valueName = (role: string) => role === 'weight' ? t('weight', 'pes') : role === 'bias' ? t('bias', 'biaix') : role
export const changedIn = (l: Layer, changed: Changed) => l.params.reduce((sum, p) => sum + (changed.count.get(p.name) ?? 0), 0)

/** What the first two dimensions of a layer are called. Only a Linear layer, and a normalization with it, has neurons. */
export function words(l: Layer) {
  const column = { col: t('column', 'columna'), cols: t('columns', 'columnes') }
  if (l.type.startsWith('Conv')) return {
    row: t('output channel', 'canal de sortida'), rows: t('output channels', 'canals de sortida'), all: t('all output channels', 'tots els canals de sortida'),
    a: t('an output channel', 'un canal de sortida'), one: t('One output channel', 'Un canal de sortida'), col: t('input channel', "canal d'entrada"), cols: t('input channels', "canals d'entrada"),
  }
  if (l.type === 'Embedding') return {
    row: t('entry', 'entrada del vocabulari'), rows: t('entries', 'entrades del vocabulari'), all: t('all entries', 'totes les entrades del vocabulari'),
    a: t('an entry', 'una entrada del vocabulari'), one: t('One entry', 'Una entrada del vocabulari'), ...column,
  }
  if (l.type === 'Other') return { row: t('row', 'fila'), rows: t('rows', 'files'), all: t('all rows', 'totes les files'), a: t('a row', 'una fila'), one: t('One row', 'Una fila'), ...column }
  return {
    row: t('neuron', 'neurona'), rows: t('neurons', 'neurones'), all: t('all neurons', 'totes les neurones'), a: t('a neuron', 'una neurona'),
    one: t('One neuron', 'Una neurona'), col: t('input', 'entrada'), cols: t('inputs', 'entrades'),
  }
}
export const capital = (s: string) => s[0].toUpperCase() + s.slice(1)

/** What the dimension `d`, the third or a later one, is called. */
export const dimName = (l: Layer, p: Param, d: number) => l.type === 'Conv2d' && p.role === 'weight' && p.shape.length === 4
  ? d === 2 ? t('Kernel row', 'Fila del nucli') : t('Kernel column', 'Columna del nucli') : t(`Dimension ${d + 1}`, `Dimensió ${d + 1}`)
/** Positions `from` + 1 to `to` of one of those dimensions, in words. */
function dimRange(l: Layer, p: Param, d: number, [from, to]: number[]) {
  const span = to - from === 1 ? `${from + 1}` : `${from + 1}–${to}`
  if (l.type !== 'Conv2d' || p.role !== 'weight' || p.shape.length !== 4) return `${t('dimension', 'dimensió')} ${d + 1}: ${span}`
  const side = d === 2 ? to - from === 1 ? t('row', 'fila') : t('rows', 'files') : to - from === 1 ? t('column', 'columna') : t('columns', 'columnes')
  return t(`kernel ${side} ${span}`, `${side} ${span} del nucli`)
}
/** The slice of a tensor shown, in words. Empty for a vector or a matrix. */
export const sliceName = (l: Layer, p: Param, at: number[]) => at.map((i, k) => dimRange(l, p, k + 2, [i, i + 1])).join(', ')

/** The size of a layer: what goes in and out, or the shapes of its tensors if that is not known. */
export const sizeOf = (l: Layer, number: (n: number) => string = String) => l.inputs === null || l.outputs === null
  ? l.params.map(p => p.shape.map(number).join(' × ')).join(', ') : `${number(l.inputs)} → ${number(l.outputs)}`
/** The activation of a layer, saying so if it is a guess. Empty if the layer has none. */
export const activationOf = (l: Layer) => l.activation && `${l.activation}${l.source === 'assumed' ? ` ${t('(assumed)', '(suposada)')}` : ''}`
export const assumedNote = () => t('Assumed: the file of weights does not say which activation follows this layer.',
  "Suposada: el fitxer de pesos no diu quina activació hi ha després d'aquesta capa.")

export function inputName(m: Model, l: Layer, j: number) {
  // The inputs of a Linear layer are the neurons of the one before.
  if (l.type !== 'Linear') return `${words(l).col} ${j + 1}`
  return (l === m.structure.layers[0] && m.structure.inputs[j]) || t(`neuron ${j + 1}`, `neurona ${j + 1}`)
}
export function label(m: Model, c: { param: string; index: number[] }) {
  const l = layerOf(m, c.param), p = paramOf(m, c.param), w = words(l)
  const [i, j] = c.index
  const where = p.shape[0] === 1 ? l.name : `${l.name}, ${w.row} ${i + 1}`
  const from = () => inputName(m, l, j)
  const what = p.shape.length < 2 ? valueName(p.role)
    : p.role !== 'weight' ? `${p.role}, ${t('column', 'columna')} ${j + 1}`
      : l.type === 'Linear' ? t(`weight from ${from()}`, `pes de ${l === m.structure.layers[0] ? '' : 'la '}${from()}`) : `${valueName(p.role)}, ${from()}`
  return { where, what: [what, sliceName(l, p, c.index.slice(2))].filter(Boolean).join(', ') }
}

/** The steps from the original to a version, with it. Those from before the trace follow the versions they come from. */
export function traceOf(versions: Version[], id: string): TraceStep[] {
  const v = versions.find(x => x.id === id)
  return !v?.parent ? [] : [...v.trace ?? traceOf(versions, v.parent), v]
}
/** The version another one comes from. It may have been deleted. */
export function parentOf(versions: Version[], v: Version) {
  const there = versions.find(p => p.id === v.parent)
  return { there, name: there?.name ?? `${v.trace?.at(-1)?.name ?? v.parent} ${t('(deleted)', '(esborrada)')}` }
}

/** Values that differ from the original in a version, with the original value. */
function overrides(versions: Version[], id: string) {
  const out = new Map<string, { param: string; original: number; value: number }>()
  for (const c of traceOf(versions, id).flatMap(s => s.changes)) {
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
    if (differs(x?.value ?? o.original, y?.value ?? o.original)) out.set(k, o.param)
  }
  return out
}

/** The changes a view has to mark: how many in each parameter and, when they come from `/diff`, in each zone. */
export interface Changed {
  count: Map<string, number>
  zones: Record<string, number[][]> | null
  keys: Map<string, string>
  has: (param: string, index: number[]) => boolean
}

/** Without operations, the changes are counted here, one by one. */
export function counted(keys: Map<string, string>): Changed {
  const count = new Map<string, number>()
  for (const p of keys.values()) count.set(p, (count.get(p) ?? 0) + 1)
  return { count, zones: null, keys, has: (param, index) => keys.has(key({ param, index })) }
}

/** Whether anything changes in the zone of a weight. The zones split each side as evenly as the maps do. */
function inZones(zones: number[][], o: Op, [i, j = 0]: number[]) {
  const at = (x: number, k: number, n: number) => Math.floor(((x + 1) * k - 1) / n)
  return zones[at(i, zones.length, o.rows[1])][at(j, zones[0].length, o.cols?.[1] ?? 1)] > 0
}

/** With operations, the backend counts them (`/diff`). Which single weights to mark follows from their ranges. */
export function fromDiff(diff: Record<string, { count: number; zones: number[][] }>, keys: Map<string, string>, ops: Op[]): Changed {
  return {
    count: new Map(Object.entries(diff).map(([p, d]) => [p, d.count])), keys,
    zones: Object.fromEntries(Object.entries(diff).map(([p, d]) => [p, d.zones])),
    has: (param, index) => param in diff && (keys.has(key({ param, index })) || ops.some(o => covers(o, param, index)
      // A matrix covers every weight but may change few of them: the zones tell, one by one if it is small.
      && (o.op !== 'matrix' || inZones(diff[param].zones, o, index)))),
  }
}

/** The operations of one version's chain that the other's does not share. */
export function chainOps(versions: Version[], a: string, b: string) {
  const A = traceOf(versions, a).reverse(), B = traceOf(versions, b).reverse()
  const apart = (x: TraceStep[], y: TraceStep[]) => x.filter(v => !y.some(w => w.id === v.id))
  return [...apart(A, B), ...apart(B, A)].flatMap(v => v.ops ?? [])
}

/** A change by hand to a block: it goes after the rest, and the changes it covers follow it. */
export function addOp(d: Draft, op: DraftOp): Draft {
  const changes = d.changes.flatMap(c => {
    if (!covers(op, c.param, c.index)) return [c]
    // The newest decision wins: a discarded change stops mattering, and a set value needs no other.
    if (!c.on || op.op === 'set' || op.op === 'matrix') return []
    const after = valueAt([op], c.param, c.index, c.after)!
    return [{ ...c, after, author: 'manual' as const, proposed: c.author === 'llm' ? c.after : c.proposed }]
  })
  return { ...d, changes, ops: [...d.ops, op] }
}

/** A new proposal replaces the LLM's previous one but keeps hand-made and unticked changes. */
export function mergeProposal(d: Draft, p: Proposal & { changes: Change[]; ops: Op[] }): Draft {
  const { changes, ops, ...proposal } = p
  const manual = new Map(d.changes.filter(c => c.author === 'manual').map(c => [key(c), c]))
  const off = new Set(d.changes.filter(c => !c.on).map(key))
  const offOps = new Set(d.ops.filter(o => !o.on).map(opKey))
  const byHand = d.ops.filter(o => o.author === 'manual')
  const fresh = changes.filter(c => !manual.has(key(c)) && !byHand.some(o => o.on && covers(o, c.param, c.index)))
    .map(c => ({ ...c, author: 'llm' as const, proposed: null, on: !off.has(key(c)) }))
  const newOps = ops.map(o => ({ ...o, author: 'llm' as const, on: !offOps.has(opKey(o)) }))
  const kept = [...manual.values()].map(c => {
    const hit = changes.find(x => key(x) === key(c))
    return hit ? { ...c, proposed: hit.after, reason: hit.reason } : c
  })
  // A discarded weight stays listed while a new operation would touch it.
  const proposed = new Set(changes.map(key))
  const held = d.changes.filter(c => !c.on && c.author === 'llm' && !proposed.has(key(c)) && newOps.some(o => o.on && covers(o, c.param, c.index)))
  return { ...d, changes: [...fresh, ...held, ...kept], ops: [...newOps, ...byHand], chain: [...d.chain, proposal.id], library: { ...d.library, [proposal.id]: proposal } }
}

export function editByHand(d: Draft, c: { param: string; index: number[]; before: number }, after: number): Draft {
  const old = d.changes.find(x => key(x) === key(c))
  // What the weight would be without a change of its own.
  const without = valueAt(d.ops, c.param, c.index, c.before)
  if (old ? old.after === after : without === after) return d
  const rest = d.changes.filter(x => key(x) !== key(c))
  if (after === without) return { ...d, changes: rest }
  const next: DraftChange = {
    ...c, after, on: true, author: 'manual', reason: old?.reason ?? '',
    proposed: old ? (old.author === 'llm' ? old.after : old.proposed) : null,
  }
  return { ...d, changes: old ? d.changes.map(x => x === old ? next : x) : [...d.changes, next] }
}

/** Adds a round. If the same patch was already there, only its evaluation is refreshed. */
export function addRound(d: Draft, r: Round): Draft {
  if (!r.chain.length) return d
  const i = d.rounds.findIndex(x => x.sig === r.sig)
  return { ...d, rounds: i < 0 ? [...d.rounds, r] : d.rounds.map((x, j) => j === i ? { ...x, evaluation: r.evaluation } : x) }
}
export function makeRound(changes: DraftChange[], ops: DraftOp[], chain: string[], id: string, val: Result | null, figures: Figures, auto: boolean): Round {
  const sig = signature({ changes, ops })
  return { sig, chain, changes, ops, auto, ...figures, evaluation: { id, sig, val, parts: figures.parts } }
}

/** Takes in the new rounds of an automatic iteration without touching the patch on screen. */
export function addRun(d: Draft, run: Run, news: AutoRound[], figures: (val: Result) => Figures): Draft {
  let out = d, chain = [...run.chain, ...run.rounds.filter(r => r.n < (news[0]?.n ?? 0)).map(r => r.proposal.id)]
  for (const r of news) {
    chain = [...chain, r.proposal.id]
    out = { ...out, library: { ...out.library, [r.proposal.id]: r.proposal } }
    if (r.val && r.evaluation) out = addRound(out, {
      // With operations, the discarded weights travel with the round: without them it would not be the same patch.
      ...makeRound([...r.changes.map(c => ({ ...c, on: true })), ...(r.ops.length ? (run.excluded ?? []).map(c => ({ ...c, on: false })) : [])],
        r.ops.map(o => ({ ...o, on: true })), chain, r.evaluation, r.val, { ...figures(r.val), parts: r.parts }, true),
      criteria: run.criteria.map((c, i) => ({ text: `${c.label}: ${amount(c, r.scores![i].value)}`, ok: r.scores![i].ok })),
      ...(r.val.measured_with && { with: keyOf(r.val) }),
    })
  }
  return out
}
/** After the evaluation or the network changed: the patches stay, and what was measured with the earlier one goes. */
export function unmeasure(d: Draft, key: string | null): Draft {
  const rounds = d.rounds.map(r => r.with === undefined || r.with === key ? r
    : { sig: r.sig, chain: r.chain, changes: r.changes, ops: r.ops, auto: r.auto })
  return { ...d, evaluation: undefined, rounds: rounds.map(r => ({ ...r, evaluation: undefined })) }
}
/** The key of what a result was measured with. Empty for one that does not say it. */
export const keyOf = (r?: Result) => r?.measured_with ? `${r.measured_with.network}-${r.measured_with.evaluation}` : ''

export const recover = (d: Draft, r: Round): Draft => ({ ...d, changes: r.changes, ops: r.ops, chain: r.chain, evaluation: r.evaluation })

const number = (x: number) => decimal(String(Number(x.toFixed(5))).replace('-', '−'))

/** The operation written as a statement, as the LLM writes it. */
export function statement(m: Model, o: Op) {
  const { shape } = paramOf(m, o.param)
  if (o.op === 'matrix') return `${o.param} (${spansOf(o).map(x => x[1]).join(' × ')})`
  const span = ([a, b]: number[], n: number) => a === 0 && b === n && n > 1 ? ':' : b - a === 1 ? `${a}` : `${a}:${b}`
  const index = spansOf(o).map((x, d) => span(x, shape[d])).join(', ')
  const value = Array.isArray(o.value) ? `[${o.value.join(', ')}]` : String(o.value)
  return `${o.param}[${index}] ${{ set: '=', mul: '*=', add: '+=' }[o.op]} ${value}`
}

/** The same in words: where it applies and what it does. */
export function opLabel(m: Model, o: Op) {
  const l = layerOf(m, o.param), p = paramOf(m, o.param), { role, shape } = p, w = words(l)
  const span = ([a, b]: number[]) => b - a === 1 ? `${a + 1}` : `${a + 1}–${b}`
  if (o.op === 'matrix') {
    const where = `${l.name}, ${role === 'bias' ? t('all biases', 'tots els biaixos') : role === 'weight' ? t('all weights', 'tots els pesos') : role}`
    return { where, action: t('new values', 'valors nous'), text: `${where}: ${t('new values', 'valors nous')}` }
  }
  const whole = o.rows[0] === 0 && o.rows[1] === shape[0]
  let where = l.name
  if (shape[0] > 1) where += `, ${whole ? w.all : `${o.rows[1] - o.rows[0] === 1 ? w.row : w.rows} ${span(o.rows)}`}`
  // A matrix of weights goes without saying; any other parameter is named.
  if (role !== 'weight' || !o.cols) where += `, ${valueName(role)}`
  if (o.cols && (o.cols[0] !== 0 || o.cols[1] !== shape[1])) {
    const one = o.cols[1] - o.cols[0] === 1
    where += `, ${role !== 'weight' ? one ? t('column', 'columna') : t('columns', 'columnes') : one ? w.col : w.cols} ${span(o.cols)}`
  }
  o.rest?.forEach((x, k) => { if (x[0] !== 0 || x[1] !== shape[k + 2]) where += `, ${dimRange(l, p, k + 2, x)}` })
  const what = Array.isArray(o.value) ? `[${o.value.map(number).join(t(', ', '; '))}]` : number(o.value)
  const action = o.op === 'set' ? `= ${what}` : o.op === 'mul' ? `× ${what}`
    : !Array.isArray(o.value) && o.value < 0 ? `− ${number(-o.value)}` : `+ ${what}`
  return { where, action, text: `${where}: ${action}` }
}

/** A figure of a metric, with the decimals that `of` needs: a small one keeps three significant digits. A difference takes
    those of the figures it comes from, unless it would read as zero. */
export function digits(m: Metric, v: number, of = v) {
  const unit = say(m.unit)
  const places = (x: number) => m.integer ? 0 : unit === '%' ? 1 : x && Math.abs(x) < 0.01 ? Math.min(20, 2 - Math.floor(Math.log10(Math.abs(x)))) : Math.abs(x) < 100 ? 4 : 1
  return fmt(v, places(v && !Number(v.toFixed(places(of))) ? v : of))
}
export const reading = (m: Metric, v: number) => `${digits(m, v)} ${say(m.unit)}`.trim()
/** A value with the unit and decimals its metric needs. */
export const amount = (m: Metric, v: number) => {
  const unit = say(m.unit)
  return `${m.integer ? v : digits(m, v)} ${v === 1 && (unit === 'punts' || unit === 'points') ? unit.slice(0, -1) : unit}`.trim()
}
/** A target a little better than the present figure, to start a criterion with. Null if it cannot be better. */
export function aim(m: Metric, now: number) {
  const up = m.better === 'max', bound = up ? m.max : m.min
  if (bound !== null && (up ? now >= bound : now <= bound)) return null
  // A tenth of what is left up to the limit, or a twentieth of the figure where there is no limit or it is zero.
  const step = bound !== null && (up || bound !== 0) ? Math.abs(bound - now) / 10 : Math.abs(now) / 20 || 0.01
  const value = up ? now + step : now - step
  if (m.integer) return up ? Math.ceil(value) : Math.floor(value)
  const beats = (x: number) => up ? x > now : x < now
  const rounded = say(m.unit) === '%' ? [Number(value.toFixed(1))] : []
  return [...rounded, ...[3, 4, 6, 9].map(p => Number(value.toPrecision(p))), value].find(beats)!
}
export const sign = (m: Metric) => m.better === 'max' ? '≥' : '≤'
export const usd = (n: number) => { const v = fmt(n, n < 0.1 ? 4 : 2); return t(`$${v}`, `${v} $`) }
export const clock = (s: number) => s < 60 ? `${Math.floor(s)} s` : `${Math.floor(s / 60)} min ${Math.floor(s % 60)} s`

/** The matrices that a draft or a round refers to. */
export const refsOf = (d: { ops: DraftOp[] }) => d.ops.flatMap(o => o.op === 'matrix' && o.ref ? o.ref : [])
