import type { ArchLayer, ArchProposal, AutoRound, BaseArch, Model, Objective, Proposal, Recipe, Run, Size, Trained, Verdict } from './api'
import { grouped, quoted, t } from './i18n'
import { amount, fmt, plural } from './model'

export interface ArchDraft {
  proposal: { layers: ArchLayer[]; params: number; edits: number } | null
  /** The architecture the proposal comes from, to show what changed. */
  from: ArchLayer[]
  /** What it is compared with. */
  against: BaseArch
  objective: Objective; base: BaseArch | null
  chain: string[]; library: Record<string, Proposal>; rounds: ArchRound[]
  /** Results live in the backend's memory, so they are not stored. */
  trained?: Trained; reference?: Trained
}
export interface ArchRound {
  key: string; recipe: string; ref: string; from: ArchLayer[]; against: BaseArch; objective: Objective; base: BaseArch | null
  layers: ArchLayer[]; params: number; edits: number; low: number; high: number; total: number; loss: number; verdict: Verdict | null
  chain: string[]; auto: boolean; criteria?: { text: string; ok: boolean }[]; trained?: Trained; reference?: Trained
}
export const emptyArch = (m: Model): ArchDraft => ({
  proposal: null, from: m.layers, against: { label: m.name, layers: m.layers }, objective: 'improve', base: null, chain: [], library: {}, rounds: [],
})
export function readArchDrafts(text: string | null): Record<string, ArchDraft> {
  try { return JSON.parse(text ?? '{}') } catch { return {} }
}
const light = <T extends { trained?: Trained; reference?: Trained }>(x: T): T => ({ ...x, trained: undefined, reference: undefined })
export const writeArchDrafts = (ds: Record<string, ArchDraft>) => JSON.stringify(Object.fromEntries(Object.entries(ds)
  .filter(([, d]) => d.proposal || d.rounds.length).map(([k, d]) => [k, light({ ...d, rounds: d.rounds.map(light) })])))

/** The form, as typed. */
export interface ArchSettings {
  objective: Objective; source: string; hand: { units: string; activation: string }[]; edits: string
  layers: string; units: string; params: string
  seeds: string; steps: string; watch: Recipe['watch']; patience: string; delta: string; held: string
}
export const START: ArchSettings = {
  objective: 'improve', source: '', hand: [{ units: '8', activation: 'tanh' }], edits: '2', layers: '8', units: '256', params: '4000',
  seeds: '5', steps: '3000', watch: 'loss', patience: '500', delta: '0.0001', held: '80',
}
/** Special value of `source`. The others are model names. */
export const HAND = '/a-ma'
const STORE = 'weightspace-arch-settings'
export function readSettings(): ArchSettings {
  try { return { ...START, ...JSON.parse(localStorage.getItem(STORE) ?? '{}') } } catch { return START }
}
export const writeSettings = (s: ArchSettings) => { try { localStorage.setItem(STORE, JSON.stringify(s)) } catch { /* no storage */ } }

/** An integer typed with or without thousands separators. */
export const whole = (s: string) => {
  const text = s.trim(), separated = /^\d{1,3}([.,]\d{3})+$/.test(text), n = Number(separated ? text.replace(/[.,]/g, '') : text)
  return (separated || /^\d+$/.test(text)) && Number.isInteger(n) ? n : null
}
export const FREE: Size = { layers: null, units: null, params: null }
export interface Parsed { size: Size; recipe: Recipe; edits: number; hand: ArchLayer[] | null }

/** Reads the form. Returns the error message if something does not add up. */
export function parseSettings(s: ArchSettings): Parsed | string {
  const int = (text: string, name: string, min: number, max: number, empty = false): number | null | string => {
    if (empty && !text.trim()) return null
    const n = whole(text)
    return n === null || n < min || n > max
      ? t(`${quoted(name)}: enter an integer between ${min} and ${grouped(max)}${empty ? ', or leave it empty' : ''}.`,
        `${quoted(name)}: escriu un enter entre ${min} i ${grouped(max)}${empty ? ', o deixa-ho buit' : ''}.`) : n
  }
  const got = {
    layers: int(s.layers, t('Hidden layers', 'Capes ocultes'), 0, 1000, true), units: int(s.units, t('Units per layer', 'Neurones per capa'), 1, 1e6, true),
    params: int(s.params, t('Parameters', 'Paràmetres'), 1, 1e6, true), seeds: int(s.seeds, t('Seeds', 'Llavors'), 1, 20),
    steps: int(s.steps, t('Max steps', 'Passos màxims'), 1, 100000),
    patience: int(s.patience, t('Steps without improvement', 'Passos sense millorar'), 1, 100000, true),
    held: s.patience.trim() ? int(s.held, t('Held-out points', 'Punts separats'), 20, 200) : 80,
    edits: s.objective === 'improve' ? int(s.edits, t('Edits per round', 'Canvis per ronda'), 1, 1000) : 2,
  }
  const bad = Object.values(got).find(v => typeof v === 'string')
  if (typeof bad === 'string') return bad
  const v = got as Record<keyof typeof got, number | null>
  const delta = Number(s.delta.trim().replace(',', '.'))
  if (s.patience.trim() && (!s.delta.trim() || !(delta >= 0 && delta <= 1000)))
    return t('“Minimum improvement”: enter a value between 0 and 1,000.', '«Millora mínima»: escriu un valor entre 0 i 1.000.')
  let hand: ArchLayer[] | null = null
  if (s.objective === 'new' && s.source === HAND) {
    hand = []
    for (const [i, x] of s.hand.entries()) {
      const n = whole(x.units)
      if (!n) return t(`Base, layer ${i + 1}: enter how many units it has.`, `Base, capa ${i + 1}: escriu quantes neurones té.`)
      if (!x.activation.trim()) return t(`Base, layer ${i + 1}: enter the activation.`, `Base, capa ${i + 1}: escriu l'activació.`)
      hand.push({ units: n, activation: x.activation.trim() })
    }
  }
  return {
    size: { layers: v.layers, units: v.units, params: v.params }, edits: v.edits!, hand,
    recipe: { seeds: v.seeds!, steps: v.steps!, watch: s.watch, patience: v.patience, delta: s.patience.trim() ? delta : 0.0001, held: v.held! },
  }
}

export const sigOf = (ls: ArchLayer[]) => ls.map(l => `${l.units}:${l.activation.replace(/\s/g, '')}`).join(';')
export const recipeKey = (r: Recipe) => [r.seeds, r.steps, r.patience === null ? '' : [r.watch, r.patience, r.delta, r.held]].join()
export const shape = (ls: ArchLayer[]) => [2, ...ls.map(l => l.units), 1].join('-')
export const layerText = (l: ArchLayer) => `${t(plural(l.units, 'unit', 'units'), plural(l.units, 'neurona', 'neurones'))}, ${l.activation}`
export const range = (t: { low: number; high: number }) => t.low === t.high ? String(t.low) : `${t.low}–${t.high}`
export const lossText = (n: number | undefined) => n === undefined ? '…' : fmt(n, 4)

export interface Row { before: ArchLayer | null; after: ArchLayer | null; text: string; same?: boolean }
/** Pairs the layers before and after with the fewest edits. */
export function align(a: ArchLayer[], b: ArchLayer[]): Row[] {
  const act = (x: ArchLayer) => x.activation.replace(/\s/g, '')
  const cost = (x: ArchLayer, y: ArchLayer) => Number(x.units !== y.units) + Number(act(x) !== act(y))
  const d = Array.from({ length: a.length + 1 }, (_, i) => Array.from({ length: b.length + 1 }, (_, j) => i ? j ? 0 : i : j))
  for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++)
    d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost(a[i - 1], b[j - 1]))
  const out: Row[] = []
  for (let i = a.length, j = b.length; i || j;) {
    if (i && j && d[i][j] === d[i - 1][j - 1] + cost(a[i - 1], b[j - 1])) {
      const x = a[--i], y = b[--j], w = x.units !== y.units, f = act(x) !== act(y)
      out.unshift({ before: x, after: y, same: !w && !f, text: w && f ? t('Units and activation change', "Canvien les neurones i l'activació")
        : w ? t('Units change', 'Canvien les neurones') : f ? t('Activation changes', "Canvia l'activació") : t('Same', 'Igual') })
    } else if (i && d[i][j] === d[i - 1][j] + 1) out.unshift({ before: a[--i], after: null, text: t('Removed', 'Treta') })
    else out.unshift({ before: null, after: b[--j], text: t('New', 'Nova') })
  }
  return out
}

export function verdictText(trained: Trained, ref: Trained): string {
  const v = trained.verdict, less = ref.params - trained.params
  const size = less === 0 ? t('Both have the same number of parameters.', 'Totes dues tenen els mateixos paràmetres.')
    : t(`The proposal has ${plural(Math.abs(less), 'parameter', 'parameters')} ${less > 0 ? 'fewer' : 'more'}.`,
      `La proposta té ${plural(Math.abs(less), 'paràmetre', 'paràmetres')} ${less > 0 ? 'menys' : 'més'}.`)
  if (!v || v.kind === null) return `${t('With a single seed there is no margin to compare.', 'Amb una sola llavor no hi ha marge per comparar.')} ${size}`
  if (v.kind === 'tie') return `${t('Tie: the difference may be chance.', 'Empat: la diferència pot ser atzar.')} ${size}`
  return `${v.kind === 'better' ? t('Better than the reference.', 'Millor que la referència.') : t('Worse than the reference.', 'Pitjor que la referència.')} ${size}`
}
export const verdictName = (kind: 'better' | 'worse' | 'tie') =>
  ({ better: t('Better', 'Millor'), worse: t('Worse', 'Pitjor'), tie: t('Tie', 'Empat') })[kind]

export function makeArchRound(d: Pick<ArchDraft, 'from' | 'against' | 'objective' | 'base'>, trained: Trained, reference: Trained, edits: number, chain: string[], auto: boolean): ArchRound {
  const recipe = recipeKey(trained.recipe), ref = sigOf(reference.layers)
  return {
    key: [sigOf(trained.layers), recipe, ref].join('|'), recipe, ref, from: d.from, against: d.against, objective: d.objective, base: d.base,
    layers: trained.layers, params: trained.params, edits, low: trained.low, high: trained.high, total: trained.val.total, loss: trained.loss,
    verdict: trained.verdict, chain, auto, trained, reference,
  }
}
/** Adds a round. If it was already there, only its result is refreshed. */
export function addArchRound(d: ArchDraft, r: ArchRound): ArchDraft {
  const i = d.rounds.findIndex(x => x.key === r.key)
  return { ...d, rounds: i < 0 ? [...d.rounds, r] : d.rounds.map((x, j) => j === i ? { ...x, trained: r.trained, reference: r.reference } : x) }
}
export const recoverArch = (d: ArchDraft, r: ArchRound): ArchDraft => ({
  ...d, proposal: { layers: r.layers, params: r.params, edits: r.edits }, from: r.from, against: r.against, objective: r.objective, base: r.base,
  chain: r.chain, trained: r.trained, reference: r.reference,
})
/** Takes in the new rounds of an automatic iteration without touching the proposal on screen. */
export function addArchRun(d: ArchDraft, run: Run, news: AutoRound[], m: Model): ArchDraft {
  const reference = run.reference!, base = run.base_arch ?? null
  const against = base ?? { label: m.name, layers: m.layers }
  let out = d, chain = [...run.chain, ...run.rounds.filter(r => r.n < (news[0]?.n ?? 0)).map(r => r.proposal.id)]
  for (const r of news) {
    chain = [...chain, r.proposal.id]
    out = { ...out, library: { ...out.library, [r.proposal.id]: r.proposal } }
    if (r.trained) out = addArchRound(out, {
      ...makeArchRound({ from: against.layers, against, objective: run.objective!, base }, r.trained, reference, r.trained.edits, chain, true),
      criteria: run.criteria.map((c, i) => ({ text: `${c.label}: ${amount(c, r.scores![i].value)}`, ok: r.scores![i].ok })),
    })
  }
  return out
}
export const propose = (d: ArchDraft, p: ArchProposal, meta: Pick<ArchDraft, 'from' | 'against' | 'objective' | 'base'> & { reference: Trained }): ArchDraft => {
  const { layers, params, edits, ...record } = p
  return { ...d, ...meta, proposal: { layers, params, edits }, trained: undefined, chain: [...d.chain, p.id], library: { ...d.library, [p.id]: record } }
}
