import type { ArchLayer, ArchProposal, AutoRound, BaseArch, Model, Objective, Proposal, Recipe, Run, Size, Trained, Verdict } from './api'
import { amount, fmt, plural } from './model'

export interface ArchDraft {
  proposal: { layers: ArchLayer[]; params: number; edits: number } | null
  /** L'arquitectura d'on surt la proposta, per ensenyar què ha canviat. */
  from: ArchLayer[]
  /** Amb què es compara. */
  against: BaseArch
  objective: Objective; base: BaseArch | null
  chain: string[]; library: Record<string, Proposal>; rounds: ArchRound[]
  /** Els resultats viuen a la memòria del backend, o sigui que no es desen. */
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

/** El formulari, tal com s'escriu. */
export interface ArchSettings {
  objective: Objective; source: string; hand: { units: string; activation: string }[]; edits: string
  layers: string; units: string; params: string
  seeds: string; steps: string; watch: Recipe['watch']; patience: string; delta: string; held: string
}
export const START: ArchSettings = {
  objective: 'improve', source: '', hand: [{ units: '8', activation: 'tanh' }], edits: '2', layers: '8', units: '256', params: '4000',
  seeds: '5', steps: '3000', watch: 'loss', patience: '500', delta: '0,0001', held: '80',
}
/** Valors especials de `source`. Els altres són noms de model. */
export const HAND = '/a-ma'
const STORE = 'weightspace-arch-settings'
export function readSettings(): ArchSettings {
  try { return { ...START, ...JSON.parse(localStorage.getItem(STORE) ?? '{}') } } catch { return START }
}
export const writeSettings = (s: ArchSettings) => { try { localStorage.setItem(STORE, JSON.stringify(s)) } catch { /* sense emmagatzematge */ } }

/** Un enter escrit amb punts de milers o sense. */
export const whole = (s: string) => {
  const t = s.trim(), n = Number(/^\d{1,3}(\.\d{3})+$/.test(t) ? t.replaceAll('.', '') : t)
  return /^\d[\d.]*$/.test(t) && Number.isInteger(n) ? n : null
}
export const FREE: Size = { layers: null, units: null, params: null }
export interface Parsed { size: Size; recipe: Recipe; edits: number; hand: ArchLayer[] | null }

/** Llegeix el formulari. Retorna el missatge d'error si alguna cosa no quadra. */
export function parseSettings(s: ArchSettings): Parsed | string {
  const int = (text: string, name: string, min: number, max: number, empty = false): number | null | string => {
    if (empty && !text.trim()) return null
    const n = whole(text)
    return n === null || n < min || n > max ? `«${name}»: escriu un enter entre ${min} i ${max.toLocaleString('ca')}${empty ? ', o deixa-ho buit' : ''}.` : n
  }
  const got = {
    layers: int(s.layers, 'Capes ocultes', 0, 1000, true), units: int(s.units, 'Neurones per capa', 1, 1e6, true),
    params: int(s.params, 'Paràmetres', 1, 1e6, true), seeds: int(s.seeds, 'Llavors', 1, 20), steps: int(s.steps, 'Passos màxims', 1, 100000),
    patience: int(s.patience, 'Passos sense millorar', 1, 100000, true),
    held: s.patience.trim() ? int(s.held, 'Punts separats', 20, 200) : 80, edits: s.objective === 'improve' ? int(s.edits, 'Canvis per ronda', 1, 1000) : 2,
  }
  const bad = Object.values(got).find(v => typeof v === 'string')
  if (typeof bad === 'string') return bad
  const v = got as Record<keyof typeof got, number | null>
  const delta = Number(s.delta.trim().replace(',', '.'))
  if (s.patience.trim() && (!s.delta.trim() || !(delta >= 0 && delta <= 1000))) return '«Millora mínima»: escriu un valor entre 0 i 1.000.'
  let hand: ArchLayer[] | null = null
  if (s.objective === 'new' && s.source === HAND) {
    hand = []
    for (const [i, x] of s.hand.entries()) {
      const n = whole(x.units)
      if (!n) return `Base, capa ${i + 1}: escriu quantes neurones té.`
      if (!x.activation.trim()) return `Base, capa ${i + 1}: escriu l'activació.`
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
export const layerText = (l: ArchLayer) => `${plural(l.units, 'neurona', 'neurones')}, ${l.activation}`
export const range = (t: { low: number; high: number }) => t.low === t.high ? String(t.low) : `${t.low}–${t.high}`
export const lossText = (n: number | undefined) => n === undefined ? '…' : fmt(n, 4)

export interface Row { before: ArchLayer | null; after: ArchLayer | null; text: string }
/** Aparella les capes d'abans i de després amb el mínim de canvis. */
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
      out.unshift({ before: x, after: y, text: w && f ? 'Canvien les neurones i l\'activació' : w ? 'Canvien les neurones' : f ? "Canvia l'activació" : 'Igual' })
    } else if (i && d[i][j] === d[i - 1][j] + 1) out.unshift({ before: a[--i], after: null, text: 'Treta' })
    else out.unshift({ before: null, after: b[--j], text: 'Nova' })
  }
  return out
}

export function verdictText(t: Trained, ref: Trained): string {
  const v = t.verdict, less = ref.params - t.params
  const size = less === 0 ? 'Totes dues tenen els mateixos paràmetres.' : `La proposta té ${plural(Math.abs(less), 'paràmetre', 'paràmetres')} ${less > 0 ? 'menys' : 'més'}.`
  if (!v || v.kind === null) return `Amb una sola llavor no hi ha marge per comparar. ${size}`
  if (v.kind === 'tie') return `Empat: la diferència pot ser atzar. ${size}`
  return `${v.kind === 'better' ? 'Millor' : 'Pitjor'} que la referència. ${size}`
}
export const VERDICT = { better: 'Millor', worse: 'Pitjor', tie: 'Empat' } as const

export function makeArchRound(d: Pick<ArchDraft, 'from' | 'against' | 'objective' | 'base'>, t: Trained, reference: Trained, edits: number, chain: string[], auto: boolean): ArchRound {
  const recipe = recipeKey(t.recipe), ref = sigOf(reference.layers)
  return {
    key: [sigOf(t.layers), recipe, ref].join('|'), recipe, ref, from: d.from, against: d.against, objective: d.objective, base: d.base,
    layers: t.layers, params: t.params, edits, low: t.low, high: t.high, total: t.val.total, loss: t.loss, verdict: t.verdict, chain, auto, trained: t, reference,
  }
}
/** Afegeix una ronda. Si ja hi era, només en refresca el resultat. */
export function addArchRound(d: ArchDraft, r: ArchRound): ArchDraft {
  const i = d.rounds.findIndex(x => x.key === r.key)
  return { ...d, rounds: i < 0 ? [...d.rounds, r] : d.rounds.map((x, j) => j === i ? { ...x, trained: r.trained, reference: r.reference } : x) }
}
export const recoverArch = (d: ArchDraft, r: ArchRound): ArchDraft => ({
  ...d, proposal: { layers: r.layers, params: r.params, edits: r.edits }, from: r.from, against: r.against, objective: r.objective, base: r.base,
  chain: r.chain, trained: r.trained, reference: r.reference,
})
/** Incorpora les rondes noves d'una iteració automàtica, sense tocar la proposta que hi ha en pantalla. */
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
