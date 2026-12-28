import { lang, t } from './i18n'

export type Author = 'llm' | 'manual'
export interface Change {
  param: string; index: number[]; before: number; after: number
  author: Author; proposed: number | null; reason: string
}
export interface DraftChange extends Change { on: boolean }
/** A change by blocks: `rows` and `cols` leave out the end, and a bias has no `cols`. A tensor of more than two dimensions
    also has `rest`, one range per remaining dimension. */
export type Op = { param: string; rows: [number, number]; cols: [number, number] | null; rest?: [number, number][]; author: Author; reason: string } & (
  | { op: 'set' | 'mul' | 'add'; value: number | number[] }
  /** The whole parameter replaced by a stored matrix. `count`: the weights that change; `top`: the biggest change. */
  | { op: 'matrix'; value: null; ref: string; count?: number; top?: { index: number[]; before: number; after: number } })
export type DraftOp = Op & { on: boolean }
/** An example is told from the others by its `id`, its position in the split. */
export interface Example { id: number; ok?: boolean; output?: unknown }
/** A text of an evaluation: as it is, or in both languages. */
export type Said = string | { en: string; ca: string }
/** Data for one of the views of `views.tsx`. An unknown `kind` may come too: it is ignored. A null is a gap. */
export type View = { title?: Said } & (
  | { kind: 'table'; columns: Said[]; rows: (Said | number | null)[][] }
  | { kind: 'lines'; x?: number[] | null; series: { name: Said; y: (number | null)[] }[]; threshold?: number | null; x_label?: Said; y_label?: Said }
  | { kind: 'distribution'; edges: number[]; series: { name: Said; counts: number[] }[]; threshold?: number | null; x_label?: Said }
  | { kind: 'confusion'; labels: Said[]; counts: number[][] }
  /** The 2D MLP leaves `bounds` and `points` out: they are in `model.view.boundary`. */
  | { kind: 'boundary'; grid: number[][]; bounds?: [number, number, number, number]; points?: { x: [number, number][]; y: number[] } })
/** What each neuron of a layer gives on one validation example. `count`: how many examples there are. */
export interface NeuronValues { id: number; count: number; values: number[]; input: number[] | null; target: unknown; output: unknown }
/** What measuring some weights gives, for any network. */
export interface Result {
  split: Split; metrics: Record<string, number>; examples?: Example[]; views?: View[]
  part?: 'explore' | 'confirm'; measured_with?: Record<string, string>
}
/** The figures of a result, without the detail. */
export interface Summary { metrics: Record<string, number>; examples?: { ok: number; total: number } }
export type Split = 'val' | 'test'
export interface Proposal {
  id: string; provider: string; model: string; effort?: Effort | null; url: string; goal: string; summary: string; sent: string; created: string
  // Old proposals have nothing of what follows.
  mode?: 'weights' | 'architecture'; base?: string; model_sha256?: string; error?: string | null; results?: unknown[]
  /** Only rounds in which the LLM could query and try have them. */
  tools?: Budget; steps?: Step[]
  /** The literal reply. It only comes with saved versions and models. */
  reply?: string
  /** The protocol as it was when it was used. */
  protocol?: { id: string; name: string; sha256: string; files?: Record<string, string> }
  system?: string
}
export interface Budget { queries: number; trials: number; threshold: number }
export interface Step { n: number; tool: string; args: string; result: string; reply: string; left: { queries: number; trials: number } }
export type Parts = Record<'explore' | 'confirm', Summary>
export interface Version {
  id: string; name: string; parent: string | null; created: string | null; changes: Change[]
  provenance?: Proposal[]
  /** Empty for a model that is not measured. */
  evaluation: Partial<Record<Split, Result>>
  /** Results measured with an earlier evaluation or network, or outside the app. Never compared with those of another key. */
  others?: Other[]
  /** Only versions made with operations have them. */
  ops?: Op[]
  /** The steps before this one, from the original, so that it does not need the versions it comes from. Old ones and first ones lack it. */
  trace?: TraceStep[]
}
export interface Other {
  key: string; kind: 'current' | 'old' | 'outside'; name: string; created: string; metrics: Metric[]
  evaluation: Partial<Record<Split, Result>>
}
/** How much the output of a patch differs from that of the original, with generated inputs. It says nothing about quality. */
export interface OutputChange { relative: number; mean: number; max: number; inputs: number }
/** The evaluation of a model, whether it can be used and what it still needs. */
export interface Evaluating {
  id: string | null; name: string; kind: EvaluationKind; error: string | null; sizes: Record<Split, number> | null; key: string | null
  /** An endpoint outside this computer that has not been authorised for this model. */
  allow: { url: string; key_env: string | null; bytes: number } | null
}
export type EvaluationKind = 'builtin' | 'python' | 'endpoint'
export interface Running { kind: 'layers' | 'python' | 'unknown'; error: string | null; code: boolean }
export interface KnownFigure { metric: string; label: Said; value: number; split: Split; measured: number | null; ok: boolean | null }
export interface EvaluationSpec {
  name?: string; description?: string; task?: string; data?: string; targets?: string[]; seconds?: number; batch?: number
  options?: Record<string, unknown>; endpoint?: { url: string; key_env?: string }
}
export interface EvaluationItem {
  id: string; name: string; description: string; task: string; kind: EvaluationKind; data: string | null; bytes: number; path: string
  spec: EvaluationSpec; error: string | null
}
export interface EvaluationFiles {
  name: string; spec: EvaluationSpec; files: string[]; code: Record<string, string> | null
  /** The id of the evaluation that already has this name. */
  exists: string | null
  /** Shapes are of one example. All but the columns of a .csv are null if the data could not be read. */
  summary: { sizes: Partial<Record<Split, number>> | null; inputs: number[] | null; targets: number[] | null; columns: string[] | null } | null
  notes: { level: string; text: string }[]
}
export type TraceStep = Pick<Version, 'id' | 'name' | 'created' | 'changes' | 'ops'>
/** A tensor of a layer. `role` is "weight", "bias" or another word; a matrix "weight" is [outputs, inputs]. A `buffer`
    is an internal memory, which is never edited; `shared` are other names of the same tensor. */
export interface Param { name: string; role: string; shape: number[]; buffer?: boolean; shared?: string[] }
/** `inputs` and `outputs` are null when the tensors do not say them. `source` says whether something is a guess. */
export interface Layer {
  id: string; name: string; type: string; inputs: number | null; outputs: number | null
  activation: string; source?: 'recognised' | 'assumed' | 'user'; size: number; params: Param[]
}
/** The model in nested blocks. A `repeat` stands for as many identical blocks as children it has. */
export type Block =
  | { kind: 'layer'; id: string; name: string; params: number; layer: string; residual?: boolean }
  | { kind: 'block' | 'repeat'; id: string; name: string; params: number; flow: 'series' | 'unknown'; children: Block[]; residual?: boolean }
export interface Model {
  name: string; sha256: string
  can: { run: boolean; measure: boolean; inspect: boolean; examples: boolean; halves: boolean; on_demand?: boolean }
  evaluating?: Evaluating | null
  running?: Running | null
  known?: KnownFigure | null
  /** The fixed data of each kind of view. */
  view: { boundary?: { points: Record<Split, { x: [number, number][]; y: number[] }>; bounds: [number, number, number, number] } }
  /** Estimated size of the original weights written out. */
  weight_tokens: number
  structure: { inputs: string[]; layers: Layer[]; tree: Block[]; flow: 'series' | 'unknown'; params: number; note: string }
  versions: Version[]; metrics: Metric[]
  origin: Origin | null
  /** Null for the 2D MLP, which is all code. */
  card: Card | null
  notes: Note[]
  /** The measurements running now, so that a reloaded page follows them. */
  measuring?: { version: string; job: string; splits: Split[] }[]
}
export type Task = 'classification' | 'regression' | 'reconstruction' | 'other'
export type LayerType = 'linear' | 'convolution' | 'embedding' | 'normalization' | 'activation' | 'dropout' | 'other'
/** Where what a card says of a layer comes from: all from its tensors, partly a guess, or the user. */
export type Source = 'recognised' | 'assumed' | 'user'
export interface LayerCard { type: LayerType; params?: string; activation?: string; source?: Source }
export interface Card {
  name: string; task: Task; description?: string; inputs?: string[]; evaluation?: string
  network: { kind: 'layers' | 'python' | 'unknown'; layers?: LayerCard[]; entry?: string; shape?: number[]; python?: string }
  known?: Known | null
}
export interface Known { metric: string; value: number; split?: Split; tolerance?: number }
export interface Note { level: 'assumed' | 'warning' | 'info'; text: string }
/** What an import would save. A 2D MLP has no card. */
export interface Inspection {
  name: string; exists: boolean; free_name: string; files: string[]; bytes: number
  card: Card | null; structure: Model['structure']; notes: Note[]
  /** The .py files of a package, to read before allowing them. */
  code?: Record<string, string> | null
  evaluation?: { name: string; data: boolean } | null
}
export interface Metric {
  id: string; label: Said; unit: Said; better: 'max' | 'min'; min: number | null; max: number | null; integer: boolean; example: number | null
}
export interface Score { id: string; value: number; ok: boolean }
export interface Provider {
  id: string; label: string; local: boolean; host: string; error: string | null
  models: { id: string; name: string; price: Price | null; max_tokens: number | null; context: number | null; efforts: Effort[] }[]
}
export type Effort = 'low' | 'medium' | 'high' | 'xhigh' | 'max'
export interface Price { input: number; output: number }
/** A metric whose texts are already in one language. */
export type Told = Metric & { label: string; unit: string }
export interface AutoRound {
  n: number; error: string | null; changes: Change[]; ops: Op[]; evaluation: string | null; val: Result | null; scores: Score[] | null; proposal: Proposal; parts?: Parts
}
/** The stop controls. `null` means no limit. */
export interface Limits {
  rounds: number | null; seconds: number | null; usd: number | null
  stalled: number | null; invalid: number | null; errors: number | null; wait: number | null
}
export interface Run {
  id: string; base: string; status: 'running' | 'done'; reason: string | null; message: string; warning: string; criteria: (Told & Score & { target: number })[]
  limits: Limits; model: string; provider: string; chain: string[]
  total: number; best: number | null; tokens: Price; cost: number | null; elapsed: number; rounds: AutoRound[]
  /** Weights the user discarded before starting. */
  excluded?: Change[]
  /** The budget of each round, and what the LLM has asked for in the one in progress. */
  tools?: Budget | null; steps?: Step[]
}
/** How the LLM receives the weights and what it returns. */
export interface Protocol {
  id: string; name: string; description: string; reply: 'statements' | 'matrices' | 'python'; tools: 'no' | 'optional' | 'always'
  code: boolean; builtin: boolean; path: string | null; ext: '.md' | '.zip'; max_statements: number | null; error: string | null
}
export interface Preview { id: string; local: boolean; url: string; request: unknown }
/** JSON has no numbers that are not finite: the backend writes them as these words, and so do the stored drafts. */
const WORDS: Partial<Record<string, number>> = { NaN: NaN, inf: Infinity, '-inf': -Infinity }
const read = (x: unknown): unknown => Array.isArray(x) ? x.map(read) : typeof x === 'string' ? WORDS[x] ?? x : x
export const revive = (key: string, x: unknown) => key === 'values' || key === 'before' || key === 'after' ? read(x) : x
export const spell = (_: string, x: unknown) => typeof x !== 'number' || Number.isFinite(x) ? x : Number.isNaN(x) ? 'NaN' : x > 0 ? 'inf' : '-inf'

export interface Slice { shape: [number, number]; row: number; col: number; window: number; max: number; values: number[][] }

/** Where a model made from an architecture proposal comes from. */
export interface ArchLayer { units: number; activation: string }
export interface Recipe { seeds: number; steps: number; watch: 'loss' | 'accuracy'; patience: number | null; delta: number; held: number }
export interface Verdict { kind: 'better' | 'worse' | 'tie' | null; p: number; fixed: number; broken: number }
interface Tally { total: number; correct: number; loss?: number }
export interface Measured { layers: ArchLayer[]; params: number; low: number; high: number; val: Tally; test: Tally }
export interface Origin extends Measured {
  model: string; version: string; version_name: string; objective: 'improve' | 'new'; base: { label: string; layers: ArchLayer[] } | null; recipe: Recipe
  reference: Measured; verdict: Verdict; proposals: Proposal[]; created: string
}

/** The values of stored matrices, as they are asked for. A ref names its content, so they never go stale. `at` is the
    position in the third dimension and on. */
const stored = new Map<string, number[][]>()
export const matrixValue = (ref: string, i: number, j = 0, at: number[] = []): number | undefined => stored.get(`${ref}|${at}`)?.[i]?.[j]
export async function matrixSlice(model: string, ref: string, row: number, col: number, at: number[] = []) {
  const s = await call<Slice>(`/models/${model}/matrices/${ref}?row=${row}&col=${col}${at.length ? `&at=${at}` : ''}`)
  if (!stored.has(`${ref}|${at}`)) stored.set(`${ref}|${at}`, [])
  const m = stored.get(`${ref}|${at}`)!
  s.values.forEach((r, i) => r.forEach((v, j) => { (m[s.row + i] ??= [])[s.col + j] = v }))
  return s
}

interface Job<T> { id: string; status: 'running' | 'done' | 'failed' | 'cancelled'; progress: number; result: T; error: string | null; data?: unknown }

const offline = () => new Error(t('No connection to the backend. Check that it is running and try again.',
  'No hi ha connexió amb el backend. Comprova que estigui en marxa i torna-ho a provar.'))
const refused = (status: number, data: { error?: string } | null) => new Error(data?.error ?? t(`The backend replied with error ${status}. Check that it is running.`,
  `El backend ha respost amb l'error ${status}. Comprova que estigui en marxa.`))

export async function call<T>(path: string, body?: unknown, method = body === undefined ? 'GET' : 'POST'): Promise<T> {
  let r: Response
  try {
    // Names of models and parameters go in the path as they are. The browser encodes spaces, but `%` and `#` would be read as its own.
    r = await fetch('/api' + path.replaceAll('%', '%25').replaceAll('#', '%23'), {
      method, headers: { 'Accept-Language': lang, ...(body === undefined ? {} : { 'Content-Type': 'application/json' }) },
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  } catch { throw offline() }
  const data = await r.text().then(x => JSON.parse(x, revive)).catch(() => null)
  if (!r.ok) throw refused(r.status, data)
  return data as T
}

/** Sends a file as it is, telling how many of its bytes have gone: `fetch` cannot. */
export const upload = (path: string, file: File, signal: AbortSignal, onProgress: (sent: number) => void) => new Promise<void>((ok, no) => {
  const x = new XMLHttpRequest()
  x.open('PUT', '/api' + path)
  x.setRequestHeader('Accept-Language', lang)
  x.upload.onprogress = e => onProgress(e.loaded)
  x.onload = () => {
    if (x.status < 300) return ok()
    let data = null
    try { data = JSON.parse(x.responseText) } catch { /* not from the application */ }
    no(refused(x.status, data))
  }
  x.onerror = () => no(offline())
  x.onabort = () => no(new DOMException('', 'AbortError'))
  signal.addEventListener('abort', () => x.abort())
  x.send(file)
})

/** Starts a job and waits for it. Returns null if it is cancelled. */
export async function run<T>(path: string, body: unknown, onStart: (id: string) => void, onProgress?: (p: number) => void, onData?: (d: unknown) => void): Promise<T | null> {
  const job = await call<Job<T>>(path, body, 'POST')
  onStart(job.id)
  return finish(job, onProgress, onData)
}
/** Waits for a job that was already running. */
export const watch = async <T>(id: string, onProgress?: (p: number) => void) => finish(await call<Job<T>>(`/jobs/${id}`), onProgress)

async function finish<T>(job: Job<T>, onProgress?: (p: number) => void, onData?: (d: unknown) => void) {
  while (job.status === 'running') {
    await new Promise(r => setTimeout(r, 150))
    job = await call<Job<T>>(`/jobs/${job.id}`)
    onProgress?.(job.progress)
    if (job.data) onData?.(job.data)
  }
  if (job.status === 'failed') throw new Error(job.error ?? t('The job failed.', 'La feina ha fallat.'))
  return job.status === 'done' ? job.result : null
}

/** Where proposed matrices wait until they are saved, and what everything takes, in bytes. */
export interface Settings {
  matrices: 'disk' | 'memory'; limit_gb: number | null; log_limit_gb: number | null; path: string; saved: number; log: number
  drafts: { count: number; bytes: number; memory: number; free_count: number; free_bytes: number }
}
