import { ArrowRight, ChevronDown, ChevronLeft, ChevronRight, Pencil } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { type Block, type DraftOp, type Layer, type Model } from './api'
import ByHand, { layerTargets, neuronsOf } from './ByHand'
import Heatmap from './Heatmap'
import { grouped, t } from './i18n'
import { activationOf, assumedNote, changedIn, mainParam, matrixWeight, paramTitle, plural, sizeOf, sliceName, valueName, type Changed, type Draft } from './model'
import Network, { range, WeightLegend, whole } from './Network'
import { ParamNotes, SlicePicker, sliceOf, useSlices } from './Slices'

const DIRECT = 64  // A matrix up to this size is drawn neuron by neuron.
const NEURONS = 64, CONNECTIONS = 6000  // Beyond this, the model is seen by blocks.
const SHOWN = 32  // Zones per side of a map, and neurons per side of an opened zone.
const FOLD = 12  // With more layers, the sidebar shows the tree folded.
const COLUMNS = 32  // Nor are more layers than this drawn side by side.

/** Where the structure view is: the open block, the selected one and, inside a layer, a zone of its weights. */
export interface At { open: string | null; sel: string | null; zone: { i: number; j: number; param: string } | null; cell?: string }
export const TOP: At = { open: null, sel: null, zone: null }

const inside = (n: Block): string[] => n.kind === 'layer' ? [n.layer] : n.children.flatMap(inside)

/** The blocks from the top down to `id`. */
export function trail(nodes: Block[], id: string): Block[] {
  for (const n of nodes) {
    if (n.id === id) return [n]
    const rest = n.kind === 'layer' ? [] : trail(n.children, id)
    if (rest.length) return [n, ...rest]
  }
  return []
}

/** Every neuron is only drawn for a small chain of Linear layers. */
export function everyNeuron({ structure: { inputs, layers, flow } }: Model) {
  return flow === 'series' && layers.length > 0 && layers.length <= COLUMNS && inputs.length <= NEURONS
    && layers.every((l, i) => !!matrixWeight(l) && l.inputs! <= NEURONS && l.outputs! <= NEURONS && (!i || l.inputs === layers[i - 1].outputs))
    && layers.reduce((n, l) => n + l.inputs! * l.outputs!, 0) <= CONNECTIONS
}

/** The level that shows a layer in its place. */
export const placeOf = (m: Model, layer: string): At => ({ open: trail(m.structure.tree, layer).at(-2)?.id ?? null, sel: layer, zone: null })

/** How many changed weights a block holds. */
function changedUnder(n: Block, m: Model, changed: Changed) {
  const ids = new Set(inside(n))
  return m.structure.layers.filter(l => ids.has(l.id)).reduce((sum, l) => sum + changedIn(l, changed), 0)
}

const changes = (n: number) => t(plural(n, 'weight changed', 'weights changed'), plural(n, 'pes canviat', 'pesos canviats'))
const parameters = (n: number) => `${grouped(n)} ${n === 1 ? t('parameter', 'paràmetre') : t('parameters', 'paràmetres')}`
const layersIn = (n: number) => t(plural(n, 'layer', 'layers'), plural(n, 'capa', 'capes'))
const residual = (n: Block) => n.residual ? <span>{t('+ input', '+ entrada')}</span> : null

/** Where the zones of a map start along a side of n, with n at the end. */
const limits = (n: number) => Array.from({ length: Math.min(SHOWN, n) + 1 }, (_, z) => Math.floor(z * n / Math.min(SHOWN, n)))
const zoneOf = (n: number, at: number) => limits(n).findIndex(x => x > at) - 1

/** Where each piece of a side of the matrix starts: the zones of the map, cut so that none is larger than a view. */
function pieces(n: number) {
  const lim = limits(n), out: number[] = []
  for (let z = 0; z + 1 < lim.length; z++) for (let a = lim[z]; a < lim[z + 1]; a += SHOWN) out.push(a)
  return [...out, n]
}

interface Props {
  model: Model; version: string; draft: Draft; changed: Changed; layer: string
  at: At; onAt: (a: At) => void; onSelect: (l: Layer) => void; onOpen: (l: Layer, row?: number) => void
  onAdd: (ops: DraftOp[]) => void
}

export default function Blocks(p: Props) {
  const { model, at, changed } = p
  const { layers, tree } = model.structure
  const path = at.open ? trail(tree, at.open) : []
  const node = path.at(-1) ?? null
  const layer = node?.kind === 'layer' ? layers.find(l => l.id === node.layer)! : null
  const zone = layer ? at.zone : null
  const weights = layer ? matrixWeight(layer) : undefined
  const zoned = zone ? layer!.params.find(x => x.name === zone.param)! : null
  const slices = useSlices(model)
  const slice = zoned ? sliceOf(slices, zoned) : []
  // What a zone is a piece of: the biases of a layer with a matrix of weights go with it.
  const frame = zoned ? (zoned.role === 'bias' && weights ? weights : zoned).shape : []
  const root = useRef<HTMLDivElement>(null)
  const pending = useRef<string | null>(null)

  // What gets the focus may still be loading: until then it waits on the name of the level.
  useEffect(() => {
    const wanted = pending.current
    if (!wanted) return
    pending.current = null
    const find = () => root.current!.querySelector<HTMLElement>(wanted)
    const now = find()
    if (now) { now.focus(); return }
    const level = root.current!.querySelector<HTMLElement>('[data-level]')!
    level.focus()
    const watch = new MutationObserver(() => {
      const el = find()
      if (el && document.activeElement === level) el.focus()
      if (el || document.activeElement !== level) watch.disconnect()
    })
    watch.observe(root.current!, { childList: true, subtree: true })
    return () => watch.disconnect()
  }, [at])

  const move = (to: At, focus: string) => { pending.current = focus; p.onAt(to) }
  const pickLayer = (n: Block) => { if (n.kind === 'layer') p.onSelect(layers.find(l => l.id === n.layer)!) }
  const enter = (n: Block) => { pickLayer(n); move({ open: n.id, sel: null, zone: null }, '[data-first], .heat[data-main] [tabindex="0"]') }
  /** Back to the level `k` of the path (-1 is the whole model), on the block one comes from. */
  const back = (k: number) => move({ open: path[k]?.id ?? null, sel: path[k + 1].id, zone: null }, `[data-id="${CSS.escape(path[k + 1].id)}"]`)
  const up = () => {
    if (!zone) return back(path.length - 2)
    // The cell of the map that holds what is on screen, which the arrows may have moved.
    const col = zoned!.shape.length < 2 ? 0 : zoneOf(frame[1], pieces(frame[1])[zone.j])
    const cell = `${zone.param}:${zoneOf(frame[0], pieces(frame[0])[zone.i])},${col}`
    move({ ...at, zone: null, cell }, `[data-cell="${CSS.escape(cell)}"]`)
  }

  const crumbs = [{ name: t('Model', 'Model'), go: () => back(-1) }, ...path.map((n, k) => ({ name: n.name, go: () => back(k) }))]
  let rows: number[] = [], cols: number[] = [], here = ''
  if (layer && zone) {
    rows = pieces(frame[0] ?? 1); cols = frame.length > 1 ? pieces(frame[1]) : [0, 1]
    here = range('row', rows[zone.i], rows[zone.i + 1], layer)
    if (frame.length > 1) here += `, ${range('col', cols[zone.j], cols[zone.j + 1], layer).toLowerCase()}`
    crumbs.at(-1)!.go = up
    crumbs.push({ name: here, go: () => {} })
  }

  const children = !node ? tree : node.kind === 'layer' ? [] : node.children
  const flow = !node ? model.structure.flow : node.kind === 'layer' ? 'unknown' : node.flow
  const selected = children.find(n => n.id === at.sel)
  const siblings = path.length > 1 ? (path.at(-2) as Exclude<Block, { kind: 'layer' }>).children : tree
  const k = node ? siblings.findIndex(n => n.id === node.id) : -1
  const direct = !!weights && layer!.outputs! <= DIRECT && layer!.inputs! <= DIRECT
  const network = { model, version: p.version, draft: p.draft, changed, layer: p.layer, onOpen: p.onOpen, zoom: true }

  const step = (name: string, di: number, dj: number, off: boolean, icon: React.ReactNode) => (
    <button className="icon" aria-label={name} title={name} aria-disabled={off}
      onClick={() => { if (!off) p.onAt({ ...at, zone: { ...zone!, i: zone!.i + di, j: zone!.j + dj } }) }}>{icon}</button>
  )

  return (
    <div className="blocks" ref={root} onKeyDown={e => { if (e.key === 'Escape' && node) { e.preventDefault(); up() } }}>
      <nav className="crumbs" aria-label={t('Path', 'Ruta')}>
        <ol>
          {crumbs.map((c, i) => <li key={i}>
            {i > 0 && <ChevronRight size={14} aria-hidden />}
            {i === crumbs.length - 1 ? <span aria-current="location" tabIndex={-1} data-level>{c.name}</span> : <button className="link" onClick={c.go}>{c.name}</button>}
          </li>)}
        </ol>
      </nav>
      {node && !zone && siblings.length > 1 && <div className="siblings">
        {[-1, 1].map(d => {
          const n = siblings[k + d]
          return n ? <button key={d} className="btn" data-side={d} onClick={() => enter(n)}>
            {d < 0 && <ChevronLeft size={14} aria-hidden />}<span className="sr">{d < 0 ? t('Previous', 'Anterior') : t('Next', 'Següent')}: </span><span>{n.name}</span>
            {changedUnder(n, model, changed) > 0 && <><Pencil size={12} aria-hidden /><span className="sr">, {changes(changedUnder(n, model, changed))}</span></>}
            {d > 0 && <ChevronRight size={14} aria-hidden />}
          </button> : <span key={d} />
        })}
      </div>}

      {children.length > 0 && <>
        {flow === 'unknown' && children.length > 1 && <p className="note">{model.running?.kind === 'python' ? t('The code of the network connects these parts: here they are only listed.', 'Aquestes parts les connecta el codi de la xarxa: aquí només es llisten.')
          : t('The names do not say how these parts are connected.', 'Els noms no diuen com es connecten aquestes parts.')}</p>}
        <ul className="flowchart" data-flow={flow} data-grid={node?.kind === 'repeat' || undefined}>
          {children.map((n, i) => {
            const count = changedUnder(n, model, changed), l = n.kind === 'layer' ? layers.find(x => x.id === n.layer)! : null
            return <li key={n.id}>
              {flow === 'series' && <ArrowRight className="flow-arrow" size={16} aria-hidden data-none={!i || undefined} />}
              <div className="block" data-kind={n.kind} data-selected={at.sel === n.id}>
                <button className="block-main" data-id={n.id} data-first={!i || undefined} aria-pressed={at.sel === n.id}
                  onClick={() => { pickLayer(n); p.onAt({ ...at, sel: n.id }) }} onDoubleClick={() => enter(n)}
                  onKeyDown={e => { if (e.key === 'Enter' && !e.ctrlKey && !e.metaKey) { e.preventDefault(); enter(n) } }}>
                  <strong>{n.name}</strong>
                  {n.kind === 'repeat' && <span className="times">×{n.children.length}</span>}
                  <span>{l ? [l.type, sizeOf(l, grouped)].filter(Boolean).join(', ') : layersIn(inside(n).length)}</span>
                  <span>{parameters(n.params)}</span>
                  {residual(n)}
                </button>
                {count > 0 && <span className="badge"><Pencil size={12} aria-hidden />{changes(count)}</span>}
                <button className="link" onClick={() => enter(n)}>{t('Open', 'Obre')}<span className="sr"> {n.name}</span></button>
              </div>
            </li>
          })}
        </ul>
        <div className="facts" aria-live="polite">
          {selected ? <Facts {...p} node={selected} /> : <p className="muted">{t('Select a block to see its data. Double-click it or press Enter to open it.', 'Selecciona un bloc per veure les seves dades. Fes-hi doble clic o prem Retorn per obrir-lo.')}</p>}
        </div>
      </>}

      {layer && !zone && <>
        <div className="facts"><Facts {...p} node={node!} /></div>
        {direct
          ? <>{layer.params.map(x => <ParamNotes key={x.name} param={x} />)}<div className="diagram"><Network {...network} parts={[whole(layer)]} /></div><ul className="legend"><WeightLegend /></ul></>
          : <div className="heats">
            {layer.params.map(x => <Heatmap key={x.name} model={model} version={p.version} layer={layer} param={x} column={x.shape.length < 2 ? valueName(x.role) : undefined}
              main={x === mainParam(layer)} title={paramTitle(x.role)} changed={changed} draft={p.draft} back={at.cell ?? null}
              onOpen={(r, c) => move({ ...at, cell: undefined, zone: { i: pieces(x.shape[0] ?? 1).indexOf(r), j: x.shape.length < 2 ? 0 : pieces(x.shape[1]).indexOf(c), param: x.name } }, '[data-first]')} />)}
          </div>}
      </>}

      {layer && zone && <>
        <ParamNotes param={zoned!} />
        <SlicePicker model={model} layer={layer} param={zoned!} changed={changed} />
        {!zoned!.buffer && <ByHand key={`${layer.id} ${zone.param} ${zone.i} ${zone.j} ${slice}`}
          name={[zoned === weights ? here : `${paramTitle(zoned!.role)}, ${(zoned!.shape.length > 1 ? here : range('row', rows[zone.i], rows[zone.i + 1], layer)).toLowerCase()}`, sliceName(layer, zoned!, slice)].filter(Boolean).join(', ')}
          targets={[{ param: zone.param, rows: [rows[zone.i], rows[zone.i + 1]], cols: zoned!.shape.length < 2 ? null : [cols[zone.j], cols[zone.j + 1]],
            ...slice.length && { rest: slice.map((i): [number, number] => [i, i + 1]) } }]} onAdd={p.onAdd} />}
        <div className="window">
          <span role="status">{here} {t('of', 'de')} {frame.slice(0, 2).map(grouped).join(' × ')}</span>
          {step(t('Previous rows', 'Files anteriors'), -1, 0, !zone.i, <ChevronLeft size={16} className="up" />)}
          {step(t('Next rows', 'Files següents'), 1, 0, zone.i >= rows.length - 2, <ChevronRight size={16} className="up" />)}
          {frame.length > 1 && <>
            {step(t('Previous columns', 'Columnes anteriors'), 0, -1, !zone.j, <ChevronLeft size={16} />)}
            {step(t('Next columns', 'Columnes següents'), 0, 1, zone.j >= cols.length - 2, <ChevronRight size={16} />)}
          </>}
        </div>
        {weights && (zoned === weights || zoned!.role === 'bias') ? <>
          <div className="diagram">
            <p className="ends" aria-hidden><span>{t('Inputs', 'Entrades')}</span><span>{layer.name}</span></p>
            <Network {...network} parts={[{ l: layer, rows: [rows[zone.i], rows[zone.i + 1]], cols: [cols[zone.j], cols[zone.j + 1]] }]} />
          </div>
          <ul className="legend"><WeightLegend /></ul>
        </> : <button className="link" data-first onClick={() => p.onOpen(layer, rows[zone.i])}>{t('Open the matrix', 'Obre la matriu')}<span className="sr"> {t('of', 'de')} {layer.name}</span></button>}
      </>}
    </div>
  )
}

/** The data of a block. */
function Facts({ node, model, changed, onOpen, onAdd }: Props & { node: Block }) {
  const l = node.kind === 'layer' ? model.structure.layers.find(x => x.id === node.layer)! : null
  const count = changedUnder(node, model, changed)
  const under = new Set(inside(node))
  // A tensor listed by two layers is changed once.
  const targets = [...new Map(model.structure.layers.filter(x => under.has(x.id)).flatMap(layerTargets).map(x => [x.param, x])).values()]
  const rows: [string, React.ReactNode][] = [
    [t('Identifier', 'Identificador'), <code>{node.id}</code>],
    ...(l ? [[t('Type', 'Tipus'), l.type], ...sizeOf(l) ? [[t('Size', 'Mida'), sizeOf(l, grouped)]] : [], ...l.activation ? [[t('Activation', 'Activació'), activationOf(l)]] : []] as [string, string][]
      : [[t('Layers', 'Capes'), grouped(inside(node).length)]] as [string, string][]),
    ...(node.kind === 'repeat' ? [[t('Identical blocks', 'Blocs idèntics'), grouped(node.children.length)]] as [string, string][] : []),
    [t('Parameters', 'Paràmetres'), grouped(node.params)],
    ...(count ? [[t('Changed', 'Canviats'), changes(count)]] as [string, string][] : []),
  ]
  return <>
    <h3>{node.name} {residual(node)}</h3>
    <dl>{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
    {l?.activation && l.source === 'assumed' && <p className="muted small">{assumedNote()}</p>}
    {l && <button className="link" onClick={() => onOpen(l)}>{t('Open the matrix', 'Obre la matriu')}<span className="sr"> {t('of', 'de')} {l.name}</span></button>}
    <ByHand key={node.id} name={node.name} targets={targets} layer={l ?? undefined} neurons={l ? neuronsOf(l) : undefined} onAdd={onAdd} />
  </>
}

/** The layers in the sidebar: a flat list, or the folded tree when there are many. */
export function LayerList({ model, changed, current, onPick, onMatrix }: { model: Model; changed: Changed; current: string; onPick: (l: Layer) => void; onMatrix: (l: Layer) => void }) {
  const { layers, tree } = model.structure
  const [open, setOpen] = useState<Record<string, boolean>>({})
  // The groups that hold the current block or layer are opened. They can be closed again.
  useEffect(() => setOpen(o => ({ ...o, ...Object.fromEntries(trail(tree, current).slice(0, -1).map(n => [n.id, true])) })), [current])
  const count = (n: number) => n > 0 && <span className="count"><Pencil size={11} aria-hidden />{n}<span className="sr"> {n === 1 ? t('weight changed', 'pes canviat') : t('weights changed', 'pesos canviats')}</span></span>
  const row = (l: Layer, name: string) => {
    const shapes = l.params.map(x => `${paramTitle(x.role).toLowerCase()} ${x.shape.join(' × ')}`).join(', '), main = mainParam(l)
    return <li key={l.id}>
      <button aria-current={current === l.id || undefined} onClick={() => onPick(l)}>{name}{count(changedIn(l, changed))}</button>
      {main && <button className="dims" title={t(`Open the matrix: ${shapes}`, `Obre la matriu: ${shapes}`)} onClick={() => onMatrix(l)}>{main.shape.join(' × ')}<span className="sr">, {t(`open the matrix of ${l.name}`, `obre la matriu de ${l.name}`)}</span></button>}
    </li>
  }
  const branch = (n: Block): React.ReactNode => n.kind === 'layer' ? row(layers.find(l => l.id === n.layer)!, n.name) : <li key={n.id} className="group">
    <button aria-current={current === n.id || undefined} aria-expanded={!!open[n.id]} onClick={() => setOpen({ ...open, [n.id]: !open[n.id] })}>
      <ChevronDown size={14} aria-hidden /><span>{n.name}{n.kind === 'repeat' && ` ×${n.children.length}`}</span>{count(changedUnder(n, model, changed))}
    </button>
    {open[n.id] && <ul className="tree">{n.children.map(branch)}</ul>}
  </li>
  return <ul className="tree">{layers.length > FOLD ? tree.map(branch) : layers.map(l => row(l, l.name))}</ul>
}
