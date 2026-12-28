import { X } from 'lucide-react'
import { Fragment, useEffect, useRef, useState } from 'react'
import { call, type Change, type DraftChange, type DraftOp, type Model, type Op, type Proposal, type Protocol, type Run, type Split } from './api'
import Ask, { pref, setPref } from './Ask'
import { BeforeAfter } from './Heatmap'
import { grouped, lang, t } from './i18n'
import { de, fmt, items, key, label, layerOf, opKey, opLabel, opSize, paramOf, reading, signature, signed, sliceName, statement, words, type Draft, type Round } from './model'
import type { Measuring } from './Measures'
import Protocols, { DEFAULT } from './Protocols'
import { Provenance } from './Provenance'
import RunPanel from './RunPanel'
import { marginNote, partsText } from './Steps'
import { say } from './views/common'

export interface Props {
  model: Model; base: string; baseName: string; draft: Draft; run: Run | null
  /** The current patch is evaluated and has not changed since. */
  fresh: boolean
  onProposal: (base: string, p: Proposal & { changes: Change[]; ops: Op[] }) => void
  onRun: (r: Run) => void; onError: (message: string) => void; onRecover: (r: Round) => void
  onToggle: (keys: string[], on: boolean) => void; onRemove: (k: string) => void
  /** Without measures: has the backend keep the patch, to send it, and returns its id. */
  keep: () => Promise<string>
  /** The measurement of the open version, if one is running. */
  measuring?: Measuring
  /** Measures the open version. Resolves to why it could not, or to nothing. */
  onMeasure: (splits: Split[]) => Promise<string>
  onCancelMeasure: () => void; onRefresh: () => Promise<unknown>
}
export default function Patch(p: Props) {
  const [protocols, setProtocols] = useState<Protocol[] | null>(null)
  const [failed, setFailed] = useState('')
  const [picked, setPicked] = useState(pref().protocol ?? DEFAULT)
  const [managing, setManaging] = useState(false)
  const [goal, setGoal] = useState('')
  const opener = useRef<HTMLButtonElement>(null)
  const load = async () => {
    try { setProtocols(await call<Protocol[]>('/protocols')); setFailed('') } catch (e) { setFailed((e as Error).message) }
  }
  // The names and the errors come from the backend.
  useEffect(() => void load(), [lang])
  const pick = (id: string) => { setPicked(id); setPref({ protocol: id }) }
  const protocol = protocols?.find(x => x.id === picked) ?? protocols?.find(x => x.id === DEFAULT)
  const close = () => { setManaging(false); setTimeout(() => opener.current?.focus()) }
  const active = p.run?.status === 'running'
  // When there is something to review, it goes before the form. The keys avoid remounting.
  const filled = items(p.draft).length > 0
  const ask = <div key="ask" className="ask-slot" hidden={active}><Ask {...p} {...{ goal, setGoal, protocols, protocol, failed, opener }} onProtocol={pick} onReload={load} onManage={() => { setManaging(true); void load() }} /></div>
  const results = <div key="results" className="results-slot">
    <Changes {...p} /><Rounds {...p} />
  </div>
  return <>
    {managing && protocols && <Protocols model={p.model.name} base={p.base} baseName={p.baseName} goal={goal} list={protocols} failed={failed} first={protocol!.id} onLoad={load} onUse={id => { pick(id); close() }} onClose={close} />}
    <div className="pane" hidden={managing}>
      <div className="pane-head"><div><h2 className="sr">{t('Proposal', 'Proposta')}</h2><p className="muted">{t(`Starts from ${p.baseName}.`, `Parteix ${de(p.baseName)}.`)} {t('Ask an LLM for changes or edit weights in the matrix.', 'Demana canvis a un LLM o edita pesos a la matriu.')}</p></div></div>
      {p.run && (active || p.run.base === p.base) && <RunPanel key={p.run.id} model={p.model} run={p.run} here={p.run.base === p.base} />}
      {filled ? [results, ask] : [ask, results]}
      {p.draft.chain.map(id => p.draft.library[id]).filter(Boolean).map(x => <Provenance key={x.id} p={x} />)}
    </div>
  </>
}

function Rounds({ model, draft, onRecover }: Props) {
  const { rounds } = draft
  if (!rounds.length) return null
  // Stored rounds may come with or without figures. With marked examples they are counted. The first metric is shown where there
  // are none, and always for a model with a card: its hits alone say little.
  const [metric] = model.metrics
  const marked = rounds.some(r => r.examples), measured = (!marked || !!model.card) && rounds.some(r => r.metrics?.[metric?.id] !== undefined)
  const sig = signature(draft), top = Math.max(...rounds.map(r => r.examples?.ok ?? 0))
  return (
    <section>
      <h3>{model.can.measure ? t('Evaluated rounds', 'Rondes avaluades') : t('Rounds', 'Rondes')}</h3>
      <div className="scroll">
        <table className="changes rounds">
          <thead><tr><th scope="col">{t('Round', 'Ronda')}</th>{marked && <><th scope="col" className="num">{t('Correct', 'Encerts')}</th><th scope="col" className="num">{t('Fixed', 'Arreglats')}</th><th scope="col" className="num">{t('Broken', 'Espatllats')}</th></>}{measured && <th scope="col" className="num">{say(metric.label)}</th>}<th scope="col" className="num">{t('Changes', 'Canvis')}</th><th scope="col"><span className="sr">{t('Actions', 'Accions')}</span></th></tr></thead>
          <tbody>{rounds.map((r, i) => (
            <tr key={r.sig}>
              <th scope="row">{i + 1}{r.auto && <small>{t('Automatic', 'Automàtica')}</small>}{r.criteria?.map(c => <small key={c.text}>{c.text} ({c.ok ? t('met', 'es compleix') : t('not met', 'no es compleix')})</small>)}</th>
              {marked && (!r.examples ? <td className="num" colSpan={3}>…</td> : <>
                <td className="num">{r.examples.ok}/{r.examples.total}{r.examples.ok === top && <small>{t('Most correct', 'Més encerts')}</small>}{r.parts && <small>{partsText(r.parts, model)}</small>}</td>
                <td className="num good">{r.fixed === undefined ? '…' : signed(r.fixed)}</td><td className="num bad">{r.broken === undefined ? '…' : r.broken ? `−${r.broken}` : '0'}</td>
              </>)}
              {measured && <td className="num">{r.metrics?.[metric.id] === undefined ? '…' : reading(metric, r.metrics[metric.id])}{!marked && r.parts && <small>{partsText(r.parts, model)}</small>}</td>}
              <td className="num">{items(r).filter(c => c.on).length}</td>
              <td className="num">{r.sig === sig ? <strong>{t('Current', 'Actual')}</strong> : <button className="link" aria-label={t(`Restore round ${i + 1}`, `Recupera la ronda ${i + 1}`)} onClick={() => onRecover(r)}>{t('Restore', 'Recupera')}</button>}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      {rounds.some(r => r.parts) && <p className="muted small">{marginNote(model)}</p>}
    </section>
  )
}

/** What a matrix changes, in the row of its operation. */
function MatrixFacts({ model, o, open, onOpen }: { model: Model; o: DraftOp & { op: 'matrix' }; open: boolean; onOpen: () => void }) {
  const { top } = o, l = layerOf(model, o.param), p = paramOf(model, o.param), w = words(l)
  const where = top && [p.shape[0] > 1 && `${w.row} ${top.index[0] + 1}`, top.index.length > 1 && `${w.col} ${top.index[1] + 1}`, sliceName(l, p, top.index.slice(2))].filter(Boolean).join(', ')
  return <>
    {o.count === 0 ? <p className="reason">{t('It is the same as now: no weight changes.', 'És igual que ara: no canvia cap pes.')}</p>
      : top && <p className="reason">{t('Biggest change', 'Canvi més gran')}: {where && `${where}, `}{t(`from ${fmt(top.before)} to ${fmt(top.after)}`, `de ${fmt(top.before)} a ${fmt(top.after)}`)}</p>}
    <button className="link" aria-expanded={open} onClick={onOpen}>{open ? t('Hide before and after', 'Amaga abans i després') : t('See before and after', 'Veure abans i després')}<span className="sr">: {opLabel(model, o).where}</span></button>
  </>
}

function Changes({ model, base, draft, onToggle, onRemove }: Props) {
  const [open, setOpen] = useState<string[]>([])
  const { changes, ops } = draft
  if (!items(draft).length) return <div className="empty"><h3>{t('The patch is still empty', 'La millora encara és buida')}</h3><p>{t('When the LLM proposes changes or you edit a weight in the matrix, you will see them here to choose which go in.', "Quan l'LLM proposi canvis o editis un pes a la matriu, els veuràs aquí per triar quins entren.")}</p></div>
  const on = items(draft).filter(c => c.on).length, all = items(draft).length
  // Operations are told apart by their position.
  const opKeys = ops.map((_, i) => `op#${i}`)
  const groups = new Map<string, DraftChange[]>()
  const many = changes.length > 12
  for (const c of changes) { const g = many ? label(model, c).where : ''; groups.set(g, [...(groups.get(g) ?? []), c]) }
  const box = (cs: { on: boolean }[], keys: string[], name: string) => {
    const n = cs.filter(c => c.on).length
    return <input type="checkbox" aria-label={name} checked={n === cs.length} ref={e => { if (e) e.indeterminate = n > 0 && n < cs.length }}
      onChange={() => onToggle(keys, n < cs.length)} />
  }
  return (
    <div className="scroll">
      {ops.some(o => o.op === 'matrix') && <p className="muted">{t('The LLM returned whole matrices: each one is accepted or discarded at once.', "L'LLM ha tornat matrius senceres: cadascuna s'accepta o es descarta de cop.")}</p>}
      <table className="changes">
        <thead><tr>
          <th scope="col">{box(items(draft), [...opKeys, ...changes.map(key)], t(`All changes, ${on} of ${all} ticked`, `Tots els canvis, ${on} de ${all} marcats`))}</th>
          <th scope="col">{t('Weight', 'Pes')}</th><th scope="col" className="num">{t('Before', 'Abans')}</th><th scope="col" className="num">{t('After', 'Després')}</th><th scope="col" className="num">{t('Difference', 'Diferència')}</th>
          <th scope="col">{t('Author', 'Autor')}</th><th scope="col"><span className="sr">{t('Actions', 'Accions')}</span></th>
        </tr></thead>
        <tbody>
          {ops.map((o, i) => {
            const words = opLabel(model, o), n = opSize(o), k = opKey(o), shown = o.op === 'matrix' && open.includes(k)
            return <Fragment key={opKeys[i]}>
              <tr data-off={!o.on} data-op>
                <td><input type="checkbox" checked={o.on} aria-label={t(`Include ${words.text}`, `Inclou ${words.text}`)} onChange={() => onToggle([opKeys[i]], !o.on)} /></td>
                <td colSpan={o.op === 'matrix' ? 3 : 1}><span className="weight">{o.op === 'matrix' ? words.where : words.text}</span><code>{statement(model, o)}</code>{o.reason && <p className="reason">{o.reason}</p>}
                  {o.op === 'matrix' && <MatrixFacts model={model} o={o} open={shown} onOpen={() => setOpen(shown ? open.filter(x => x !== k) : [...open, k])} />}</td>
                <td className="num" colSpan={o.op === 'matrix' ? 1 : 3}>{t(`${grouped(n)} ${n === 1 ? 'weight' : 'weights'}`, `${grouped(n)} ${n === 1 ? 'pes' : 'pesos'}`)}{o.op === 'matrix' && o.count !== undefined && o.count < n && <small>{t(`${grouped(o.count)} would change`, `en canviarien ${grouped(o.count)}`)}</small>}</td>
                <td>{o.author === 'llm' ? 'LLM' : t('By hand', 'A mà')}</td>
                <td><button className="icon" aria-label={t(`Remove ${words.text} from the patch`, `Treu de la millora ${words.text}`)} onClick={() => onRemove(opKeys[i])}><X size={16} /></button></td>
              </tr>
              {shown && <tr className="maps"><td /><td colSpan={6}><BeforeAfter model={model.name} version={base} param={o.param} matrix={o.ref} bias={!o.cols} /></td></tr>}
            </Fragment>
          })}
          {[...groups].map(([g, cs]) => (
            <Fragment key={g}>
              {g && <tr className="group"><td>{box(cs, cs.map(key), g)}</td><th scope="rowgroup" colSpan={6}>{g}</th></tr>}
              {cs.map(c => {
                const k = key(c), n = label(model, c)
                return (
                  <tr key={k} data-off={!c.on}>
                    <td><input type="checkbox" checked={c.on} aria-label={t(`Include ${n.where}, ${n.what}`, `Inclou ${n.where}, ${n.what}`)} onChange={() => onToggle([k], !c.on)} /></td>
                    <td><span className="weight">{g ? n.what : `${n.where}, ${n.what}`}</span><code>{k}</code>{c.reason && <p className="reason">{c.reason}</p>}</td>
                    <td className="num">{fmt(c.before)}</td><td className="num after">{fmt(c.after)}</td><td className="num">{signed(c.after - c.before, 3)}</td>
                    <td>{c.author === 'llm' ? 'LLM' : t('By hand', 'A mà')}{c.author === 'manual' && c.proposed !== null && <small>{t('The LLM proposed', "L'LLM proposava")} {fmt(c.proposed)}</small>}</td>
                    <td><button className="icon" aria-label={t(`Remove ${n.where}, ${n.what} from the patch`, `Treu de la millora ${n.where}, ${n.what}`)} onClick={() => onRemove(k)}><X size={16} /></button></td>
                  </tr>
                )
              })}
            </Fragment>
          ))}
        </tbody>
      </table>
    </div>
  )
}
