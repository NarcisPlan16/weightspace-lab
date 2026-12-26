import { X } from 'lucide-react'
import { Fragment } from 'react'
import type { ArchProposal, Change, DraftChange, Model, Op, Proposal, Run } from './api'
import { emptyArch, type propose, type ArchRound } from './arch'
import Architecture from './Architecture'
import Ask from './Ask'
import { grouped, t } from './i18n'
import { de, fmt, items, key, label, opLabel, opSize, signature, signed, statement, type Draft, type Round } from './model'
import { Provenance } from './Provenance'
import RunPanel from './RunPanel'
import { marginNote, partsText } from './Steps'
import type { Arch } from './useArch'

export type Mode = 'weights' | 'architecture'

export interface Props {
  model: Model; base: string; baseName: string; draft: Draft; run: Run | null
  /** The current patch is evaluated and has not changed since. */
  fresh: boolean
  mode: Mode; names: string[]; arch: Arch; onMode: (m: Mode) => void; onRecoverArch: (r: ArchRound) => void
  onArchProposal: (base: string, p: ArchProposal, about: Parameters<typeof propose>[2]) => void
  onProposal: (base: string, p: Proposal & { changes: Change[]; ops: Op[] }) => void
  onRun: (r: Run) => void; onError: (message: string) => void; onRecover: (r: Round) => void
  onToggle: (keys: string[], on: boolean) => void; onRemove: (k: string) => void
}
export default function Patch(p: Props) {
  const active = p.run?.status === 'running'
  const design = p.mode === 'architecture', library = design ? (p.arch.drafts[p.base] ?? emptyArch(p.model)) : p.draft
  // When there is something to review, it goes before the form. The keys avoid remounting.
  const filled = design ? !!(library as ReturnType<typeof emptyArch>).proposal : items(p.draft).length > 0
  const ask = <div key="ask" className="ask-slot" hidden={active}><Ask {...p} /></div>
  const results = <div key="results" className="results-slot">
    {design ? <Architecture model={p.model} draft={library as ReturnType<typeof emptyArch>} version={p.model.versions.find(v => v.id === p.base)!} settings={p.arch.settings} onRecover={p.onRecoverArch} />
      : <><Changes {...p} /><Rounds {...p} /></>}
  </div>
  return (
    <div className="pane">
      <div className="pane-head"><div><h2 className="sr">{t('Proposal', 'Proposta')}</h2><p className="muted">{t(`Starts from ${p.baseName}.`, `Parteix ${de(p.baseName)}.`)} {design
        ? t('The LLM proposes an architecture, which is trained and compared here.', "L'LLM proposa una arquitectura, que s'entrena i es compara aquí.")
        : t('Ask an LLM for changes or edit weights in the matrix.', 'Demana canvis a un LLM o edita pesos a la matriu.')}</p></div></div>
      {p.run && (active || p.run.base === p.base) && <RunPanel key={p.run.id} run={p.run} here={p.run.base === p.base} />}
      {filled ? [results, ask] : [ask, results]}
      {library.chain.map(id => library.library[id]).filter(Boolean).map(x => <Provenance key={x.id} p={x} />)}
    </div>
  )
}

function Rounds({ draft, onRecover }: Props) {
  const { rounds } = draft
  if (!rounds.length) return null
  // Stored rounds may come with or without figures.
  const scored = rounds.some(r => r.correct !== undefined)
  const sig = signature(draft), top = Math.max(...rounds.map(r => r.correct ?? 0))
  return (
    <section>
      <h3>{t('Evaluated rounds', 'Rondes avaluades')}</h3>
      <div className="scroll">
        <table className="changes rounds">
          <thead><tr><th scope="col">{t('Round', 'Ronda')}</th>{scored && <><th scope="col" className="num">{t('Correct', 'Encerts')}</th><th scope="col" className="num">{t('Fixed', 'Arreglats')}</th><th scope="col" className="num">{t('Broken', 'Espatllats')}</th></>}<th scope="col" className="num">{t('Changes', 'Canvis')}</th><th scope="col"><span className="sr">{t('Actions', 'Accions')}</span></th></tr></thead>
          <tbody>{rounds.map((r, i) => (
            <tr key={r.sig}>
              <th scope="row">{i + 1}{r.auto && <small>{t('Automatic', 'Automàtica')}</small>}{r.criteria?.map(c => <small key={c.text}>{c.text} ({c.ok ? t('met', 'es compleix') : t('not met', 'no es compleix')})</small>)}</th>
              {scored && (r.correct === undefined ? <td className="num" colSpan={3}>…</td> : <>
                <td className="num">{r.correct}/{r.total}{r.correct === top && <small>{t('Most correct', 'Més encerts')}</small>}{r.parts && <small>{partsText(r.parts)}</small>}</td>
                <td className="num good">{signed(r.fixed!)}</td><td className="num bad">{r.broken ? `−${r.broken}` : '0'}</td>
              </>)}
              <td className="num">{items(r).filter(c => c.on).length}</td>
              <td className="num">{r.sig === sig ? <strong>{t('Current', 'Actual')}</strong> : <button className="link" aria-label={t(`Restore round ${i + 1}`, `Recupera la ronda ${i + 1}`)} onClick={() => onRecover(r)}>{t('Restore', 'Recupera')}</button>}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      {rounds.some(r => r.parts) && <p className="muted small">{marginNote()}</p>}
    </section>
  )
}

function Changes({ model, draft, onToggle, onRemove }: Props) {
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
      <table className="changes">
        <thead><tr>
          <th scope="col">{box(items(draft), [...opKeys, ...changes.map(key)], t(`All changes, ${on} of ${all} ticked`, `Tots els canvis, ${on} de ${all} marcats`))}</th>
          <th scope="col">{t('Weight', 'Pes')}</th><th scope="col" className="num">{t('Before', 'Abans')}</th><th scope="col" className="num">{t('After', 'Després')}</th><th scope="col" className="num">{t('Difference', 'Diferència')}</th>
          <th scope="col">{t('Author', 'Autor')}</th><th scope="col"><span className="sr">{t('Actions', 'Accions')}</span></th>
        </tr></thead>
        <tbody>
          {ops.map((o, i) => {
            const words = opLabel(model, o), n = opSize(o)
            return (
              <tr key={opKeys[i]} data-off={!o.on} data-op>
                <td><input type="checkbox" checked={o.on} aria-label={t(`Include ${words.text}`, `Inclou ${words.text}`)} onChange={() => onToggle([opKeys[i]], !o.on)} /></td>
                <td><span className="weight">{words.text}</span><code>{statement(model, o)}</code>{o.reason && <p className="reason">{o.reason}</p>}</td>
                <td className="num" colSpan={3}>{t(`${grouped(n)} ${n === 1 ? 'weight' : 'weights'}`, `${grouped(n)} ${n === 1 ? 'pes' : 'pesos'}`)}</td>
                <td>{o.author === 'llm' ? 'LLM' : t('By hand', 'A mà')}</td>
                <td><button className="icon" aria-label={t(`Remove ${words.text} from the patch`, `Treu de la millora ${words.text}`)} onClick={() => onRemove(opKeys[i])}><X size={16} /></button></td>
              </tr>
            )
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
