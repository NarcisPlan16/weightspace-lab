import { ArrowDown, ArrowUp } from 'lucide-react'
import { useEffect, useMemo, useRef, useState, type ComponentType } from 'react'
import type { Metric, Model, Result, Split, Version, View } from './api'
import { t } from './i18n'
import { compare, de, digits, plural, reading, signed, tally } from './model'
import { say, Title } from './views/common'
import Confusion from './views/Confusion'
import Distribution from './views/Distribution'
import Lines from './views/Lines'
import Table from './views/Table'

/** What is shown of the results of any model. All of it follows from what a result and the model say they have. */

/** What an example is called: a point when the model draws them on a plane. */
export const noun = (model: Model) => model.view.boundary ? { one: 'point', many: 'points', un: 'punt', molts: 'punts' }
  : { one: 'example', many: 'examples', un: 'exemple', molts: 'exemples' }

/** The result of a version in a few characters. Without marked examples, its first metric. Empty if there is neither. */
export function score({ metrics: [m] }: Model, val?: Result) {
  if (!val) return ''
  const hits = tally(val)
  return hits ? `${hits.ok}/${hits.total}` : m && m.id in val.metrics ? reading(m, val.metrics[m.id]) : ''
}
/** What those characters are. */
export function caption(model: Model) {
  const val = model.versions.find(v => v.evaluation.val)?.evaluation.val
  return val && tally(val) ? t('Correct on validation', 'Encerts de validació') : score(model, val) ? say(model.metrics[0].label) : ''
}
/** The difference against another version, next to the score. */
export function delta({ metrics: [m] }: Model, val?: Result, before?: Result) {
  if (!val || !before) return ''
  const hits = tally(val), old = tally(before)
  if (hits) return old ? ` (${signed(hits.ok - old.ok)})` : ''
  if (!m || !(m.id in val.metrics) || !(m.id in before.metrics)) return ''
  const d = val.metrics[m.id] - before.metrics[m.id]
  return ` (${d > 0 ? '+' : ''}${digits(m, d, val.metrics[m.id])})`
}
export function evaluated(model: Model, val: Result) {
  const hits = tally(val), figure = score(model, val)
  if (hits) return t(`Patch evaluated: ${hits.ok} correct out of ${hits.total}.`, `Millora avaluada: ${hits.ok} encerts de ${hits.total}.`)
  const what = figure ? ` ${say(model.metrics[0].label)}: ${figure}.` : ''
  return t(`Patch evaluated.${what}`, `Millora avaluada.${what}`)
}
export function saved(model: Model, v: Version) {
  const { val, test } = v.evaluation
  if (!val && !test) return t(`${v.name} saved. Nothing has been measured.`, `${v.name} desada. No s'ha mesurat res.`)
  if (!val || !test) return t(`${v.name} saved.`, `${v.name} desada.`)
  const a = tally(val), b = tally(test)
  if (a && b) return t(`${v.name} saved. Correct: ${a.ok} of ${a.total} on validation and ${b.ok} of ${b.total} on test.`,
    `${v.name} desada. Encerts: ${a.ok} de ${a.total} a validació i ${b.ok} de ${b.total} a la prova.`)
  const x = score(model, val), y = score(model, test), label = say(model.metrics[0]?.label ?? '')
  return x && y ? t(`${v.name} saved. ${label}: ${x} on validation and ${y} on test.`, `${v.name} desada. ${label}: ${x} a validació i ${y} a la prova.`)
    : t(`${v.name} saved.`, `${v.name} desada.`)
}

/** What a request for weights takes off the computer. `fresh`: the current patch is evaluated and goes too.
    `tools`: the LLM can query and try during the round. `along`: what else of the draft goes. */
export function sent(model: Model, fresh: boolean, tools: boolean, along: { earlier?: boolean; discarded?: boolean } = {}) {
  const n = noun(model), { examples, halves, measure } = model.can
  const also = (along.earlier ? t(', what earlier rounds tried', ', el que han provat les rondes anteriors') : '')
    + (along.discarded ? t(', the changes you discarded', ', els canvis que has descartat') : '')
  if (!measure) return (tools ? t("The version's weights (or, if the network is large, figures that summarise them), what is known about the network, what the LLM asks for", 'Els pesos de la versió (o, si la xarxa és gran, xifres que els resumeixen), el que se sap de la xarxa, el que l’LLM demani')
    : t("The version's weights, what is known about the network", 'Els pesos de la versió, el que se sap de la xarxa'))
    + (fresh ? t(', the current patch', ', la millora actual') : '') + also + ' ' + t('and your goal.', 'i el teu objectiu.') + ' '
    + (model.can.run ? t('No effect of any change is measured or sent.', "No es mesura ni s'envia l'efecte de cap canvi.")
      : t('The network is not run, so no effect of any change is measured or sent.', "La xarxa no s'executa: no es mesura ni s'envia l'efecte de cap canvi."))
  const effect = (fresh ? t(', the effect of the current patch', ", l'efecte de la millora actual") : '') + also
  if (model.card) return sentOfCard(model, fresh, tools, also)
  const test = examples ? t(`the test ${n.many} are not included.`, `els ${n.molts} de prova no hi són.`) : t('the test set is not included.', 'la prova no hi és.')
  if (!tools) return (examples ? t(`The version's weights, the validation ${n.many} listed`, `Els pesos de la versió, els ${n.molts} de validació de la llista`)
    : t("The version's weights, the validation figures listed", 'Els pesos de la versió, les xifres de validació de la llista'))
    + effect + ' ' + t('and your goal.', 'i el teu objectiu.') + ' ' + test[0].toUpperCase() + test.slice(1)
  const data = halves ? t(`${examples ? n.many : 'figures'} of the exploration half of validation and what the LLM asks for, computed on that half`,
    `${examples ? n.molts : 'xifres'} de la meitat d'exploració de la validació i el que l'LLM demani, calculat amb aquesta meitat`)
    : t(`${examples ? `validation ${n.many}` : 'figures on validation'} and what the LLM asks for, computed on validation`,
      `${examples ? `${n.molts} de validació` : 'xifres de validació'} i el que l'LLM demani, calculat amb la validació`)
  const out = !halves ? test[0].toUpperCase() + test.slice(1)
    : examples ? t(`The confirmation half and the test ${n.many} are not included.`, `La meitat de confirmació i els ${n.molts} de prova no hi són.`)
    : t('The confirmation half and the test set are not included.', 'La meitat de confirmació i la prova no hi són.')
  return t("The version's weights (or, if the network is large, figures that summarise them), ", 'Els pesos de la versió (o, si la xarxa és gran, xifres que els resumeixen), ')
    + data + effect + t(', plus your goal.', ', més el teu objectiu.') + ' ' + out
}
/** The same for a model with a card, which tells more of itself: what backend/weightspace/telling.py writes. */
function sentOfCard({ can: { halves, inspect }, evaluating, versions }: Model, fresh: boolean, tools: boolean, also: string) {
  const server = evaluating?.kind === 'endpoint'
  const weights = tools ? t("The version's weights (or, if the network is large, figures that summarise them)", 'Els pesos de la versió (o, si la xarxa és gran, xifres que els resumeixen)')
    : t("The version's weights", 'Els pesos de la versió')
  const known = t('what the card and the evaluation say of the network (name, description, names of the inputs, layers, what is assumed and the metrics)',
    "el que la fitxa i l'avaluació diuen de la xarxa (nom, descripció, noms de les entrades, capes, el que se suposa i les mètriques)")
  const half = halves ? t('of the exploration half of validation', "de la meitat d'exploració de la validació") : t('of validation', 'de validació')
  const figures = tools && halves ? t(`the figures ${half}`, `les xifres ${half}`) : t('the figures on validation', 'les xifres de validació')
  // A server may report none, and then none are sent: the app has no inputs of its own to list.
  const examples = server && !versions.some(v => v.evaluation.val?.examples?.length) ? '' : server ? t(`some examples ${half} as the server reports them (output and error, not their inputs) and, if there are groups, figures by group`,
    `alguns exemples ${half} tal com els dona el servidor (sortida i error, no les entrades) i, si hi ha grups, les xifres per grups`)
    : inspect ? t(`some examples ${half} with their values (inputs and, where there are any, expected and given output and error) and, if there are groups, figures by group`,
      `alguns exemples ${half} amb els seus valors (entrades i, quan n'hi ha, sortida esperada, sortida obtinguda i error) i, si hi ha grups, les xifres per grups`)
    : t(`some examples ${half} and, if there are groups, figures by group`, `alguns exemples ${half} i, si hi ha grups, les xifres per grups`)
  const asked = !tools ? '' : inspect ? t(', what the LLM asks for (weights, activations and trials) computed on the same examples', ", el que l'LLM demani (pesos, activacions i proves) calculat amb els mateixos exemples")
    : t(', what the LLM asks for (weights and trials) computed on the same data', ", el que l'LLM demani (pesos i proves) calculat amb les mateixes dades")
  const effect = fresh ? t(', the current patch with its effect (figures before and after, and examples it changes)', ', la millora actual amb el seu efecte (xifres abans i després, i exemples que canvia)') : ''
  const describe = evaluating?.kind === 'python' ? t(' If evaluation.py has a “describe” function, what it writes about those examples is sent instead of that list.',
    " Si evaluation.py té una funció «describe», s'envia el que escrigui d'aquests exemples en lloc de la llista.") : ''
  const out = !halves ? t('Nothing of the test set is included.', 'No hi va res de la prova.')
    : tools ? t('The confirmation half and the test set are not included.', 'La meitat de confirmació i la prova no hi són.')
    : t('Nothing of the test set is included, and of the confirmation half only its part in the validation figures.', 'No hi va res de la prova, i de la meitat de confirmació només la part que li toca de les xifres de validació.')
  return `${[weights, known, figures, examples].filter(Boolean).join('; ')}${asked}${effect}${also}; ${t('and your goal.', 'i el teu objectiu.')} ${out}${describe}`
}
/** What an automatic iteration adds to the later requests. */
export function later(model: Model, tools: boolean) {
  const n = noun(model), { card } = model, { examples, halves, inspect } = model.can
  if (card && !tools) {
    const where = halves ? t('of the exploration half', "de la meitat d'exploració") : t('of validation', 'de validació')
    const values = inspect ? t(', with their values', ', amb els seus valors') : ''
    return t(`the patches tried, every figure each one gave on validation and which examples ${where} it changed${values}`,
      `les millores provades, totes les xifres que ha donat cadascuna a la validació i quins exemples ${where} ha canviat${values}`)
  }
  if (!tools) return examples ? t(`the patches tried and the validation ${n.many} they fixed or broke`, `les millores provades i els ${n.molts} de validació que han arreglat o espatllat`)
    : t('the patches tried and what each one gave on validation', 'les millores provades i què ha donat cadascuna a la validació')
  const gave = examples ? t('what they fixed or broke', 'què han arreglat o espatllat') : t('what they gave', 'què han donat')
  const where = halves ? t('on the exploration half', "a la meitat d'exploració") : t('on validation', 'a la validació')
  return t(`the patches tried, ${gave} ${where}, and the queries and trials of each round`, `les millores provades, ${gave} ${where} i les consultes i proves de cada ronda`)
}

export interface PanelProps {
  model: Model; now: Partial<Record<Split, Result>>; ref_: { name: string; evaluation: Partial<Record<Split, Result>> } | null
  /** What is written where a split has no result. */
  missing?: (s: Split) => string
}
const onSaving = () => t('on saving', 'en desar')
export interface ViewProps {
  model: Model; view: View; split: Split; now: Result
  /** `view`: the same view in the result compared with, if it has it. */
  ref_: { name: string; result: Result; view?: View } | null
  /** The ids of the examples against `ref_`. */
  fixed: number[]; broken: number[]
}
/** The views the interface knows, by their `kind`. The others are ignored. */
const VIEWS: Partial<Record<string, ComponentType<ViewProps>>> = { boundary: Boundary, confusion: Confusion, distribution: Distribution, lines: Lines, table: Table }

const SPLITS: Split[] = ['val', 'test']
const splitName = (s: Split) => s === 'val' ? t('Validation', 'Validació') : t('Test', 'Prova')

/** The body of the evaluation panel: the hits or else the metrics, and the views that the result brings. */
export function Panel({ model, now, ref_, missing = onSaving }: PanelProps) {
  const [want, setSplit] = useState<Split>('val')
  const split: Split = now[want] ? want : now.val ? 'val' : 'test'
  const r = now[split]!
  const refR = ref_?.evaluation[split]
  const d = useMemo(() => refR && tally(refR) && tally(r) ? compare(r, refR) : null, [r, refR])
  const n = noun(model)
  return (
    <>
      {tally(r) ? <>
        <table className="summary">
          <thead><tr><th scope="col">{t('Correct', 'Encerts')}</th>{ref_ ? <><th scope="col" className="num">{ref_.name}</th><th scope="col" className="num">{t('Now', 'Ara')}</th><th scope="col" className="num">Dif.</th></> : <th scope="col" className="num"><span className="sr">{t('Now', 'Ara')}</span></th>}</tr></thead>
          <tbody>
            {SPLITS.map(s => {
              const x = now[s], y = ref_?.evaluation[s], a = x && tally(x), b = y && tally(y), diff = a && b ? a.ok - b.ok : null
              return <tr key={s} data-on={split === s} onClick={() => x && setSplit(s)}>
                <th scope="row"><button aria-pressed={split === s} disabled={!x} onClick={() => setSplit(s)}>{splitName(s)}</button></th>
                {ref_ && <td className="num was">{b ? b.ok : '…'}</td>}
                {a ? <td className="num now">{a.ok}<small>/{a.total}</small></td> : <td className="num was" colSpan={2}>{missing(s)}</td>}
                {ref_ && a && <td className={`num${diff ? diff > 0 ? ' good' : ' bad' : ''}`}>{diff === null ? '…' : signed(diff)}</td>}</tr>
            })}
          </tbody>
        </table>
        {d && (
          <ul className="effects">
            <li className="good"><ArrowUp size={14} aria-hidden />{t(plural(d.fixed.length, `${n.one} fixed`, `${n.many} fixed`), plural(d.fixed.length, `${n.un} arreglat`, `${n.molts} arreglats`))}</li>
            <li className="bad"><ArrowDown size={14} aria-hidden />{t(plural(d.broken.length, `${n.one} broken`, `${n.many} broken`), plural(d.broken.length, `${n.un} espatllat`, `${n.molts} espatllats`))}</li>
          </ul>
        )}
        {d && !d.fixed.length && <p className="note">{t(`No ${n.one} was fixed`, `No hi ha cap ${n.un} arreglat`)}{d.broken.length ? t(', only regressions', ', només regressions')
          : model.view.boundary ? t('. The classification is the same', '. La classificació és la mateixa') : t('. The examples come out the same', '. Els exemples surten igual')}.</p>}
      </> : null}
      {/* Hits alone say little of a model with a card: its metrics go too. */}
      {(!tally(r) || model.card) && <Metrics model={model} now={now} ref_={ref_} missing={missing} />}
      {r.views?.map((view, i) => {
        const Known = VIEWS[view.kind]
        // The nth view of a kind is compared with the nth of that kind.
        const nth = r.views!.slice(0, i).filter(v => v.kind === view.kind).length, old = refR?.views?.filter(v => v.kind === view.kind)[nth]
        return Known && <Known key={`${view.kind} ${i} ${split}`} model={model} view={view} split={split} now={r}
          ref_={refR ? { name: ref_!.name, result: refR, view: old } : null} fixed={d?.fixed ?? []} broken={d?.broken ?? []} />
      })}
      <p className="muted small">{t('The LLM can see validation, but never the test set.', "L'LLM pot veure la validació, però mai la prova.")}</p>
    </>
  )
}

/** Each metric on validation and on test: before, now and the difference. */
function Metrics({ model, now, ref_, missing = onSaving }: PanelProps) {
  const all = SPLITS.flatMap(s => [now[s], ref_?.evaluation[s]])
  const listed = model.metrics.filter(m => all.some(r => r && m.id in r.metrics))
  if (!listed.length) return <p className="note">{t('There are no figures for this result.', 'Aquest resultat no té xifres.')}</p>
  const figure = (m: Metric, r?: Result) => r && m.id in r.metrics ? digits(m, r.metrics[m.id]) : '…'
  return (
    <table className="summary metrics">
      <thead><tr><th scope="col">{t('Metric', 'Mètrica')}</th>{ref_ ? <><th scope="col" className="num">{ref_.name}</th><th scope="col" className="num">{t('Now', 'Ara')}</th><th scope="col" className="num">Dif.</th></> : <th scope="col" className="num">{t('Now', 'Ara')}</th>}</tr></thead>
      {SPLITS.map(s => (
        <tbody key={s}>
          <tr><th scope="rowgroup" colSpan={ref_ ? 4 : 2}>{splitName(s)}</th></tr>
          {listed.map(m => {
            const a = now[s], b = ref_?.evaluation[s]
            const diff = a && b && m.id in a.metrics && m.id in b.metrics ? a.metrics[m.id] - b.metrics[m.id] : null
            const better = diff ? (diff > 0) === (m.better === 'max') : null
            return <tr key={m.id}>
              <th scope="row">{say(m.label)}{m.unit && <small> ({say(m.unit)})</small>}</th>
              {ref_ && <td className="num was">{figure(m, b)}</td>}
              {a ? <td className="num">{figure(m, a)}</td> : <td className="num was" colSpan={ref_ ? 2 : 1}>{missing(s)}</td>}
              {ref_ && a && <td className={`num${better === null ? '' : better ? ' good' : ' bad'}`}>{diff === null ? '…' : `${diff > 0 ? '+' : ''}${digits(m, diff, a.metrics[m.id])}`}
                {better !== null && <small>{better ? t('better', 'millor') : t('worse', 'pitjor')}</small>}</td>}
            </tr>
          })}
        </tbody>
      ))}
    </table>
  )
}

const W = 340
/** Above this, the points of one look share a path: thousands of elements are slow. */
const MANY = 2000

/** The decision boundary of a network with two inputs, over the points of a split. */
function Boundary({ model, view, split, now, ref_, fixed, broken }: ViewProps) {
  const { grid, title, ...own } = view as Extract<View, { kind: 'boundary' }>
  const canvas = useRef<HTMLCanvasElement>(null)
  const points = own.points ?? model.view.boundary?.points[split]
  const [x0, y0, x1, y1] = own.bounds ?? model.view.boundary?.bounds ?? [0, 0, 1, 1]
  const H = Math.min(2 * W, Math.max(W / 3, Math.round(W * ((y1 - y0) || 1) / ((x1 - x0) || 1))))
  const rows = grid.length, cols = grid[0]?.length ?? 0
  const before = (ref_?.view as typeof view | undefined)
  const old = useMemo(() => before?.kind === 'boundary' ? contour(before.grid, W, H) : '', [before, H])
  const line = useMemo(() => contour(grid, W, H), [grid, H])
  useEffect(() => {
    const c = canvas.current
    if (!c) return
    const ctx = c.getContext('2d')!, css = getComputedStyle(document.documentElement)
    c.width = cols; c.height = rows
    for (const [i, row] of grid.entries()) for (const [j, p] of row.entries()) {
      ctx.globalAlpha = 0.04 + 0.42 * Math.abs(p - 0.5)
      ctx.fillStyle = css.getPropertyValue(p >= 0.5 ? '--c1' : '--c0')
      ctx.fillRect(j, rows - 1 - i, 1, 1)
    }
    return () => ctx.clearRect(0, 0, cols, rows)
  }, [grid, rows, cols])
  if (!points) return null
  const { x, y } = points
  const ok = new Map(now.examples?.map(e => [e.id, e.ok])), hits = tally(now)
  const X = (v: number) => (v - x0) / ((x1 - x0) || 1) * W, Y = (v: number) => H - (v - y0) / ((y1 - y0) || 1) * H
  const finding = (hits ? t(`Decision boundary. ${hits.ok} correct out of ${hits.total}`, `Frontera de decisió. ${hits.ok} encerts de ${hits.total}`)
    : t(`Decision boundary over ${x.length} points`, `Frontera de decisió sobre ${x.length} punts`))
    + (ref_ && hits ? t(`, ${fixed.length} points fixed and ${broken.length} broken`, `, ${fixed.length} punts arreglats i ${broken.length} espatllats`) : '') + '.'
  return (
    <>
      <Title title={title} />
      <div className="plot" style={{ aspectRatio: `${W} / ${H}` }}>
        <canvas ref={canvas} aria-hidden />
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={finding}>
          {x.length > MANY ? [0, 1].flatMap(cls => [false, true].map(wrong => <path key={`${cls}${wrong}`} className={`p${cls}${wrong ? ' wrong' : ''}`}
            d={x.map(([a, b], i) => y[i] === cls && (ok.get(i) === false) === wrong ? `M${(X(a) - 2).toFixed(1)} ${(Y(b) - (cls ? 0 : 2)).toFixed(1)}${cls ? 'l2 -2 2 2 -2 2z' : 'h4v4h-4z'}` : '').join('')} />))
            : x.map(([a, b], i) => {
              const cls = `p${y[i]}${ok.get(i) === false ? ' wrong' : ''}`
              return y[i] ? <circle key={i} cx={X(a)} cy={Y(b)} r="2.6" className={cls} /> : <rect key={i} x={X(a) - 2.4} y={Y(b) - 2.4} width="4.8" height="4.8" className={cls} />
            })}
          {old && <path d={old} className="line old" />}
          <path d={line} className="line" />
          {fixed.map(i => x[i] && <path key={i} d={`M${X(x[i][0])} ${Y(x[i][1]) - 8}l7 13h-14z`} className="mark fixed" />)}
          {broken.map(i => x[i] && <path key={i} d={`M${X(x[i][0])} ${Y(x[i][1]) + 8}l7 -13h-14z`} className="mark broken" />)}
        </svg>
      </div>
      <div className="plot-legends">
        <ul className="legend plot-legend" aria-label={t('Points', 'Punts')}>
          <li><svg width="12" height="12" aria-hidden><circle cx="6" cy="6" r="4" className="p1" /></svg>{t('Class 1', 'Classe 1')}</li>
          <li><svg width="12" height="12" aria-hidden><rect x="2" y="2" width="8" height="8" className="p0" /></svg>{t('Class 0', 'Classe 0')}</li>
          {hits && <li><svg width="14" height="14" aria-hidden><circle cx="7" cy="7" r="4" className="miss" /></svg>{t('Misclassified', 'Mal classificat')}</li>}
          {ref_ && hits && <li><svg width="14" height="14" aria-hidden><path d="M7 2l5.5 10h-11z" className="mark fixed" /></svg>{t('Fixed', 'Arreglat')}</li>}
          {ref_ && hits && <li><svg width="14" height="14" aria-hidden><path d="M7 12l5.5-10h-11z" className="mark broken" /></svg>{t('Broken', 'Espatllat')}</li>}
        </ul>
        <ul className="legend plot-legend" aria-label={t('Boundaries', 'Fronteres')}>
          <li><svg width="22" height="8" aria-hidden><path d="M0 4H22" className="line" /></svg>{t('Boundary', 'Frontera')}</li>
          {old && <li><svg width="22" height="8" aria-hidden><path d="M0 4H22" className="line old" /></svg>{t(`Boundary of ${ref_!.name}`, `Frontera ${de(ref_!.name)}`)}</li>}
        </ul>
      </div>
    </>
  )
}

/** The P = 0.5 curve with marching squares. */
function contour(g: number[][], w: number, h: number) {
  const n = g.length, m = g[0]?.length ?? 0, out: string[] = []
  const px = (j: number) => j / (m - 1) * w, py = (i: number) => h - i / (n - 1) * h
  for (let i = 0; i < n - 1; i++) for (let j = 0; j < m - 1; j++) {
    const a = g[i][j] - 0.5, b = g[i][j + 1] - 0.5, c = g[i + 1][j + 1] - 0.5, d = g[i + 1][j] - 0.5
    const p: string[] = []
    if (a >= 0 !== b >= 0) p.push(`${px(j + a / (a - b)).toFixed(1)} ${py(i).toFixed(1)}`)
    if (b >= 0 !== c >= 0) p.push(`${px(j + 1).toFixed(1)} ${py(i + b / (b - c)).toFixed(1)}`)
    if (c >= 0 !== d >= 0) p.push(`${px(j + d / (d - c)).toFixed(1)} ${py(i + 1).toFixed(1)}`)
    if (d >= 0 !== a >= 0) p.push(`${px(j).toFixed(1)} ${py(i + a / (a - d)).toFixed(1)}`)
    for (let k = 0; k + 1 < p.length; k += 2) out.push(`M${p[k]}L${p[k + 1]}`)
  }
  return out.join('')
}
