import { ArrowDown, ArrowUp, TriangleAlert } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import type { Model, Result, Split, Version } from './api'
import { t } from './i18n'
import { compare, de, plural, signed } from './model'

interface Props {
  model: Model; title: string; now: Partial<Record<Split, Result>>; ref_: { name: string; evaluation: Partial<Record<Split, Result>> } | null
  options: Version[]; choice: string; auto: string | null; onChoice: (id: string) => void; stale: boolean; pending: boolean
}

export default function Evaluation({ model, title, now, ref_, options, choice, auto, onChoice, stale, pending }: Props) {
  const [want, setSplit] = useState<Split>('val')
  const splits: Record<Split, string> = { val: t('Validation', 'Validació'), test: t('Test', 'Prova') }
  const split: Split = now[want] ? want : 'val'
  const r = now[split]!, y = model.points[split].y
  const refR = ref_?.evaluation[split]
  const d = useMemo(() => refR ? compare(r, refR, y) : null, [r, refR, y])
  return (
    <aside className="evaluation" aria-label={t('Evaluation', 'Avaluació')}>
      <div className="eval-head">
        <h2>{t(`Evaluation of ${title}`, `Avaluació ${de(title)}`)}</h2>
        {options.length > 0 && <label>{t('Compare with', 'Compara amb')}
          <select value={choice} onChange={e => onChoice(e.target.value)}>
            <option value="auto">{auto ? `${t('Starting version', 'Versió de partida')} (${auto})` : t('No version', 'Cap versió')}</option>
            {options.map(v => <option key={v.id} value={v.id}>{v.name}</option>)}
          </select></label>}
      </div>
      {stale && <p className="warn" role="status"><TriangleAlert size={16} aria-hidden />{t('Outdated result: the patch has changed since this evaluation.', "Resultat desfasat: la millora ha canviat des d'aquesta avaluació.")}</p>}
      {pending && <p className="note">{t(`The patch has not been evaluated yet. This result is for ${title}.`, `La millora encara no s'ha avaluat. Aquest resultat és ${de(title)}.`)}</p>}
      <table className="summary">
        <thead><tr><th scope="col">{t('Correct', 'Encerts')}</th>{ref_ ? <><th scope="col" className="num">{ref_.name}</th><th scope="col" className="num">{t('Now', 'Ara')}</th><th scope="col" className="num">Dif.</th></> : <th scope="col" className="num"><span className="sr">{t('Now', 'Ara')}</span></th>}</tr></thead>
        <tbody>
          {(['val', 'test'] as Split[]).map(s => {
            const n = now[s], b = ref_?.evaluation[s], diff = n && b ? n.correct - b.correct : null
            return <tr key={s} data-on={split === s} onClick={() => n && setSplit(s)}>
              <th scope="row"><button aria-pressed={split === s} disabled={!n} onClick={() => setSplit(s)}>{splits[s]}</button></th>
              {ref_ && <td className="num was">{b ? b.correct : '…'}</td>}
              {n ? <td className="num now">{n.correct}<small>/{n.total}</small></td> : <td className="num was" colSpan={2}>{t('on saving', 'en desar')}</td>}
              {ref_ && n && <td className={`num${diff ? diff > 0 ? ' good' : ' bad' : ''}`}>{diff === null ? '…' : signed(diff)}</td>}</tr>
          })}
        </tbody>
      </table>
      {d && (
        <ul className="effects">
          <li className="good"><ArrowUp size={14} aria-hidden />{t(plural(d.fixed.length, 'point fixed', 'points fixed'), plural(d.fixed.length, 'punt arreglat', 'punts arreglats'))}</li>
          <li className="bad"><ArrowDown size={14} aria-hidden />{t(plural(d.broken.length, 'point broken', 'points broken'), plural(d.broken.length, 'punt espatllat', 'punts espatllats'))}</li>
        </ul>
      )}
      {d && !d.fixed.length && <p className="note">{t('No point was fixed', 'No hi ha cap punt arreglat')}{d.broken.length ? t(', only regressions', ', només regressions') : t('. The classification is the same', '. La classificació és la mateixa')}.</p>}
      <Plot model={model} split={split} now={r} before={refR} fixed={d?.fixed ?? []} broken={d?.broken ?? []} />
      <div className="plot-legends">
        <ul className="legend plot-legend" aria-label={t('Points', 'Punts')}>
          <li><svg width="12" height="12" aria-hidden><circle cx="6" cy="6" r="4" className="p1" /></svg>{t('Class 1', 'Classe 1')}</li>
          <li><svg width="12" height="12" aria-hidden><rect x="2" y="2" width="8" height="8" className="p0" /></svg>{t('Class 0', 'Classe 0')}</li>
          <li><svg width="14" height="14" aria-hidden><circle cx="7" cy="7" r="4" className="miss" /></svg>{t('Misclassified', 'Mal classificat')}</li>
          {d && <li><svg width="14" height="14" aria-hidden><path d="M7 2l5.5 10h-11z" className="mark fixed" /></svg>{t('Fixed', 'Arreglat')}</li>}
          {d && <li><svg width="14" height="14" aria-hidden><path d="M7 12l5.5-10h-11z" className="mark broken" /></svg>{t('Broken', 'Espatllat')}</li>}
        </ul>
        <ul className="legend plot-legend" aria-label={t('Boundaries', 'Fronteres')}>
          <li><svg width="22" height="8" aria-hidden><path d="M0 4H22" className="line" /></svg>{t('Boundary', 'Frontera')}</li>
          {refR && <li><svg width="22" height="8" aria-hidden><path d="M0 4H22" className="line old" /></svg>{t(`Boundary of ${ref_!.name}`, `Frontera ${de(ref_!.name)}`)}</li>}
        </ul>
      </div>
      <p className="muted small">{t('The LLM can see validation, but never the test set.', "L'LLM pot veure la validació, però mai la prova.")}</p>
    </aside>
  )
}

const W = 340

function Plot({ model, split, now, before, fixed, broken }: { model: Model; split: Split; now: Result; before?: Result; fixed: number[]; broken: number[] }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [x0, y0, x1, y1] = model.bounds
  const H = Math.round(W * (y1 - y0) / (x1 - x0))
  const n = now.grid.length
  const line = useMemo(() => contour(now.grid, W, H), [now, H])
  const old = useMemo(() => before && contour(before.grid, W, H), [before, H])
  useEffect(() => {
    const c = canvas.current!, ctx = c.getContext('2d')!, css = getComputedStyle(document.documentElement)
    c.width = c.height = n
    for (const [i, row] of now.grid.entries()) for (const [j, p] of row.entries()) {
      ctx.globalAlpha = 0.04 + 0.42 * Math.abs(p - 0.5)
      ctx.fillStyle = css.getPropertyValue(p >= 0.5 ? '--c1' : '--c0')
      ctx.fillRect(j, n - 1 - i, 1, 1)
    }
    return () => ctx.clearRect(0, 0, n, n)
  }, [now, n])
  const { x, y } = model.points[split]
  const X = (v: number) => (v - x0) / (x1 - x0) * W, Y = (v: number) => H - (v - y0) / (y1 - y0) * H
  return (
    <div className="plot" style={{ aspectRatio: `${W} / ${H}` }}>
      <canvas ref={canvas} aria-hidden />
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={t(`Decision boundary. ${now.correct} correct out of ${now.total}${before ? `, ${fixed.length} points fixed and ${broken.length} broken` : ''}.`,
        `Frontera de decisió. ${now.correct} encerts de ${now.total}${before ? `, ${fixed.length} punts arreglats i ${broken.length} espatllats` : ''}.`)}>
        {x.map(([a, b], i) => {
          const wrong = now.pred[i] !== y[i], cls = `p${y[i]}${wrong ? ' wrong' : ''}`
          return y[i] ? <circle key={i} cx={X(a)} cy={Y(b)} r="2.6" className={cls} /> : <rect key={i} x={X(a) - 2.4} y={Y(b) - 2.4} width="4.8" height="4.8" className={cls} />
        })}
        {old && <path d={old} className="line old" />}
        <path d={line} className="line" />
        {fixed.map(i => <path key={i} d={`M${X(x[i][0])} ${Y(x[i][1]) - 8}l7 13h-14z`} className="mark fixed" />)}
        {broken.map(i => <path key={i} d={`M${X(x[i][0])} ${Y(x[i][1]) + 8}l7 -13h-14z`} className="mark broken" />)}
      </svg>
    </div>
  )
}

/** The P = 0.5 curve with marching squares. */
function contour(g: number[][], w: number, h: number) {
  const n = g.length, out: string[] = []
  const px = (j: number) => j / (n - 1) * w, py = (i: number) => h - i / (n - 1) * h
  for (let i = 0; i < n - 1; i++) for (let j = 0; j < n - 1; j++) {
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
