import { useState, type ReactNode } from 'react'
import type { Said } from '../api'
import { decimal, t } from '../i18n'

export const say = (x: Said) => typeof x === 'string' ? x : t(x.en, x.ca)
/** A figure in few characters: four significant digits, all of them for a whole number. */
export const num = (v: number) => decimal(String(Number.isInteger(v) ? v : Number(v.toPrecision(4))).replace(/-/g, '−'))
/** A cell of a table. A null is a gap, said in words to whoever does not see the dash. */
export const cell = (v: Said | number | null | undefined) => v === null || v === undefined ? <><span aria-hidden>—</span><span className="sr">{t('no value', 'sense valor')}</span></>
  : typeof v === 'number' ? num(v) : say(v)

export const Title = ({ title, other }: { title?: Said; other?: string }) => title || other ? <h3 className="view-title">{title ? say(title) : other}</h3> : null

/** How each series of a chart is drawn: colour and dashes together, so that no colour stands alone. */
const STYLES = [['--ink', ''], ['--c0', '7 3'], ['--c1', '2 3'], ['--ink-2', '10 3 2 3'], ['--ink', '14 4'], ['--c0', '2 2'], ['--c1', '9 3'], ['--ink-2', '5 2 1 2 1 2']]
export const stroke = (i: number) => ({ stroke: `var(${STYLES[i % 8][0]})`, strokeDasharray: STYLES[i % 8][1] || undefined })

export function Key({ series, before, threshold }: { series: Said[]; before?: string; threshold?: number | null }) {
  const line = (style: object, className = 'series') => <svg width="28" height="8" aria-hidden><path d="M0 4H28" className={className} style={style} /></svg>
  return (
    <ul className="legend plot-legend">
      {series.map((name, i) => <li key={i}>{line(stroke(i))}{say(name)}</li>)}
      {before && <li>{line(stroke(0), 'series before')}{t(`Thin line: ${before}`, `Línia fina: ${before}`)}</li>}
      {threshold != null && <li>{line({}, 'threshold')}{t('Threshold', 'Llindar')} {num(threshold)}</li>}
    </ul>
  )
}

/** A table that scrolls inside itself and can be scrolled with the keyboard. */
export const Scroll = ({ name, children }: { name: string; children: ReactNode }) => <div className="scroll view-scroll" role="region" aria-label={name} tabIndex={0}>{children}</div>

const PAGE = 100
/** The figures of a chart, folded. Nothing of them is built until they are asked for, and then by pages. */
export function Figures({ name, columns, rows, row }: { name: string; columns: string[]; rows: number; row: (i: number) => (number | string | null | undefined)[] }) {
  const [open, setOpen] = useState(false)
  const [shown, setShown] = useState(PAGE)
  return (
    <details className="figures" onToggle={e => setOpen(e.currentTarget.open)}>
      <summary>{t('Figures', 'Xifres')}<span className="sr">: {name}</span></summary>
      {open && <>
        <Scroll name={name}>
          <table className="view-table">
            <thead><tr>{columns.map((c, i) => <th scope="col" key={i}>{c}</th>)}</tr></thead>
            <tbody>
              {Array.from({ length: Math.min(rows, shown) }, (_, i) => {
                const [head, ...rest] = row(i)
                return <tr key={i}><th scope="row">{cell(head)}</th>{rest.map((v, j) => <td key={j}>{cell(v)}</td>)}</tr>
              })}
            </tbody>
          </table>
        </Scroll>
        {shown < rows && <button className="link" onClick={() => setShown(shown + 5 * PAGE)}>{t(`Show more (${shown} of ${rows})`, `Mostra'n més (${shown} de ${rows})`)}</button>}
      </>}
    </details>
  )
}
