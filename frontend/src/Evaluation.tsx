import { TriangleAlert } from 'lucide-react'
import type { Parts, Version } from './api'
import { familyOf, type PanelProps } from './families'
import { t } from './i18n'
import { de } from './model'
import { marginNote, partsText } from './Steps'

interface Props extends PanelProps {
  title: string; options: Version[]; choice: string; auto: string | null; onChoice: (id: string) => void; stale: boolean; pending: boolean; parts?: Parts
}

export default function Evaluation({ model, title, now, ref_, options, choice, auto, onChoice, stale, pending, parts }: Props) {
  const { Panel } = familyOf(model)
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
      {parts && <div className="parts"><p>{partsText(parts)}</p><p className="muted small">{marginNote()}</p></div>}
      <Panel model={model} now={now} ref_={ref_} />
    </aside>
  )
}
