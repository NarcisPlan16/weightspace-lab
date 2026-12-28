import { TriangleAlert } from 'lucide-react'
import type { Parts, Version } from './api'
import { t } from './i18n'
import { de } from './model'
import { marginNote, partsText } from './Steps'
import { Panel, type PanelProps } from './views'

interface Props extends PanelProps {
  title: string; options: Version[]; choice: string; auto: string | null; onChoice: (id: string) => void; stale: boolean; pending: boolean; parts?: Parts
}

export default function Evaluation({ model, title, now, ref_, options, choice, auto, onChoice, stale, pending, parts }: Props) {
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
      {!model.can.measure && <>
        <p><strong>{t('Not measured', 'Sense mesurar')}</strong></p>
        <p className="note">{t('WeightSpace Lab does not run this network yet: it reads and changes its weights, but cannot tell what they give. Versions are saved and compared by their weights.',
          "WeightSpace Lab encara no executa aquesta xarxa: en llegeix i en canvia els pesos, però no pot saber què donen. Les versions es desen i es comparen pels pesos.")}</p>
      </>}
      {stale && <p className="warn" role="status"><TriangleAlert size={16} aria-hidden />{t('Outdated result: the patch has changed since this evaluation.', "Resultat desfasat: la millora ha canviat des d'aquesta avaluació.")}</p>}
      {pending && <p className="note">{t(`The patch has not been evaluated yet. This result is for ${title}.`, `La millora encara no s'ha avaluat. Aquest resultat és ${de(title)}.`)}</p>}
      {parts && <div className="parts"><p>{partsText(parts, model)}</p><p className="muted small">{marginNote(model)}</p></div>}
      {model.can.measure && <Panel model={model} now={now} ref_={ref_} />}
    </aside>
  )
}
