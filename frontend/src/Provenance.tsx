import type { Effort, Proposal } from './api'
import { t } from './i18n'
import { Steps } from './Steps'

export const effortName = (e: Effort) =>
  ({ low: t('Low', 'Baix'), medium: t('Medium', 'Mitjà'), high: t('High', 'Alt'), xhigh: t('Very high', 'Molt alt'), max: t('Max', 'Màxim') })[e]

export function Provenance({ p, title }: { p: Proposal; title?: string }) {
  return (
    <details className="provenance">
      <summary>{title ?? t(`Proposal by ${p.model}, via ${p.provider}`, `Proposta de ${p.model}, via ${p.provider}`)}</summary>
      <dl><dt>{t('Goal', 'Objectiu')}</dt><dd>{p.goal || t('No instruction', 'Sense indicació')}</dd><dt>{t("LLM's summary", "Resum de l'LLM")}</dt><dd>{p.summary || t('No summary', 'Sense resum')}</dd><dt>Effort</dt><dd>{p.effort ? effortName(p.effort) : t('Default', 'Per defecte')}</dd>{p.protocol && <><dt>Protocol</dt><dd>{p.protocol.name}</dd></>}<dt>{t('Sent to', 'Enviat a')}</dt><dd>{p.url}</dd></dl>
      {p.protocol?.files && <details>
        <summary>{t('Saved copy of the protocol', 'Còpia desada del protocol')}</summary>
        {Object.entries(p.protocol.files).map(([name, text]) => <div key={name}><h3>{name}</h3><pre tabIndex={0} aria-label={name}>{text}</pre></div>)}
      </details>}
      {p.system && <details>
        <summary>{t('Instructions it received', 'Instruccions que ha rebut')}</summary>
        <pre tabIndex={0}>{p.system}</pre>
      </details>}
      <h3>{t('Data it received', 'Dades que ha rebut')}</h3>
      <pre tabIndex={0}>{p.sent}</pre>
      {p.tools && <>
        <h3>{t('Queries and trials', 'Consultes i proves')}</h3>
        <Steps steps={p.steps ?? []} budget={p.tools} />
      </>}
      {p.reply && <>
        <h3>{t("LLM's reply", "Resposta de l'LLM")}</h3>
        <pre tabIndex={0}>{p.reply}</pre>
      </>}
    </details>
  )
}
