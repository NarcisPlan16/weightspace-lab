import type { Effort, Proposal } from './api'

export const EFFORT: Record<Effort, string> = { low: 'Baix', medium: 'Mitjà', high: 'Alt', xhigh: 'Molt alt', max: 'Màxim' }

export function Provenance({ p, title }: { p: Proposal; title?: string }) {
  return (
    <details className="provenance">
      <summary>{title ?? `Proposta de ${p.model}, via ${p.provider}`}</summary>
      <dl><dt>Objectiu</dt><dd>{p.goal || 'Sense indicació'}</dd><dt>Resum de l'LLM</dt><dd>{p.summary || 'Sense resum'}</dd><dt>Effort</dt><dd>{p.effort ? EFFORT[p.effort] : 'Per defecte'}</dd><dt>Enviat a</dt><dd>{p.url}</dd></dl>
      <h3>Dades que ha rebut</h3>
      <pre tabIndex={0}>{p.sent}</pre>
      {p.reply && <>
        <h3>Resposta de l'LLM</h3>
        <pre tabIndex={0}>{p.reply}</pre>
      </>}
    </details>
  )
}
