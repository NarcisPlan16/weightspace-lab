import { useEffect, useRef, useState } from 'react'
import { call, run, type ArchLayer, type Model, type Size, type Trained } from './api'
import { t } from './i18n'
import { addArchRound, emptyArch, FREE, makeArchRound, parseSettings, readArchDrafts, readSettings, sigOf, writeArchDrafts, writeSettings, type ArchDraft, type ArchSettings } from './arch'

export interface Training { base: string; id: string; progress: number; text: string }

/** Each version's architecture drafts and their trainings. */
export function useArch(model: Model) {
  const store = `weightspace-arch-${model.sha256}`
  const [drafts, setDrafts] = useState(() => readArchDrafts(localStorage.getItem(store)))
  const [settings, setSettings] = useState<ArchSettings>(readSettings)
  const [job, setJob] = useState<Training | null>(null)
  const now = useRef(drafts)
  now.current = drafts
  useEffect(() => { try { localStorage.setItem(store, writeArchDrafts(drafts)) } catch { /* no storage */ } }, [drafts, store])
  useEffect(() => writeSettings(settings), [settings])
  const empty = emptyArch(model)
  const update = (base: string, f: (d: ArchDraft) => ArchDraft) => setDrafts(ds => ({ ...ds, [base]: f(ds[base] ?? empty) }))

  /** Trains an architecture. The backend reuses the result if it has it. Null if cancelled. */
  const train = async (base: string, layers: ArchLayer[], recipe: Trained['recipe'], text: string, reference: string | null = null, size: Size = FREE, proposal: string | null = null) => {
    setJob({ base, id: '', progress: 0, text })
    try {
      return await run<Trained>(`/models/${model.name}/train`, { layers, size, recipe, reference, proposal },
        id => setJob({ base, id, progress: 0, text }), progress => setJob(j => j && { ...j, progress }))
    } finally { setJob(null) }
  }
  /** Trains the proposal and the reference and records it on the version that asked. */
  const evaluate = async (base: string): Promise<Trained | null> => {
    const d = now.current[base], p = parseSettings(settings)
    if (typeof p === 'string') throw new Error(p)
    if (!d?.proposal) return null
    const { proposal, against } = d
    const reference = await train(base, against.layers, p.recipe, t('Training the reference', 'Entrenant la referència'))
    const trained = reference && await train(base, proposal.layers, p.recipe, t('Training the proposal', 'Entrenant la proposta'), reference.id, FREE, d.chain.at(-1) ?? null)
    if (!reference || !trained) return null
    update(base, x => addArchRound(
      // If another proposal is on screen by now, the result only goes to the list.
      x.proposal && sigOf(x.proposal.layers) === sigOf(proposal.layers) ? { ...x, trained, reference } : x,
      makeArchRound(d, trained, reference, proposal.edits, d.chain, false)))
    return trained
  }
  const save = async (base: string, name: string) => {
    const d = now.current[base]
    try {
      return (await call<{ name: string }>(`/models/${model.name}/architectures`, {
        trained: d.trained!.id, reference: d.reference!.id, version: base, name, objective: d.objective, base: d.base, proposals: d.chain.slice(-200),
      })).name
    } catch (e) {
      // The backend may have restarted: the proposal is kept and has to be trained again.
      if (/Torna a entrenar|Train the architecture again/.test((e as Error).message)) update(base, x => ({ ...x, trained: undefined, reference: undefined, rounds: x.rounds.map(r => ({ ...r, trained: undefined, reference: undefined })) }))
      throw e
    }
  }
  const cancel = () => job?.id ? call(`/jobs/${job.id}/cancel`, undefined, 'POST') : Promise.resolve()
  return { drafts, setDrafts, empty, update, settings, setSettings, job, train, evaluate, save, cancel }
}
export type Arch = ReturnType<typeof useArch>
