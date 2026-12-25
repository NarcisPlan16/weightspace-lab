/** English and Catalan. Every text carries both versions where it is used. */
export type Lang = 'en' | 'ca'
export const LANGUAGES: [Lang, string][] = [['en', 'English'], ['ca', 'Català']]
const STORE = 'weightspace-lang'

/** The one picked before; otherwise Catalan if the browser is in Catalan, and English if not. */
function detect(): Lang {
  try {
    const saved = localStorage.getItem(STORE)
    if (saved === 'en' || saved === 'ca') return saved
  } catch { /* no storage */ }
  return navigator.language?.toLowerCase().startsWith('ca') ? 'ca' : 'en'
}

export let lang: Lang = detect()
export function setLang(l: Lang) {
  lang = l
  try { localStorage.setItem(STORE, l) } catch { /* no storage */ }
}
export const t = <T,>(en: T, ca: T) => lang === 'ca' ? ca : en
/** A name between the quotation marks of the language. */
export const quoted = (s: string) => t(`“${s}”`, `«${s}»`)
/** A number already written with a decimal point, with the separator of the language. */
export const decimal = (s: string) => t(s, s.replace('.', ','))
export const grouped = (n: number) => n.toLocaleString(lang)
