import difflib
from collections.abc import Collection

from .i18n import tr


class Problem(Exception):
    """An error that is shown to the user as it is, in English or Catalan."""

    told: str | None = None  # What an LLM is told instead, when the text may quote data it must not see.

    def __init__(self, en: str, ca: str, status: int = 400):
        super().__init__(en)
        self.en, self.ca, self.status = en, ca, status

    @property
    def message(self) -> str:
        return tr(self.en, self.ca)


def near(word: str, known: Collection[str]) -> tuple[str, str]:
    """What an error says after an unknown word, in both languages: the nearest of the valid ones, or all of them."""
    found = difflib.get_close_matches(word, known, 1)
    return (f" Did you mean “{found[0]}”?", f" Volies dir «{found[0]}»?") if found else (
        f" The valid ones are: {', '.join(known)}.", f" Pots fer servir: {', '.join(known)}.")
