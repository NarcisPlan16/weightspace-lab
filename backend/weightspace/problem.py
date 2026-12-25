from .i18n import tr


class Problem(Exception):
    """An error that is shown to the user as it is, in English or Catalan."""

    def __init__(self, en: str, ca: str, status: int = 400):
        super().__init__(en)
        self.en, self.ca, self.status = en, ca, status

    @property
    def message(self) -> str:
        return tr(self.en, self.ca)
