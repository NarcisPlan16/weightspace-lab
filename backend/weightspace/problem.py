class Problem(Exception):
    """Un error que s'explica a l'usuari tal com és."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message, self.status = message, status
