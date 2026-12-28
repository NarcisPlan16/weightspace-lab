"""English and Catalan. Every text carries both versions where it is used; the request picks one."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

LANGUAGES = {"en": "English", "ca": "Catalan"}
DEFAULT = "en"
_lang: ContextVar[str | None] = ContextVar("lang", default=None)


def lang() -> str:
    return _lang.get() or DEFAULT


def tr(en: str, ca: str) -> str:
    return ca if lang() == "ca" else en


def num(n: int) -> str:
    """With the thousands separator of the language."""
    return tr(f"{n:,}", f"{n:,}".replace(",", "."))


def both(make: Callable[[], str]) -> tuple[str, str]:
    """`make` evaluated in English and in Catalan, for a `Problem` built from translated parts."""
    out = []
    for code in LANGUAGES:
        with speak(code):
            out.append(make())
    return out[0], out[1]


@contextmanager
def speak(code: str | None) -> Iterator[None]:
    token = _lang.set(code)
    try:
        yield
    finally:
        _lang.reset(token)


def requested(header: str) -> str | None:
    """The language of an Accept-Language header: its first tag, and English for any other than Catalan."""
    tag = header.split(",")[0].split(";")[0].strip().lower().split("-")[0]
    return None if tag in ("", "*") else "ca" if tag == "ca" else "en"


class Localize:
    """ASGI middleware: the whole request, and the threads it starts with its context, speak its language."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        header = dict(scope["headers"]).get(b"accept-language", b"").decode("latin-1")
        with speak(requested(header)):
            await self.app(scope, receive, send)
