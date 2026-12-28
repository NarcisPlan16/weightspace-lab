"""The servers that the user has let a model's weights be sent to: `data/allowed.json`, by the weights and the address."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from .problem import Problem


class Allowed:
    def __init__(self, path: Path):
        self.path, self._lock = path, threading.Lock()

    def _read(self) -> list:
        try:
            found = json.loads(self.path.read_text("utf-8"))
        except (OSError, ValueError):
            return []  # Nothing is allowed by a file that cannot be read.
        return found if isinstance(found, list) else []

    def has(self, sha: str, url: str) -> bool:
        return {"sha": sha, "url": url} in self._read()

    def add(self, sha: str, url: str) -> None:
        with self._lock:
            found = self._read()
            if {"sha": sha, "url": url} in found:
                return
            tmp = self.path.with_suffix(".tmp")
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_text(json.dumps([*found, {"sha": sha, "url": url}]), "utf-8")
                os.replace(tmp, self.path)
            except OSError:
                raise Problem(f"The permission could not be written in {self.path}. Check the folder and try again.",
                              f"No s'ha pogut escriure el permís a {self.path}. Revisa la carpeta i torna-ho a provar.", 409) from None
