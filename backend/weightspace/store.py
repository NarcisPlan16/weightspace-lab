"""Nucli comú: models, millores i versions. No sap res de cap família concreta."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import torch

from .adapters import MLP2D, Adapter, State
from .problem import Problem

ORIGINAL = "original"
MAX_ABS = 100.0


def drain(steps) -> dict[str, Any]:
    while True:
        try:
            next(steps)
        except StopIteration as end:
            return end.value


def check_changes(state: State, changes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Valida una millora i n'afegeix el valor d'abans, llegit del model."""
    seen, out = set(), []
    for n, c in enumerate(changes, 1):
        name, index, value = c.get("param"), c.get("index"), c.get("after")
        if name not in state:
            raise Problem(f"Canvi {n}: no existeix cap paràmetre «{name}».", 422)
        shape = state[name].shape
        ok = (isinstance(index, list) and len(index) == len(shape)
              and all(type(i) is int and 0 <= i < s for i, s in zip(index, shape)))
        if not ok:
            raise Problem(f"Canvi {n}: la posició {index} no és dins de {name}, de forma {list(shape)}.", 422)
        if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > MAX_ABS:
            raise Problem(f"Canvi {n}: el valor ha de ser un número entre −100 i 100.", 422)
        key = (name, *index)
        if key in seen:
            raise Problem(f"Canvi {n}: {name}{index} surt més d'una vegada.", 422)
        seen.add(key)
        out.append({**c, "after": float(value), "before": float(state[name][tuple(index)])})
    return out


def apply(state: State, changes: list[dict[str, Any]]) -> State:
    new = {k: v.clone() for k, v in state.items()}
    for c in changes:
        new[c["param"]][tuple(c["index"])] = c["after"]
    return new


RESERVED = {"con", "prn", "aux", "nul", *(f"{k}{i}" for k in ("com", "lpt") for i in "123456789¹²³")}


def save_model(models: Path, versions: Path, name: str, blob: dict[str, Any]) -> str:
    """Desa un model nou. No en substitueix mai cap."""
    name = name.strip(" ")
    if not re.fullmatch(r"\w[\w .\-]{0,59}", name) or name[-1] == "." or name.split(".")[0].strip().lower() in RESERVED:
        raise Problem("El nom ha de tenir entre 1 i 60 lletres, xifres, espais, punts o guions, i no pot començar ni acabar amb un punt.", 422)
    if name.lower() in {p.stem.lower() for p in models.glob("*.pt")}:
        raise Problem(f"Ja hi ha un model que es diu «{name}». Tria un altre nom.", 409)
    if any((versions / name).glob("v*.json")):
        raise Problem(f"Hi ha versions desades d'un altre model que es deia «{name}». Tria un altre nom.", 409)
    tmp = models / f"{name}.tmp"
    torch.save(blob, tmp)
    os.replace(tmp, models / f"{name}.pt")
    return name


class Workspace:
    """Un model carregat, l'original intacte i les versions desades a part."""

    def __init__(self, model_path: Path, root: Path):
        self.name = model_path.stem
        self.sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
        self.adapter: Adapter = MLP2D.load(model_path)
        self.dir = root / self.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.versions: dict[str, dict[str, Any]] = {ORIGINAL: {
            "id": ORIGINAL, "name": "Original", "parent": None, "changes": [], "created": None,
            "evaluation": self._both(self.adapter.state)}}
        files = sorted(self.dir.glob("v*.json"), key=lambda p: int(p.stem[1:]))
        for f in files:
            v = json.loads(f.read_text("utf-8"))
            if v["model_sha256"] != self.sha:
                raise Problem(f"La versió {v['id']} es va fer amb un altre fitxer de «{self.name}». "
                              "Recupera'l o mou les versions a una altra carpeta.", 409)
            self.versions[v["id"]] = v

    def _both(self, state: State) -> dict[str, Any]:
        return {s: drain(self.adapter.evaluate(state, s)) for s in ("val", "test")}

    def version(self, vid: str) -> dict[str, Any]:
        if vid not in self.versions:
            raise Problem(f"No existeix la versió «{vid}».", 404)
        return self.versions[vid]

    def state(self, vid: str) -> State:
        chain, v = [], self.version(vid)
        while v["parent"]:
            chain.append(v["changes"])
            v = self.version(v["parent"])
        state = self.adapter.state
        for changes in reversed(chain):
            state = apply(state, changes)
        return state

    def save(self, base: str, changes: list[dict[str, Any]], name: str, val: dict[str, Any],
             provenance: list[dict[str, Any]]) -> dict[str, Any]:
        state = apply(self.state(base), changes)
        test = drain(self.adapter.evaluate(state, "test"))
        with self.lock:
            n = max((int(k[1:]) for k in self.versions if k != ORIGINAL), default=0) + 1
            v = {"id": f"v{n}", "name": name.strip() or f"Versió {n}", "parent": base,
                 "changes": changes, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                 "model_sha256": self.sha, "provenance": provenance,
                 "evaluation": {"val": val, "test": test}}
            tmp = self.dir / f"v{n}.tmp"
            tmp.write_text(json.dumps(v, ensure_ascii=False), "utf-8")
            os.replace(tmp, self.dir / f"v{n}.json")
            self.versions[v["id"]] = v
        return v

    def export(self, vid: str, path: Path) -> None:
        """Un model complet, amb les dades, que es pot tornar a obrir copiant-lo a la carpeta de models."""
        v = self.version(vid)
        # L'origen són els resultats dels pesos originals: una versió canviada no els pot heretar.
        origin = self.adapter.origin if vid == ORIGINAL else None
        blob = self.adapter.with_network(self.adapter.layers, self.state(vid), f"Exportat de «{self.name}», {v['name']}.", origin)
        blob["exported"] = {"model": self.name, "model_sha256": self.sha, "version": vid, "version_name": v["name"],
                            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        torch.save(blob, path)
