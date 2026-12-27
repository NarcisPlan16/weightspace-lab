"""Common core: models, patches and versions. It knows nothing about any particular family."""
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

from . import __version__, matrices
from .adapters import Adapter, State, load_model
from .edits import apply_ops, check_op, covers
from .i18n import tr
from .problem import Problem

ORIGINAL = "original"
FORMAT = 3  # Of a saved version: 2 has operations and 3, whole matrices.


def drain(steps) -> dict[str, Any]:
    while True:
        try:
            next(steps)
        except StopIteration as end:
            return end.value


def check_changes(state: State, changes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validates a patch and adds each previous value, read from the model."""
    seen, out = set(), []
    for n, c in enumerate(changes, 1):
        name, index, value = c.get("param"), c.get("index"), c.get("after")
        if name not in state:
            raise Problem(f"Change {n}: there is no parameter “{name}”.", f"Canvi {n}: no existeix cap paràmetre «{name}».", 422)
        shape = state[name].shape
        ok = (isinstance(index, list) and len(index) == len(shape)
              and all(type(i) is int and 0 <= i < s for i, s in zip(index, shape)))
        if not ok:
            raise Problem(f"Change {n}: position {index} is outside {name}, of shape {list(shape)}.",
                          f"Canvi {n}: la posició {index} no és dins de {name}, de forma {list(shape)}.", 422)
        # Finite once stored: a large number may not fit in the type of the weights.
        if type(value) not in (int, float) or not math.isfinite(torch.tensor(float(value), dtype=state[name].dtype)):
            raise Problem(f"Change {n}: the value must be a finite number.", f"Canvi {n}: el valor ha de ser un número finit.", 422)
        key = (name, *index)
        if key in seen:
            raise Problem(f"Change {n}: {name}{index} appears more than once.", f"Canvi {n}: {name}{index} surt més d'una vegada.", 422)
        seen.add(key)
        out.append({**c, "after": float(value), "before": float(state[name][tuple(index)])})
    return out


def apply(state: State, changes: list[dict[str, Any]]) -> State:
    new = {k: v.clone() for k, v in state.items()}
    for c in changes:
        new[c["param"]][tuple(c["index"])] = c["after"]
    return new


def check_ops(state: State, ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [check_op(state, op, n) for n, op in enumerate(ops, 1)]


def resolve(base: State, ops: list[dict[str, Any]], changes: list[dict[str, Any]], excluded: list[dict[str, Any]] = ()) -> State:
    """The weights of a patch, the same way on every path: the operations in order, then the discarded weights
    back to their value in the base, then the changes weight by weight. The base is not modified."""
    new = apply_ops(base, ops)
    for c in excluded:
        new[c["param"]][tuple(c["index"])] = base[c["param"]][tuple(c["index"])]
    return apply(new, changes) if changes else new


RESERVED = {"con", "prn", "aux", "nul", *(f"{k}{i}" for k in ("com", "lpt") for i in "123456789¹²³")}


def save_model(models: Path, versions: Path, name: str, blob: dict[str, Any]) -> str:
    """Saves a new model. It never replaces one."""
    name = name.strip(" ")
    if not re.fullmatch(r"\w[\w .\-]{0,59}", name) or name[-1] == "." or name.split(".")[0].strip().lower() in RESERVED:
        raise Problem("The name must be 1 to 60 letters, digits, spaces, dots or hyphens, and cannot start or end with a dot.",
                      "El nom ha de tenir entre 1 i 60 lletres, xifres, espais, punts o guions, i no pot començar ni acabar amb un punt.", 422)
    if name.lower() in {p.stem.lower() for p in models.glob("*.pt")}:
        raise Problem(f"There is already a model called “{name}”. Choose another name.",
                      f"Ja hi ha un model que es diu «{name}». Tria un altre nom.", 409)
    if any((versions / name).glob("v*.json")):
        raise Problem(f"There are saved versions of another model that was called “{name}”. Choose another name.",
                      f"Hi ha versions desades d'un altre model que es deia «{name}». Tria un altre nom.", 409)
    tmp = models / f"{name}.tmp"
    torch.save(blob, tmp)
    os.replace(tmp, models / f"{name}.pt")
    return name


class Workspace:
    """A loaded model: the original untouched and the saved versions kept apart."""

    def __init__(self, model_path: Path, root: Path, drafts: matrices.Drafts | None = None):
        self.name = model_path.stem
        self.sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
        self.adapter: Adapter = load_model(model_path)
        self.dir = root / self.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.matrices = self.dir / "matrices"
        matrices.register(self.matrices)
        self.drafts = drafts or matrices.Drafts(root.parent / "drafts")
        self.lock = threading.Lock()
        self.versions: dict[str, dict[str, Any]] = {ORIGINAL: {
            "id": ORIGINAL, "name": "Original", "parent": None, "changes": [], "created": None,
            "evaluation": self._both(self.adapter.state)}}
        files = sorted(self.dir.glob("v*.json"), key=lambda p: int(p.stem[1:]))
        for f in files:
            v = json.loads(f.read_text("utf-8"))
            if v["model_sha256"] != self.sha:
                raise Problem(f"Version {v['id']} was made with another file of “{self.name}”. "
                              "Restore it or move the versions to another folder.",
                              f"La versió {v['id']} es va fer amb un altre fitxer de «{self.name}». "
                              "Recupera'l o mou les versions a una altra carpeta.", 409)
            if v.get("format", 1) > FORMAT:
                raise Problem(f"Version {v['id']} was saved by a newer WeightSpace Lab. Update the application to open it.",
                              f"La versió {v['id']} es va desar amb un WeightSpace Lab més nou. Actualitza l'aplicació per obrir-la.", 409)
            self.versions[v["id"]] = v

    def _both(self, state: State) -> dict[str, Any]:
        return {s: drain(self.adapter.evaluate(state, s)) for s in ("val", "test")}

    def version(self, vid: str) -> dict[str, Any]:
        if vid not in self.versions:
            raise Problem(f"There is no version “{vid}”.", f"No existeix la versió «{vid}».", 404)
        return self.versions[vid]

    def state(self, vid: str) -> State:
        chain, v = [], self.version(vid)
        while v["parent"]:
            chain.append(v)
            v = self.version(v["parent"])
        state = self.adapter.state
        for v in reversed(chain):
            state = resolve(state, v.get("ops", []), v["changes"], v.get("excluded", []))
        return state

    def save(self, base: str, changes: list[dict[str, Any]], name: str, val: dict[str, Any],
             provenance: list[dict[str, Any]], ops: list[dict[str, Any]] = (),
             excluded: list[dict[str, Any]] = ()) -> dict[str, Any]:
        whole = {ref: matrices.load(ref) for ref in matrices.refs_of(ops)}
        state = resolve(self.state(base), ops, changes, excluded)
        # Only a discarded weight that an operation touches is needed to rebuild the weights.
        held = [{"param": c["param"], "index": c["index"]} for c in excluded
                if any(covers(op, c["param"], c["index"]) for op in ops)]
        test = drain(self.adapter.evaluate(state, "test"))
        with self.lock:
            n = max((int(k[1:]) for k in self.versions if k != ORIGINAL), default=0) + 1
            v = {"id": f"v{n}", "name": name.strip() or tr(f"Version {n}", f"Versió {n}"), "parent": base,
                 "changes": changes, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                 "model_sha256": self.sha, "app_version": __version__, "provenance": provenance,
                 "evaluation": {"val": val, "test": test}}
            for ref, t in whole.items():  # Before the version that needs them.
                matrices.write(self.matrices, ref, t)
            if ops:  # Without them the file is as it always was, and older applications read it right.
                v.update(ops=list(ops), excluded=held, format=3 if any(o["op"] == "matrix" for o in ops) else 2)
            tmp = self.dir / f"v{n}.tmp"
            tmp.write_text(json.dumps(v, ensure_ascii=False), "utf-8")
            os.replace(tmp, self.dir / f"v{n}.json")
            self.versions[v["id"]] = v
        for ref in whole:
            self.drafts.drop(ref)
        return v

    def export(self, vid: str, path: Path) -> None:
        """A model file made by the adapter. It can be opened again from the models folder; one without data,
        only if the family's loader accepts it."""
        v = self.version(vid)
        # The origin holds results of the original weights: a changed version cannot inherit them.
        origin = self.adapter.origin if vid == ORIGINAL else None
        note = tr(f"Exported from “{self.name}”, {v['name']}.", f"Exportat de «{self.name}», {v['name']}.")
        blob = self.adapter.export(self.state(vid), note, origin)
        blob["exported"] = {"model": self.name, "model_sha256": self.sha, "version": vid, "version_name": v["name"],
                            "app_version": __version__, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        torch.save(blob, path)
