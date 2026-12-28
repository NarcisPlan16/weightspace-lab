"""Common core: models, patches and versions. It knows nothing about any particular family."""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from collections.abc import Callable, Collection
from contextlib import suppress
from pathlib import Path
from typing import Any

import torch

from . import __version__, matrices, measures, package
from .adapters import Adapter, State
from .edits import apply_ops, check_op, covers, fixed, own
from .generic import Home, open_model
from .i18n import tr
from .package import RESERVED  # noqa: F401  (the names of protocols leave them out too)
from .problem import Problem
from .results import Result, told

ORIGINAL = "original"
# Of a saved version: 2 has operations, 3 whole matrices, 4 its trace, 5 results in the common shape (`results.py`) and 6 changes to
# parameters of more than two dimensions. A version only says 6 if it has them, so that older applications can open the others.
FORMAT = 6
STEP = ("id", "name", "created", "changes", "ops", "excluded")  # What the trace keeps of each earlier version.


def drain(steps, tick: Callable[[float], None] | None = None) -> dict[str, Any]:
    """The result of a measurement. `tick` is told its progress and may raise to give it up: closing it is what stops it."""
    try:
        while True:
            try:
                progress = next(steps)
            except StopIteration as end:
                return end.value
            if tick:
                tick(progress)
    finally:
        steps.close()


def check_changes(state: State, changes: list[dict[str, Any]], locked: Collection[str] = ()) -> list[dict[str, Any]]:
    """Validates a patch and adds each previous value, read from the model."""
    seen, out = set(), []
    for n, c in enumerate(changes, 1):
        name, index, value = c.get("param"), c.get("index"), c.get("after")
        if name not in state:
            raise Problem(f"Change {n}: there is no parameter “{name}”.", f"Canvi {n}: no existeix cap paràmetre «{name}».", 422)
        if why := fixed(state, name, locked):
            raise Problem(f"Change {n}: {why[0]}", f"Canvi {n}: {why[1]}", 422)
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
    new = dict(state)
    for c in changes:
        own(new, state, c["param"])[tuple(c["index"])] = c["after"]
    return new


def check_ops(state: State, ops: list[dict[str, Any]], locked: Collection[str] = ()) -> list[dict[str, Any]]:
    return [check_op(state, op, n, locked) for n, op in enumerate(ops, 1)]


def resolve(base: State, ops: list[dict[str, Any]], changes: list[dict[str, Any]], excluded: list[dict[str, Any]] = ()) -> State:
    """The weights of a patch, the same way on every path: the operations in order, then the discarded weights
    back to their value in the base, then the changes weight by weight. The base is not modified."""
    new = apply_ops(base, ops)
    for c in excluded:
        own(new, base, c["param"])[tuple(c["index"])] = base[c["param"]][tuple(c["index"])]
    return apply(new, changes) if changes else new


def save_model(models: Path, versions: Path, name: str, blob: dict[str, Any]) -> str:
    """Saves a new model. It never replaces one."""
    name = package.check_name(models, versions, name)
    tmp = models / f"{name}.tmp"
    torch.save(blob, tmp)
    os.replace(tmp, models / f"{name}.pt")
    return name


class Workspace:
    """A loaded model: the original untouched and the saved versions kept apart."""

    def __init__(self, model_path: Path, root: Path, drafts: matrices.Drafts | None = None, name: str | None = None,
                 card: Path | None = None, home: Home | None = None):
        """`model_path` is the file of weights. `card` is where its card is, or would be. `home` is what a model needs to be
        run and measured."""
        self.name = name or model_path.stem
        self.card_path = card or model_path.with_name(f"{self.name}.toml")
        with model_path.open("rb") as f:
            self.sha = hashlib.file_digest(f, "sha256").hexdigest()
        self.dir = root / self.name
        self.adapter: Adapter = open_model(model_path, self.card_path, self.name, home, self.sha, self.dir / "info.json")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.matrices = self.dir / "matrices"
        matrices.register(self.matrices)
        self.drafts = drafts or matrices.Drafts(root.parent / "drafts")
        self.lock, self.top = threading.Lock(), 0
        self.halves: dict[tuple[str, str, str], Result] = {}  # Of versions, measured for an LLM: see `context.measure_half`.
        self._read: dict[str, tuple[tuple[int, int, int], list[measures.Record]]] = {}  # Of each file of measures, as it was.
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
        """Nothing if the model cannot be measured, or if that takes its time."""
        if not self.adapter.can.measure or self.adapter.can.on_demand:
            return {}
        return {s: drain(self.adapter.evaluate(state, s)) for s in ("val", "test")}

    def version(self, vid: str) -> dict[str, Any]:
        if vid not in self.versions:
            raise Problem(f"There is no version “{vid}”.", f"No existeix la versió «{vid}».", 404)
        return self.versions[vid]

    def current(self, key: str) -> bool:
        """Whether what has this key was measured with the network and the evaluation of now."""
        if not hasattr(self.adapter, "measured_with"):
            return True
        now = self.adapter.measured_with
        return now is not None and key == measures.key_of(now)

    def fresh(self, result: Result | None) -> bool:
        """Results from before 0.4.0 do not say what they were measured with, and count as of now."""
        return not result or "measured_with" not in result or self.current(measures.key_of(result["measured_with"]))

    def _records(self, vid: str) -> list[measures.Record]:
        path = measures.file(self.dir, vid)
        try:
            with self.lock:  # Asked for every version each time the model is shown: a file that has not changed is read once.
                found = path.stat()
                now = (found.st_mtime_ns, found.st_size, found.st_ino)
                if vid not in self._read or self._read[vid][0] != now:
                    self._read[vid] = now, measures.read(path)[0]
                records = self._read[vid][1]
        except OSError:
            return []
        return [r for r in records if r.get("model_sha256") == self.sha]

    def evaluation(self, vid: str) -> dict[str, Result]:
        """The results of now of a version, in the shape of now: those it was saved with and those measured later."""
        out = {s: r if "metrics" in r else self.adapter.upgrade(r) for s, r in self.version(vid)["evaluation"].items() if self.fresh(r)}
        for r in self._records(vid):
            if r["kind"] != measures.OUTSIDE and self.current(r["key"]):
                out.update(r["evaluation"])
        return out

    def others(self, vid: str) -> list[dict[str, Any]]:
        """What was measured with something else, or outside: the newest first."""
        v = self.version(vid)
        out = [r for r in reversed(self._records(vid)) if r["kind"] == measures.OUTSIDE or not self.current(r["key"])]
        out = [{**r, "evaluation": dict(r["evaluation"])} for r in out]  # A copy: what was read is kept.
        found = {r["key"]: r for r in out}
        for split, result in v["evaluation"].items():
            if self.fresh(result):
                continue
            key = measures.key_of(result["measured_with"])
            if key not in found:
                found[key] = {"key": key, "kind": "old", "name": "", "created": v["created"] or "", "metrics": [], "evaluation": {}}
                out.append(found[key])
            record = found[key]
            record["evaluation"].setdefault(split, result)
            if record["kind"] == "old":  # Its file has no definitions: those of now name the figures they share.
                have = {m["id"] for m in record["metrics"]}
                missing = [k for k in result.get("metrics", {}) if k not in have]
                record["metrics"] = [*record["metrics"], *measures.defined(self.adapter, missing)]
        return [{**{k: x for k, x in r.items() if k != "model_sha256"}, "metrics": told(r["metrics"]),
                 "kind": measures.OUTSIDE if r["kind"] == measures.OUTSIDE else "old"} for r in out]

    def _keep(self, vid: str, record: dict[str, Any]) -> None:
        with self.lock:
            self.version(vid)  # It may have been deleted meanwhile.
            new = {**record, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "model_sha256": self.sha}
            self._read.pop(vid, None)
            measures.change(measures.file(self.dir, vid), lambda records: measures.merged(records, new))

    def record(self, vid: str, split: str, result: Result, metrics: list[dict[str, Any]] | None = None) -> None:
        """Keeps a measurement made here. `metrics` are their definitions when it was made."""
        key = measures.key_of(result.get("measured_with") or getattr(self.adapter, "measured_with", None))
        self._keep(vid, {"key": key, "kind": "current", "name": getattr(self.adapter, "measured_name", ""),
                         "metrics": measures.definitions(self.adapter) if metrics is None else metrics, "evaluation": {split: result}})

    def outside(self, vid: str, name: str, results: dict[str, Result], metrics: list[dict[str, Any]]) -> None:
        """Keeps what was measured outside the application. The same name adds to what it already brought."""
        self._keep(vid, {"key": measures.outside_key(name), "kind": measures.OUTSIDE, "name": name, "metrics": metrics, "evaluation": results})

    def remove_outside(self, vid: str, key: str) -> None:
        def without(records: list[measures.Record]) -> list[measures.Record]:
            kept = [r for r in records if (r["key"], r["kind"]) != (key, measures.OUTSIDE)]
            if len(kept) == len(records):
                raise Problem("This version has no such results.", "Aquesta versió no té aquests resultats.", 404)
            return kept

        with self.lock:
            self.version(vid)
            self._read.pop(vid, None)
            measures.change(measures.file(self.dir, vid), without)

    def val(self, vid: str, tick: Callable[[float], None] | None = None) -> Result:
        """The result of now on validation: measured, and kept, if there is none."""
        if found := self.evaluation(vid).get("val"):
            return found
        metrics = measures.definitions(self.adapter)
        result = drain(self.adapter.evaluate(self.state(vid), "val"), tick)
        with suppress(Problem):  # It has been measured all the same.
            self.record(vid, "val", result, metrics)
        return result

    def trace(self, vid: str) -> list[dict[str, Any]]:
        """Every step from the original to a version, with it. Versions from before the trace follow their parents."""
        v = self.version(vid)
        if v["parent"] is None:
            return []
        return [*(v["trace"] if "trace" in v else self.trace(v["parent"])), {k: v[k] for k in STEP if k in v}]

    def _rebuild(self, steps: list[dict[str, Any]]) -> State:
        state = self.adapter.state
        for s in steps:
            state = resolve(state, s.get("ops", []), s["changes"], s.get("excluded", []))
        return state

    def state(self, vid: str) -> State:
        return self._rebuild(self.trace(vid))

    def _write(self, v: dict[str, Any]) -> None:
        tmp = self.dir / f"{v['id']}.tmp"
        tmp.write_text(json.dumps(v, ensure_ascii=False), "utf-8")
        matrices.replace(tmp, self.dir / f"{v['id']}.json")
        self.versions[v["id"]] = v

    def _last(self) -> int:
        """The highest number ever used: the one of a deleted version is not given to another."""
        try:
            self.top = max(self.top, int(json.loads((self.dir / "last.json").read_text("utf-8"))["last"]))
        except (FileNotFoundError, ValueError, TypeError, KeyError):
            pass
        except OSError:
            raise Problem("The file last.json of the versions could not be read. Try again.",
                          "No s'ha pogut llegir el fitxer last.json de les versions. Torna-ho a provar.", 409) from None
        self.top = max([self.top, *(int(s["id"][1:]) for v in list(self.versions.values()) if v["parent"] for s in (v, *v.get("trace", [])))])
        return self.top

    def _files(self) -> dict[str, int]:
        return {p.stem: p.stat().st_size for p in self.matrices.glob("*.pt")} if self.matrices.is_dir() else {}

    def _chain(self, vid: str) -> tuple[list[dict[str, Any]], bool]:
        """The trace as far as it can be followed, and whether it is whole: somebody may have taken away an earlier file."""
        out, v = [], self.versions[vid]
        while v["parent"] is not None:
            out.insert(0, {k: v[k] for k in STEP if k in v})
            if "trace" in v:
                return [*v["trace"], *out], True
            if v["parent"] not in self.versions:
                return out, False
            v = self.versions[v["parent"]]
        return out, True

    def _needed(self, ids: set[str]) -> set[str]:
        """The matrices of these versions, with those of the steps they come from."""
        return {r for k in ids for s in self._chain(k)[0] for r in matrices.refs_of(s.get("ops", []))}

    def _heirs(self, ids: set[str]) -> dict[str, dict[str, Any]]:
        """The versions that come from these and stay, as they will be: with their trace, if they did not have it."""
        out = {}
        for k, v in self.versions.items():
            steps, complete = self._chain(k)
            if k in ids or k == ORIGINAL or not any(s["id"] in ids for s in steps[:-1]):
                continue
            if not complete:
                raise Problem(f"“{v['name']}” comes from a version whose file is missing. Restore it before deleting the others.",
                              f"«{v['name']}» ve d'una versió que no té el fitxer. Recupera'l abans d'esborrar les altres.", 409)
            # Nothing else in the file changes.
            out[k] = v if "trace" in v else {**v, "trace": steps[:-1], "format": max(4, v.get("format", 1))}
        return out

    def _size(self) -> int:
        return (sum(p.stat().st_size for p in self.dir.glob("v*.json")) + sum(p.stat().st_size for p in self.dir.glob("measures/v*.json"))
                + sum(self._files().values()))

    def deletion(self, ids: set[str]) -> dict[str, Any]:
        """What deleting these versions would free, and what would stay because of others."""
        ids = {k for k in ids if k in self.versions and k != ORIGINAL}
        heirs, held = self._heirs(ids), self.drafts.protected()
        files, kept = self._files(), self._needed(set(self.versions) - ids)
        own = self._needed(ids)
        size = sum((self.dir / f"{k}.json").stat().st_size + measures.size(self.dir, k) for k in ids)
        # The trace that some get now also takes space.
        size -= sum(len(json.dumps(v, ensure_ascii=False).encode()) - (self.dir / f"{k}.json").stat().st_size
                    for k, v in heirs.items() if v is not self.versions[k])
        return {"count": len(ids), "bytes": max(0, size + sum(n for r, n in files.items() if r in own - kept - held)),
                "kept_bytes": sum(n for r, n in files.items() if r in own & (kept | held)), "children": [v["name"] for v in heirs.values()]}

    def delete(self, ids: set[str]) -> dict[str, Any]:
        """Deletes versions. Those that come from them stay whole: they get their trace first, if they did not have it."""
        with self.lock:
            ids = {k for k in ids if k in self.versions and k != ORIGINAL}
            plan, before = self.deletion(ids), self._size()
            held = self.drafts.protected()
            back = sum(n for r, n in self._files().items() if r in (self._needed(ids) - self._needed(set(self.versions) - ids)) & held)
            try:
                for k, new in self._heirs(ids).items():
                    if new is self.versions[k]:
                        continue
                    was, will = self.state(k), self._rebuild([*json.loads(json.dumps(new["trace"])), self._chain(k)[0][-1]])
                    # By content too: NaN is not equal to itself.
                    if not all(was[p] is will[p] or torch.equal(was[p], will[p]) or matrices.digest(was[p]) == matrices.digest(will[p])
                               for p in was):
                        raise Problem(f"“{new['name']}” would change without the version it comes from. Nothing was deleted.",
                                      f"«{new['name']}» canviaria sense la versió d'on ve. No s'ha esborrat res.", 409)
                    self._write(new)
                last = self.dir / "last.tmp"
                last.write_text(json.dumps({"last": self._last()}), "utf-8")
                matrices.replace(last, self.dir / "last.json")
                for k in sorted(ids, key=lambda k: -int(k[1:])):
                    matrices.remove(self.dir / f"{k}.json")
                    del self.versions[k]
                    self._read.pop(k, None)
                    with suppress(OSError):  # A number is not given again: what stays behind harms nobody.
                        matrices.remove(measures.file(self.dir, k))
            except OSError:
                raise Problem("Some version could not be deleted: its file is in use or cannot be changed. Those that are still in the list are whole.",
                              "Alguna versió no s'ha pogut esborrar: el fitxer està en ús o no es pot canviar. Les que continuen a la llista estan senceres.",
                              409) from None
            finally:
                self._sweep()
            return {**plan, "bytes": max(0, before - self._size() - back)}

    def _sweep(self) -> None:
        """Lets go of the matrices that no version needs, also those that an earlier attempt left behind."""
        if all(self._chain(k)[1] for k in self.versions):
            for ref in set(self._files()) - self._needed(set(self.versions)):
                self.drafts.take(ref, self.matrices)

    def save(self, base: str, changes: list[dict[str, Any]], name: str, val: dict[str, Any] | None,
             provenance: list[dict[str, Any]], ops: list[dict[str, Any]] = (),
             excluded: list[dict[str, Any]] = (), metrics: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """`val` is its result on validation, if it was measured, and `metrics` the definitions there were then."""
        whole = {ref: matrices.load(ref) for ref in matrices.refs_of(ops)}
        state = resolve(self.state(base), ops, changes, excluded)
        # Only a discarded weight that an operation touches is needed to rebuild the weights.
        held = [{"param": c["param"], "index": c["index"]} for c in excluded
                if any(covers(op, c["param"], c["index"]) for op in ops)]
        results: dict[str, Any] = {}
        if self.adapter.can.measure and not self.adapter.can.on_demand:
            results = {"val": val, "test": drain(self.adapter.evaluate(state, "test"))}
        elif self.adapter.can.measure and val:
            results = {"val": val}
        with self.lock:
            n = self._last() + 1
            before = self.trace(base)
            v = {"id": f"v{n}", "name": name.strip() or tr(f"Version {n}", f"Versió {n}"), "parent": base,
                 "changes": changes, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                 "model_sha256": self.sha, "app_version": __version__, "provenance": provenance,
                 "evaluation": results}
            touched = [x["param"] for s in (*before, {"changes": changes, "ops": ops}) for x in (*s["changes"], *s.get("ops", []))]
            v["format"] = FORMAT if any(state[p].dim() > 2 for p in touched) else 5
            for ref, t in whole.items():  # Before the version that needs them.
                matrices.write(self.matrices, ref, t)
            if ops:
                v.update(ops=list(ops), excluded=held)
            if before:
                v.update(trace=before)
            self._write(v)
        for ref in whole:
            self.drafts.drop(ref)
        if self.adapter.can.on_demand and "val" in results:
            with suppress(Problem):  # The version is saved, and its file has the result.
                self.record(v["id"], "val", val, metrics)
        return v

    def export(self, vid: str, path: Path, data: bool = False) -> None:
        """A model file made by the adapter. It can be opened again from the models folder; one without data,
        only if the family's loader accepts it. A model opened from any file of weights gives a package to import, with the data
        of its evaluation if `data`."""
        v = self.version(vid)
        if hasattr(self.adapter, "pack"):
            self.adapter.pack(self.state(vid), path, data)
            return
        # The origin holds results of the original weights: a changed version cannot inherit them.
        origin = self.adapter.origin if vid == ORIGINAL else None
        note = tr(f"Exported from “{self.name}”, {v['name']}.", f"Exportat de «{self.name}», {v['name']}.")
        blob = self.adapter.export(self.state(vid), note, origin)
        blob["exported"] = {"model": self.name, "model_sha256": self.sha, "version": vid, "version_name": v["name"],
                            "app_version": __version__, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        torch.save(blob, path)
