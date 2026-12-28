"""The examples a network is measured with: a file (.npz, .csv, .pt) or what an `evaluation.py` loads.

Arrays: `x`, and optionally `y`, `group` (examples that belong together) and `split` ("val" or "test" for each one); or the
same with the split as a suffix, `x_val`, `y_test`… The two splits are kept apart from the start, so whoever is given the
examples of validation has no way to reach those of the test."""
from __future__ import annotations

import csv
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .problem import Problem, near

SPLITS = ("val", "test")
PARTS = ("explore", "confirm")
MAIN = ("x", "y", "group", "split")
STRATA = 20  # With no more classes than these, each half of validation gets its share of every one.


@dataclass
class Data:
    """What an evaluation gets: only the examples of the split and part asked for."""
    x: torch.Tensor
    y: torch.Tensor | None
    group: list | None
    ids: list[int]  # Position in the split.
    extra: dict[str, Any] = field(default_factory=dict)  # Other arrays of the file with one row per example.

    def __getitem__(self, name: str) -> Any:
        return self.extra[name]


def _wrong(en: str, ca: str) -> Problem:
    return Problem(f"The data: {en}", f"Les dades: {ca}", 422)


def _array(name: str, value: Any) -> torch.Tensor | np.ndarray:
    """Numbers as a tensor (float32 or int64, booleans as they are) and texts as a NumPy array."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.dtype.is_complex:
            raise _wrong(f"“{name}” has complex numbers.", f"«{name}» té números complexos.")
        return value.float() if value.is_floating_point() else value if value.dtype == torch.bool else value.long()
    try:
        a = np.asarray(value)
    except ValueError:
        raise _wrong(f"the rows of “{name}” have different sizes.", f"les files de «{name}» tenen mides diferents.") from None
    if a.dtype.kind == "f":
        return torch.from_numpy(np.array(a, np.float32))
    if a.dtype.kind in "iu":
        return torch.from_numpy(np.array(a, np.int64))
    if a.dtype.kind == "b":
        return torch.from_numpy(np.array(a))
    if a.dtype.kind in "US":
        return a.astype(str)
    raise _wrong(f"“{name}” must be numbers or texts, not {a.dtype}.", f"«{name}» han de ser números o textos, no {a.dtype}.")


def _rows(name: str, a: Any) -> int:
    if a.ndim == 0:
        raise _wrong(f"“{name}” must have one row per example, and it is a single value.",
                     f"«{name}» ha de tenir una fila per exemple, i és un sol valor.")
    return len(a)


def _as_long_as(name: str, a: Any, n: int, x: str) -> None:
    if _rows(name, a) != n:
        raise _wrong(f"“{name}” has {len(a)} rows and “{x}” has {n}: there must be one for each example.",
                     f"«{name}» té {len(a)} files i «{x}» en té {n}: n'hi ha d'haver una per exemple.")


class Dataset:
    def __init__(self, arrays: dict[str, Any]):
        if not isinstance(arrays, dict):
            raise _wrong(f"they must be a dictionary of arrays, not {type(arrays).__name__}.",
                         f"han de ser un diccionari de taules, no {type(arrays).__name__}.")
        arrays = {str(k): v for k, v in arrays.items() if v is not None}
        self.notes: list[dict[str, str]] = []
        self.classes: list[str] | None = None  # The names of the classes, when `y` came as texts.
        self._suffixed = False  # Whether an error names an array `x_val` or just `x`.
        named = self._by_split(arrays)
        self._splits: dict[str, dict[str, Any]] = {}
        for split, columns in named.items():
            self._splits[split] = self._checked(split, columns)
        self._same_everywhere()
        self._number_classes()
        self.sizes = {s: len(self._splits[s]["x"]) if s in self._splits else 0 for s in SPLITS}
        if not self.sizes["val"]:
            raise _wrong("there is no validation example.", "no hi ha cap exemple de validació.")
        val = self._splits["val"]
        groups = None if val.get("group") is None else len(set(val["group"].tolist()))
        self.halves = bool(self.sizes["test"]) and (self.sizes["val"] if groups is None else groups) >= 2
        self._say()
        self._parts = self._halve()

    def _by_split(self, arrays: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """The arrays of each split, under their names without suffix."""
        suffixed = {k: k.rsplit("_", 1) for k in arrays if k.endswith(("_val", "_test"))}
        if "x" not in arrays:
            self._suffixed = True
            if not any(name == "x" for name, _ in suffixed.values()):
                raise _wrong(f"there is no “x” (nor “x_val”). There are: {', '.join(arrays) or 'none'}.",
                             f"no hi ha «x» (ni «x_val»). Hi ha: {', '.join(arrays) or 'cap'}.")
            clash = [k for k in MAIN if k in arrays]
            if clash:
                raise _wrong(f"“{clash[0]}” cannot go together with “x_val”: use suffixes for all or for none.",
                             f"«{clash[0]}» no pot anar amb «x_val»: posa sufixos a totes o a cap.")
            out: dict[str, dict[str, Any]] = {}
            for key, (name, split) in suffixed.items():
                out.setdefault(split, {})[name] = _array(key, arrays[key])
            for split, columns in out.items():
                if "x" not in columns:
                    raise _wrong(f"there are arrays ending in “_{split}” but no “x_{split}”.",
                                 f"hi ha taules acabades en «_{split}» però no «x_{split}».")
            return out
        columns = {k: _array(k, v) for k, v in arrays.items()}
        split = columns.pop("split", None)
        if split is None:
            return {"val": columns}
        n = _rows("x", columns["x"])
        _as_long_as("split", split, n, "x")
        if not isinstance(split, np.ndarray) or split.ndim != 1:
            raise _wrong("“split” must say “val” or “test” for each example.", "«split» ha de dir «val» o «test» a cada exemple.")
        split = np.char.strip(split)
        for i, s in enumerate(split.tolist()):
            if s not in SPLITS:
                raise _wrong(f"“split” says “{s}” in row {i} (counting from 0): only “val” and “test” are known.",
                             f"«split» diu «{s}» a la fila {i} (comptant des de 0): només es coneixen «val» i «test».")
        per_row = {k: a for k, a in columns.items() if k in MAIN or (a.ndim and len(a) == n)}
        for k, a in per_row.items():
            _as_long_as(k, a, n, "x")
        return {s: {k: a[_index(a, np.flatnonzero(split == s))] for k, a in per_row.items()} for s in SPLITS if (split == s).any()}

    def _checked(self, split: str, columns: dict[str, Any]) -> dict[str, Any]:
        tail = f"_{split}" if self._suffixed else ""
        x = columns["x"]
        if not isinstance(x, torch.Tensor):
            raise _wrong(f"“x{tail}” must be numbers, not texts.", f"«x{tail}» han de ser números, no textos.")
        n = _rows(f"x{tail}", x)
        out = {"x": x.long() if x.dtype == torch.bool else x}
        if out["x"].ndim == 1:
            out["x"] = out["x"][:, None]
        for name, a in columns.items():
            if name == "x":
                continue
            if name in ("y", "group"):
                _as_long_as(name + tail, a, n, "x" + tail)
            elif not a.ndim or len(a) != n:
                continue  # Not one per example: a constant of the file.
            out[name] = a
        if "group" in out and out["group"].ndim != 1:
            raise _wrong("“group” must have one value per example.", "«group» ha de tenir un valor per exemple.")
        for name in ("x", "y"):
            a = out.get(name)
            if isinstance(a, torch.Tensor) and a.is_floating_point() and not torch.isfinite(a).all():
                row = int((~torch.isfinite(a.reshape(n, -1))).any(1).nonzero()[0])
                raise _wrong(f"“{name}{tail}” has a value that is not finite in row {row} (counting from 0).",
                             f"«{name}{tail}» té un valor que no és finit a la fila {row} (comptant des de 0).")
        return out

    def _same_everywhere(self) -> None:
        if len(self._splits) < 2:
            return
        val, test = self._splits.get("val", {}), self._splits.get("test", {})
        for name in ("y", "group"):
            if (name in val) != (name in test):
                raise _wrong(f"“{name}” is only in one of the two splits.", f"«{name}» només és en una de les dues parts.")
        for name in ("x", "y"):
            if name in val and val[name].shape[1:] != test[name].shape[1:]:
                a, b = tuple(val[name].shape[1:]), tuple(test[name].shape[1:])
                raise _wrong(f"each example of “{name}” has shape {a} in validation and {b} in test.",
                             f"cada exemple de «{name}» té la forma {a} a validació i {b} a test.")

    def _number_classes(self) -> None:
        texts = [c["y"] for c in self._splits.values() if isinstance(c.get("y"), np.ndarray)]
        if not texts:
            return
        if len(texts) < len(self._splits) or any(t.ndim != 1 for t in texts):
            raise _wrong("“y” with texts must have one class per example.", "una «y» amb textos ha de tenir una classe per exemple.")
        self.classes = sorted({str(v) for t in texts for v in t.tolist()})
        number = {c: i for i, c in enumerate(self.classes)}
        for columns in self._splits.values():
            columns["y"] = torch.tensor([number[str(v)] for v in columns["y"].tolist()], dtype=torch.long)

    def _say(self) -> None:
        def note(level: str, en: str, ca: str) -> None:
            self.notes.append({"level": level, "en": en, "ca": ca})

        if not self.sizes["test"]:
            note("warning", "The data does not set a test apart: an improvement measured on validation may not be real.",
                 "Les dades no separen un test: una millora mesurada a validació pot no ser real.")
        val, test = self._splits["val"], self._splits.get("test", {})
        if "group" not in val:
            note("info", "There are no groups: the examples are taken as independent.",
                 "No hi ha grups: els exemples es donen per independents.")
        elif "group" in test and set(val["group"].tolist()) & set(test["group"].tolist()):
            note("warning", "Some group has examples both in validation and in test: the test may not be independent.",
                 "Algun grup té exemples tant a validació com a test: pot ser que el test no sigui independent.")

    def _halve(self) -> dict[str, list[int]]:
        """The two fixed halves of validation."""
        val, n = self._splits["val"], self.sizes["val"]
        gen = torch.Generator().manual_seed(0)
        if "group" in val:
            members: dict[Any, list[int]] = {}
            for i, g in enumerate(val["group"].tolist()):
                members.setdefault(g, []).append(i)
            groups = list(members.values())
            groups = [groups[i] for i in torch.randperm(len(groups), generator=gen).tolist()]
            halves: list[list[int]] = [[], []]
            for ids in sorted(groups, key=len, reverse=True):  # The largest first, each to the smaller half.
                min(halves, key=len).extend(ids)
        else:
            y = val.get("y")
            classes = y.reshape(-1).unique() if y is not None and y.numel() == n else []
            strata = [(y.reshape(-1) == c).nonzero().squeeze(1) for c in classes] if 0 < len(classes) <= STRATA else [torch.arange(n)]
            order = torch.cat([s[torch.randperm(len(s), generator=gen)] for s in strata]).tolist()
            halves = [order[::2], order[1::2]]
        return dict(zip(PARTS, map(sorted, halves)))

    def take(self, split: str, part: str | None = None) -> Data:
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        if part is not None and (split != "val" or part not in PARTS):
            raise ValueError(f"Unknown part of {split}: {part}")
        return self._data(split, self._parts[part] if part else list(range(self.sizes[split])))

    def one(self, split: str, id: int) -> Data:
        if split not in SPLITS or not 0 <= id < self.sizes[split]:
            raise Problem(f"There is no example {id} in “{split}”.", f"A «{split}» no hi ha cap exemple {id}.", 404)
        return self._data(split, [id])

    def _data(self, split: str, ids: list[int]) -> Data:
        columns = self._splits.get(split)
        if not columns:
            raise Problem("There is no test data.", "No hi ha dades de test.", 422)
        # Indexing by a list copies: nothing of the other examples comes along.
        got = {k: a[_index(a, ids)] for k, a in columns.items()}
        group = got.pop("group", None)
        return Data(got.pop("x"), got.pop("y", None), None if group is None else group.tolist(), list(ids), got)


def _index(a: Any, ids: Any) -> Any:
    ids = np.asarray(ids, np.int64)
    return torch.from_numpy(ids.copy()) if isinstance(a, torch.Tensor) else ids


def load(path: Path, targets: Collection[str] = ()) -> dict[str, Any]:
    """The arrays of a data file. Nothing in it is executed."""
    path = Path(path)
    name, kind = path.name, path.suffix.lower()
    if kind not in (".npz", ".csv", ".pt"):
        raise Problem(f"{name}: data must be a .npz, .csv or .pt file.", f"{name}: les dades han de ser un fitxer .npz, .csv o .pt.", 422)
    if not path.is_file():
        raise Problem(f"The data file is not there: {path}. Check the path in the evaluation.",
                      f"No hi ha el fitxer de dades: {path}. Revisa el camí a l'avaluació.", 422)
    try:
        if kind == ".csv":
            return _csv(path, list(targets))
        if kind == ".pt":
            got = torch.load(path, map_location="cpu", weights_only=True)
            if not isinstance(got, dict):
                raise Problem(f"{name} must hold a dictionary of arrays.", f"{name} ha de contenir un diccionari de taules.", 422)
            return got
        with np.load(path, allow_pickle=False) as f:
            return {k: f[k] for k in f.files}
    except Problem:
        raise
    except Exception as e:  # A broken file, or one that needs pickle, which is never used.
        said = f"{type(e).__name__}: {e}"[:300]
        raise Problem(f"{name} could not be read. Arrays of Python objects are not accepted. ({said})",
                      f"No s'ha pogut llegir {name}. No s'accepten taules d'objectes de Python. ({said})", 422) from None


def _csv(path: Path, targets: list[str]) -> dict[str, Any]:
    name = path.name
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader, [])]
        rows = [(reader.line_num, r) for r in reader if r]
    if not header or not rows:
        raise Problem(f"{name} needs a header and at least one row.", f"{name} necessita una capçalera i almenys una fila.", 422)
    if len(set(header)) < len(header):
        raise Problem(f"{name}: two columns have the same name.", f"{name}: hi ha dues columnes amb el mateix nom.", 422)
    for t in targets:
        if t not in header:
            en, ca = near(t, header)
            raise Problem(f"{name} has no column “{t}”, given in “targets”.{en}", f"{name} no té la columna «{t}», que és a «targets».{ca}", 422)
    for line, r in rows:
        if len(r) != len(header):
            raise Problem(f"{name}, row {line}: it has {len(r)} values and the header has {len(header)}.",
                          f"{name}, fila {line}: té {len(r)} valors i la capçalera en té {len(header)}.", 422)
    columns = {h: [r[i].strip() for _, r in rows] for i, h in enumerate(header)}

    def number(column: str) -> np.ndarray:
        values = columns[column]
        try:
            return np.array([int(v) for v in values], np.int64)
        except (ValueError, OverflowError):
            pass
        out = []
        for (line, _), v in zip(rows, values):
            try:
                out.append(float(v))
            except ValueError:
                raise Problem(f"{name}, row {line}, column “{column}”: “{v}” is not a number.",
                              f"{name}, fila {line}, columna «{column}»: «{v}» no és un número.", 422) from None
        return np.array(out, np.float32)

    features = [h for h in header if h not in (*targets, "split", "group")]
    if not features:
        raise Problem(f"{name} has no column of inputs.", f"{name} no té cap columna d'entrada.", 422)
    out: dict[str, Any] = {"x": np.stack([number(h) for h in features], 1).astype(np.float32)}
    if len(targets) == 1:
        values = columns[targets[0]]
        # Classes by name when no value is a number: a typo among numbers is an error instead.
        out["y"] = np.array(values) if all(v and not _is_number(v) for v in values) else number(targets[0])
    elif targets:
        out["y"] = np.stack([number(t) for t in targets], 1)
    for key in ("split", "group"):
        if key in columns:
            out[key] = np.array(columns[key])
    return out


def _is_number(v: str) -> bool:
    try:
        float(v)
        return True
    except ValueError:
        return False
