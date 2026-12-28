"""What measures a network: a built-in task (classification, regression, reconstruction) or the `evaluation.py` of a folder.

Both give the raw result of `results.py`, which goes through `check_result` like anything from outside. It is computed with
torch and numpy alone, so that it also runs in another interpreter."""
from __future__ import annotations

import math
import sys
import traceback
import types
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from .datasets import Data, Dataset, load
from .problem import Problem, near
from .results import BROKEN, MAX_EXAMPLES, check_metrics, check_result

FILE = "evaluation.py"
TASKS = ("classification", "regression", "reconstruction")
BATCH, GRID, CURVE, BINS, MAX_RECALLS, MAX_CLASSES = 1024, 72, 500, 30, 10, 50
MAX_TOLD = 20_000  # Characters of what `describe` says.
SHORT = 8  # Values of an array that are written in the line of an example.
Forward = Callable[[torch.Tensor], torch.Tensor]
Loss = Callable[[torch.Tensor, Data], torch.Tensor]
SPLIT = {"val": ("validation", "validació"), "test": ("test", "test")}


class Metric:
    def __init__(self, id: str, label: str | dict[str, str] | None = None, unit: str | dict[str, str] = "", better: str = "max",
                 min: float | None = None, max: float | None = None, integer: bool = False):
        self.id, self.label, self.unit, self.better = id, label, unit, better
        self.min, self.max, self.integer = min, max, integer


class Result:
    def __init__(self, metrics: dict[str, Any], examples: list | None = None, views: list | None = None):
        self.metrics, self.examples, self.views = metrics, examples, views


class Context:
    """What the code of an evaluation is told besides the network and the data."""

    def __init__(self, folder: Path | None, options: dict[str, Any], split: str | None = None, part: str | None = None,
                 progress: Callable[[float], None] = lambda _: None):
        self.folder, self.options, self.split, self.part, self.progress = folder, options, split, part, progress


class Network:
    """The `net` of an evaluation.py: the output without gradient."""

    def __init__(self, forward: Forward, module: Any):
        self.forward, self.module = forward, module

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.forward(x)


# The names of the figures of the built-in tasks, which are known before anything is measured.
NAMES = {
    "classification": {"accuracy": ("Accuracy", "Precisió"), "loss": ("Loss (cross-entropy)", "Pèrdua (entropia creuada)")},
    "regression": {"mse": ("Mean squared error", "Error quadràtic mitjà"), "mae": ("Mean absolute error", "Error absolut mitjà"),
                   "r2": ("R²", "R²")},
    "reconstruction": {"mse": ("Reconstruction error (squared)", "Error de reconstrucció (quadràtic)"),
                       "mae": ("Reconstruction error (absolute)", "Error de reconstrucció (absolut)"),
                       "fdr": ("Detected faults (FDR)", "Fallades detectades (FDR)"), "far": ("False alarms (FAR)", "Falses alarmes (FAR)")},
}


def _both(en: str, ca: str) -> dict[str, str]:
    return {"en": en, "ca": ca}


def _metric(id: str, en: str, ca: str, unit: str = "", better: str = "min", low: float | None = 0, high: float | None = None,
            integer: bool = False, example: float | None = None) -> dict[str, Any]:
    return {"id": id, "label": _both(en, ca), "unit": unit, "better": better, "min": low, "max": high, "integer": integer, "example": example}


def _percent(id: str, en: str, ca: str, better: str = "max") -> dict[str, Any]:
    return _metric(id, en, ca, "%", better, 0, 100, example=90 if better == "max" else 5)


def _plain(x: Any) -> Any:
    """Tensors and NumPy values, anywhere inside, as those of Python."""
    if isinstance(x, (torch.Tensor, np.ndarray, np.generic)):
        return x.tolist()
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def _figure(x: Any) -> Any:
    """A metric may come as an array of a single value."""
    x = _plain(x)
    while isinstance(x, list) and len(x) == 1:
        x = x[0]
    return x


class _Code:
    """An evaluation.py and the files of its folder that it imports."""

    def __init__(self, folder: Path):
        self.folder, self.path = Path(folder).resolve(), Path(folder).resolve() / FILE
        self._imported: dict[str, types.ModuleType] = {}
        self.module = types.ModuleType("weightspace_evaluation")
        fake = types.ModuleType("weightspace_eval")
        fake.Metric, fake.Result = Metric, Result
        self._fake = fake
        self.module.__dict__.update(__file__=str(self.path), Metric=Metric, Result=Result, torch=torch, np=np)
        self.call(lambda: exec(compile(self.path.read_bytes(), str(self.path), "exec"), self.module.__dict__))

    def get(self, name: str) -> Callable | None:
        f = self.module.__dict__.get(name)
        return f if callable(f) else None

    @contextmanager
    def _importable(self) -> Iterator[None]:
        """Its folder is importable only while its code runs, and what it imports from there is not left for another one."""
        before_path, before, bytecode = list(sys.path), dict(sys.modules), sys.dont_write_bytecode
        sys.path.insert(0, str(self.folder))
        sys.modules.update(self._imported, weightspace_eval=self._fake, weightspace_evaluation=self.module)
        sys.dont_write_bytecode = True
        try:
            yield
        finally:
            sys.path[:], sys.dont_write_bytecode = before_path, bytecode
            for name, m in list(sys.modules.items()):
                file = getattr(m, "__file__", None)
                if name not in before and file and self.folder in Path(file).parents and m is not self.module:
                    self._imported[name] = m
            for name in (*self._imported, "weightspace_eval", "weightspace_evaluation"):
                if name in before:
                    sys.modules[name] = before[name]
                else:
                    sys.modules.pop(name, None)

    def call(self, f: Callable, *args: Any) -> Any:
        try:
            with self._importable():
                return f(*args)
        except Problem:
            raise
        except (Exception, SystemExit) as e:
            raise self._explained(e) from e

    def _explained(self, e: BaseException) -> Problem:
        name, line = FILE, None
        if isinstance(e, SyntaxError) and e.filename and self.folder in Path(e.filename).parents:
            name, line, text = Path(e.filename).name, e.lineno, e.msg
        else:
            for frame in traceback.extract_tb(e.__traceback__):  # The deepest one in the folder of the evaluation.
                if self.folder in Path(frame.filename).parents:
                    name, line = Path(frame.filename).name, frame.lineno
            text = str(e)
        said = f"{type(e).__name__}: {text}"[:500]
        where = (f", line {line}", f", línia {line}") if line else ("", "")
        return Problem(f"{name}{where[0]}: {said}", f"{name}{where[1]}: {said}", 422)


class Measurer:
    """What measures: a built-in task or an evaluation.py."""

    def __init__(self, spec: dict[str, Any], folder: Path | None, dataset: Dataset | None):
        self.folder = None if folder is None else Path(folder)
        self.options: dict[str, Any] = spec.get("options") or {}
        self.batch: int = spec.get("batch") or BATCH
        self.task: str = spec.get("task") or ""
        self.code = _Code(self.folder) if self.folder and (self.folder / FILE).is_file() else None
        if self.code and not self.code.get("evaluate"):
            raise Problem(f"{FILE} must define “evaluate(net, data, ctx)”.", f"{FILE} ha de definir «evaluate(net, data, ctx)».", 422)
        if not self.code and self.task not in TASKS:
            en, ca = near(self.task, TASKS)
            raise Problem(f"Unknown task “{self.task}”.{en}", f"No es coneix la tasca «{self.task}».{ca}", 422)
        self.dataset = dataset or self._load(spec)
        if self.code:
            self.metrics = self._declared()
        else:
            if not self.dataset:
                raise Problem("The evaluation has no data: give it a file in “data”.", "L'avaluació no té dades: posa-li un fitxer a «data».", 422)
            self.metrics = getattr(self, f"_{self.task}_metrics")()

    def _load(self, spec: dict[str, Any]) -> Dataset | None:
        if self.code and self.code.get("load"):
            return Dataset(self.code.call(self.code.get("load"), Context(self.folder, self.options)))
        if not spec.get("data"):
            return None
        path = Path(spec["data"])
        return Dataset(load(path if path.is_absolute() or not self.folder else self.folder / path, spec.get("targets") or ()))

    def _declared(self) -> list[dict[str, Any]]:
        raw = self.code.module.__dict__.get("METRICS")
        if not isinstance(raw, (list, tuple)) or not raw:
            raise Problem(f"{FILE} must define METRICS, a list of Metric.", f"{FILE} ha de definir METRICS, una llista de Metric.", 422)
        raw = [_plain(dict(vars(m)) if isinstance(m, Metric) else m) for m in raw]
        return check_metrics(raw, (f"{FILE}, METRICS:", f"{FILE}, METRICS:"))

    def _broken(self) -> dict[str, Any]:
        unit = _both("examples", "exemples")
        most = self.dataset.sizes["val"] if self.dataset else None
        return {**_metric(BROKEN, "Broken examples", "Exemples espatllats", high=most, integer=True, example=3), "unit": unit}

    # Measuring.

    def evaluate(self, forward: Forward, net_module: Any, split: str, part: str | None,
                 progress: Callable[[float], None] = lambda _: None) -> dict[str, Any]:
        data = self._take(split, part)
        if self.code:
            raw, where = self._custom(forward, net_module, data, split, part, progress), (FILE, FILE)
        else:
            raw, where = self._builtin(forward, data, split, progress, True), ("Result", "Resultat")
        if isinstance(raw.get("examples"), list):
            raw["examples"] = raw["examples"][:MAX_EXAMPLES]
            if self.code and data:
                raw["examples"] = _numbered(raw["examples"], data.ids)
        # A built-in task leaves out the figures that these examples cannot give, such as the hits of a class that is not there.
        declared = self.metrics
        if not self.code:
            raw["metrics"] = {m["id"]: raw["metrics"][m["id"]] for m in declared if m["id"] in raw["metrics"]}
            declared = [m for m in declared if m["id"] in raw["metrics"]]
        result = check_result(raw, declared, where)
        examples = result.get("examples")
        if self.code and examples and all("ok" in x for x in examples) and all(m["id"] != BROKEN for m in self.metrics):
            self.metrics = [*self.metrics, self._broken()]
        return result

    def _take(self, split: str, part: str | None) -> Data | None:
        if not self.dataset:
            return None
        if not self.dataset.sizes[split]:
            raise Problem(f"There is no {SPLIT[split][0]} data.", f"No hi ha dades de {SPLIT[split][1]}.", 422)
        return self.dataset.take(split, part)

    def _custom(self, forward: Forward, net_module: Any, data: Data | None, split: str, part: str | None,
                progress: Callable[[float], None]) -> dict[str, Any]:
        ctx = Context(self.folder, self.options, split, part, progress)
        out = self.code.call(self.code.get("evaluate"), Network(forward, net_module), data, ctx)
        if isinstance(out, Result):
            out = {"metrics": out.metrics, "examples": out.examples, "views": out.views}
        elif isinstance(out, dict) and not isinstance(out.get("metrics"), dict):
            out = {"metrics": out}
        if not isinstance(out, dict) or not isinstance(out.get("metrics"), dict):
            raise Problem(f"{FILE}: “evaluate” must return a Result or a dictionary of metrics, not {type(out).__name__}.",
                          f"{FILE}: «evaluate» ha de tornar un Result o un diccionari de mètriques, no {type(out).__name__}.", 422)
        out = {k: v for k, v in out.items() if v is not None}
        return {**_plain(out), "metrics": {k: _figure(v) for k, v in out["metrics"].items()}}

    def _outputs(self, forward: Forward, x: torch.Tensor, name: Callable[[int], tuple[str, str]],
                 progress: Callable[[float], None], share: float = 1.0) -> torch.Tensor:
        """The output for every row of `x`, in batches. `name` says which row is which, in both languages."""
        out: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, len(x), self.batch):
                piece = x[start:start + self.batch]
                got = forward(piece)
                if not isinstance(got, torch.Tensor) or got.ndim == 0 or len(got) != len(piece):
                    shape = tuple(got.shape) if isinstance(got, torch.Tensor) else type(got).__name__
                    raise Problem(f"The network must give one row per example: for an input of shape {tuple(piece.shape)} it gives {shape}.",
                                  f"La xarxa ha de donar una fila per exemple: per a una entrada de forma {tuple(piece.shape)} dona {shape}.", 422)
                got = got.detach().float()
                bad = (~torch.isfinite(got.reshape(len(got), -1))).any(1)
                if bad.any():
                    en, ca = name(start + int(bad.nonzero()[0]))
                    problem = Problem(f"With these weights the network gives values that are not finite for {en}: it cannot be evaluated.",
                                      f"Amb aquests pesos, la xarxa dona valors no finits per a {ca}: no es pot avaluar.", 422)
                    # Which example it is may say something of the confirmation half: only the user is told.
                    problem.told = "With these weights the network gives values that are not finite: it cannot be evaluated."
                    raise problem
                out.append(got)
                progress(share * min(1.0, (start + len(piece)) / len(x)))
        return torch.cat(out)

    def _builtin(self, forward: Forward, data: Data, split: str, progress: Callable[[float], None], views: bool) -> dict[str, Any]:
        def name(i: int) -> tuple[str, str]:
            return (f"example {data.ids[i]} of {SPLIT[split][0]}", f"l'exemple {data.ids[i]} de {SPLIT[split][1]}")

        boundary = views and self.task == "classification" and self._flat()
        out = self._outputs(forward, data.x, name, progress, 0.9 if boundary else 1.0)
        raw = getattr(self, f"_{self.task}")(out, data)
        if data.group is not None:
            for x, g in zip(raw["examples"], data.group):
                x["group"] = g
        if boundary:
            raw["views"].append(self._boundary(forward, data, out))
            progress(1.0)
        return raw

    # Classification.

    def _y(self, split: str) -> torch.Tensor:
        y = self.dataset.take(split).y
        if y is None:
            raise Problem("Classification needs “y”, the class of each example.", "La classificació necessita «y», la classe de cada exemple.", 422)
        return y

    def _classes(self, y: torch.Tensor) -> torch.Tensor:
        """The targets as one whole number per example."""
        flat = y.reshape(-1)
        if y.numel() != len(y) or not torch.equal(flat, flat.round()) or (flat < 0).any():
            raise Problem(f"Classification needs one class per example, a whole number from 0: “y” has shape {tuple(y.shape)}.",
                          f"La classificació necessita una classe per exemple, un enter a partir de 0: «y» té la forma {tuple(y.shape)}.", 422)
        return flat.long()

    def _class_name(self, c: int) -> str:
        names = self.dataset.classes
        return names[c] if names and c < len(names) else str(c)

    def _classification_metrics(self) -> list[dict[str, Any]]:
        classes = self._classes(self._y("val")).unique().tolist()
        recalls = [_percent(f"recall_{c}", f"Hits of class {self._class_name(c)}", f"Encerts de la classe {self._class_name(c)}")
                   for c in classes] if len(classes) <= MAX_RECALLS else []
        names = NAMES["classification"]
        return [_percent("accuracy", *names["accuracy"]), *recalls, _metric("loss", *names["loss"], example=0.2), self._broken()]

    def _scores(self, out: torch.Tensor, y: torch.Tensor) -> tuple[bool, bool]:
        """Whether there is a single output per example, and whether the outputs are already probabilities."""
        single = out.ndim == 1 or (out.ndim == 2 and out.shape[1] == 1)
        if not single and out.ndim != 2:
            raise Problem(f"Classification needs one value or one per class for each example: the output has shape {tuple(out.shape)} "
                          f"and “y” has shape {tuple(y.shape)}.",
                          f"La classificació necessita un valor, o un per classe, per exemple: la sortida té la forma {tuple(out.shape)} "
                          f"i «y» té la forma {tuple(y.shape)}.", 422)
        inside = bool(((out >= 0) & (out <= 1)).all())
        if not single:
            inside = inside and bool(((out.double().sum(1) - 1).abs() < 1e-4).all())
        classes = 2 if single else out.shape[1]
        top = int(self._classes(y).max())
        if top >= classes:
            raise Problem(f"“y” has class {top} and the network only tells {classes} apart (output of shape {tuple(out.shape)}, "
                          f"“y” of shape {tuple(y.shape)}).",
                          f"«y» té la classe {top} i la xarxa només en distingeix {classes} (sortida de forma {tuple(out.shape)}, "
                          f"«y» de forma {tuple(y.shape)}).", 422)
        return single, inside

    def _cross_entropy(self, out: torch.Tensor, y: torch.Tensor, reduction: str) -> torch.Tensor:
        single, inside = self._scores(out, y)
        target = self._classes(y)
        if single:
            v = out.reshape(-1)
            if inside:
                return F.binary_cross_entropy(v.clamp(1e-7, 1 - 1e-7), target.to(v.dtype), reduction=reduction)
            return F.binary_cross_entropy_with_logits(v, target.to(v.dtype), reduction=reduction)
        if inside:
            return F.nll_loss(out.clamp(1e-7, 1).log(), target, reduction=reduction)
        return F.cross_entropy(out, target, reduction=reduction)

    def _classification(self, out: torch.Tensor, data: Data) -> dict[str, Any]:
        y = self._classes(data.y)
        single, inside = self._scores(out, data.y)
        if single:
            p = out.reshape(-1) if inside else torch.sigmoid(out.reshape(-1))
            pred = (p >= self.options.get("threshold", 0.5)).long()
        else:
            pred = out.argmax(1)
        ok = pred == y
        examples = [{"id": i, "ok": o, "output": p} for i, o, p in zip(data.ids, ok.tolist(), pred.tolist())]
        metrics = {"accuracy": ok.double().mean().item() * 100, "loss": self._cross_entropy(out.double(), data.y, "mean").item()}
        for c in y.unique().tolist():
            metrics[f"recall_{c}"] = ok[y == c].double().mean().item() * 100
        views = []
        n = max(2 if single else out.shape[1], int(y.max()) + 1)
        if n <= MAX_CLASSES:
            counts = torch.bincount(y * n + pred, minlength=n * n).reshape(n, n)
            views.append({"kind": "confusion", "title": _both("True and predicted class", "Classe real i predita"),
                          "labels": [self._class_name(c) for c in range(n)], "counts": counts.tolist()})
        return {"metrics": metrics, "examples": examples, "views": views}

    def _flat(self) -> bool:
        """Whether the inputs are points of the plane in two classes, whose boundary can be drawn."""
        x = self.dataset.take("val").x
        return x.ndim == 2 and x.shape[1] == 2 and x.is_floating_point() and len(self._classes(self._y("val")).unique()) == 2

    def _boundary(self, forward: Forward, data: Data, out: torch.Tensor) -> dict[str, Any]:
        lo, hi = data.x.min(0).values - 0.3, data.x.max(0).values + 0.3
        x0, y0, x1, y1 = bounds = [round(v, 3) for v in (*lo.tolist(), *hi.tolist())]
        xs, ys = torch.linspace(x0, x1, GRID), torch.linspace(y0, y1, GRID)
        points = torch.stack([xs.repeat(GRID), ys.repeat_interleave(GRID)], 1)
        line = self._outputs(forward, points, lambda _: ("a point of the plane", "un punt del pla"), lambda _: None)
        single, inside = self._scores(out, data.y)
        if single:
            p = line.reshape(-1) if inside else torch.sigmoid(line.reshape(-1))
        else:
            p = (line if inside else line.softmax(1))[:, 1]
        grid = [[round(v, 3) for v in row] for row in p.reshape(GRID, GRID).tolist()]
        return {"kind": "boundary", "grid": grid, "bounds": bounds,
                "points": {"x": [[round(v, 4) for v in p] for p in data.x[:MAX_EXAMPLES].tolist()],
                           "y": self._classes(data.y)[:MAX_EXAMPLES].tolist()}}

    # Regression and reconstruction.

    def _aligned(self, out: torch.Tensor, target: torch.Tensor, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Output and target as (examples, values). A single value may come with or without its own dimension."""
        a, b = (t[:, None] if t.ndim == 1 else t for t in (out, target))
        if a.shape != b.shape:
            raise Problem(f"The output has shape {tuple(out.shape)} and the target “{name}” has shape {tuple(target.shape)}: they must match.",
                          f"La sortida té la forma {tuple(out.shape)} i l'objectiu «{name}» té la forma {tuple(target.shape)}: "
                          "han de coincidir.", 422)
        return a.double().flatten(1), b.double().flatten(1)

    def _regression_metrics(self) -> list[dict[str, Any]]:
        if self.dataset.take("val").y is None:
            raise Problem("Regression needs “y”, the target of each example.", "La regressió necessita «y», l'objectiu de cada exemple.", 422)
        names = NAMES["regression"]
        return [_metric("mse", *names["mse"], example=0.1), _metric("mae", *names["mae"], example=0.2),
                _metric("r2", *names["r2"], better="max", low=None, high=1, example=0.9)]

    def _regression(self, out: torch.Tensor, data: Data) -> dict[str, Any]:
        a, b = self._aligned(out, data.y, "y")
        diff = a - b
        metrics = {"mse": diff.square().mean().item(), "mae": diff.abs().mean().item()}
        total = (b - b.mean(0)).square().sum().item()
        if total > 0:  # With a constant target it means nothing.
            metrics["r2"] = 1 - diff.square().sum().item() / total
        errors = diff.abs().mean(1)
        examples = [{"id": i, "error": e} for i, e in zip(data.ids, errors.tolist())]
        views = []
        if a.shape[1] == 1:
            for x, v in zip(examples, a[:, 0].tolist()):
                x["output"] = v
            order = _spread(b[:, 0].argsort(stable=True), CURVE)
            views.append({"kind": "lines", "title": _both("Target and output, sorted by target", "Objectiu i sortida, ordenats per objectiu"),
                          "series": [{"name": _both("Target", "Objectiu"), "y": b[order, 0].tolist()},
                                     {"name": _both("Output", "Sortida"), "y": a[order, 0].tolist()}]})
        views.append(_distribution(errors, None, _both("Absolute error", "Error absolut")))
        return {"metrics": metrics, "examples": examples, "views": views}

    def _labels(self) -> torch.Tensor | None:
        """`y` as labels of faults, 0 being normal, when the options say that it is that."""
        if not self.options.get("labels"):
            return None
        y = self.dataset.take("val").y
        if y is None or y.numel() != len(y):
            raise Problem("With “labels”, “y” must have one label per example, 0 being normal.",
                          "Amb «labels», «y» ha de tenir una etiqueta per exemple, on 0 és normal.", 422)
        return y.reshape(-1)

    def _reconstruction_metrics(self) -> list[dict[str, Any]]:
        names = NAMES["reconstruction"]
        out = [_metric("mse", *names["mse"], example=0.1), _metric("mae", *names["mae"], example=0.2)]
        y = self._labels()
        if y is None or self.options.get("threshold") is None:
            return out
        if (y != 0).any():
            out.append(_percent("fdr", *names["fdr"]))
        if (y == 0).any():
            out.append(_percent("far", *names["far"], "min"))
        return [*out, self._broken()]

    def _reconstruction(self, out: torch.Tensor, data: Data) -> dict[str, Any]:
        labels, threshold = self.options.get("labels"), self.options.get("threshold")
        name = "x" if labels or data.y is None else "y"
        a, b = self._aligned(out, data.x if name == "x" else data.y, name)
        diff = a - b
        errors = diff.square().mean(1)
        metrics = {"mse": diff.square().mean().item(), "mae": diff.abs().mean().item()}
        examples = [{"id": i, "error": e} for i, e in zip(data.ids, errors.tolist())]
        if threshold is not None:
            alarm = errors > threshold
            for x, v in zip(examples, alarm.long().tolist()):
                x["output"] = v
            if labels:
                fault = data.y.reshape(-1) != 0
                for key, which in (("fdr", fault), ("far", ~fault)):
                    if which.any():
                        metrics[key] = alarm[which].double().mean().item() * 100
                for x, v in zip(examples, (alarm == fault).tolist()):
                    x["ok"] = v
        shown = _spread(torch.arange(len(errors)), 5000)
        lines = {"kind": "lines", "title": _both("Error of each example", "Error de cada exemple"), "x": [data.ids[i] for i in shown.tolist()],
                 "series": [{"name": _both("Error", "Error"), "y": errors[shown].tolist()}], "x_label": _both("Example", "Exemple")}
        if threshold is not None:
            lines["threshold"] = threshold
        return {"metrics": metrics, "examples": examples,
                "views": [lines, _distribution(errors, threshold, _both("Reconstruction error", "Error de reconstrucció"))]}

    # For looking inside.

    def loss(self) -> Loss | None:
        """Summed over the examples."""
        if self.code:
            f = self.code.get("loss")
            return (lambda output, data: self.code.call(f, output, data)) if f else None
        if self.task == "classification":
            return lambda output, data: self._cross_entropy(output, data.y, "sum")

        def squared(output: torch.Tensor, data: Data) -> torch.Tensor:
            own = self.task == "reconstruction" and (self.options.get("labels") or data.y is None)
            a, b = self._aligned(output, data.x if own else data.y, "x" if own else "y")
            return (a - b).square().mean(1).sum()

        return squared

    def mistakes(self, forward: Forward) -> list[int]:
        """The exploration examples that are wrong, or the worst quarter by error if nothing says which are."""
        if not self.dataset:
            return []
        part = "explore" if self.dataset.halves else None
        data = self._take("val", part)
        if self.code:
            examples = self.evaluate(forward, None, "val", part).get("examples") or []
        else:
            examples = self._builtin(forward, data, "val", lambda _: None, False)["examples"]
        half = set(data.ids)  # The code may number its examples as it likes: none from outside the half counts.
        examples = [x for x in examples if x["id"] in half]
        if any("ok" in x for x in examples):
            return [x["id"] for x in examples if x.get("ok") is False]
        errors = sorted((x for x in examples if "error" in x), key=lambda x: -x["error"])
        return sorted(x["id"] for x in errors[:math.ceil(len(errors) / 4)])

    def narrate(self, data: Data | None, result: dict[str, Any], part: str | None) -> str:
        """What the `describe(data, result, ctx)` of the evaluation.py says to an LLM."""
        text = self.code.call(self.code.get("describe"), data, result, Context(self.folder, self.options, "val", part))
        if not isinstance(text, str):
            raise Problem(f"{FILE}: “describe” must return a text, not {type(text).__name__}.",
                          f"{FILE}: «describe» ha de tornar un text, no {type(text).__name__}.", 422)
        text = text.encode("utf-8", "replace").decode()
        return text if len(text) <= MAX_TOLD else text[:MAX_TOLD - 10] + "\n… (cut)"

    def describe(self, data: Data, i: int) -> str:
        """The `i`th example of `data`, in a line. Inputs of many values are left out: a few of them tell nothing."""
        out = [f"x={_short(data.x[i])}"] if data.x[i].numel() <= SHORT else []
        if data.y is not None:
            if self.task == "classification" and not self.code:
                c = int(data.y[i].item())
                out.append(f"class={self._class_name(c)}" + (f" ({c})" if self.dataset.classes else ""))  # The output is the number.
            elif self.options.get("labels"):
                out.append(f"label={_short(data.y[i])}")
            else:
                out.append(f"target={_short(data.y[i])}")
        return ", ".join(out)


def _numbered(examples: list, ids: list[int]) -> list:
    """An evaluation.py that numbers the examples it was given by their place (0, 1…) means these ids: on a half they differ."""
    given = [x.get("id") if isinstance(x, dict) else None for x in examples]
    if not all(type(i) is int and 0 <= i < len(ids) for i in given) or set(given) <= set(ids):
        return examples
    return [{**x, "id": ids[x["id"]]} for x in examples]


def _short(t: torch.Tensor, most: int = SHORT) -> str:
    values = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in t.reshape(-1)[:most].tolist()]
    if t.ndim == 0:
        return values[0]
    return f"({', '.join(values)}, … {t.numel()} values)" if t.numel() > most else f"({', '.join(values)})"


def _spread(order: torch.Tensor, most: int) -> torch.Tensor:
    """At most `most` of them, evenly, with the first and the last."""
    return order if len(order) <= most else order[torch.linspace(0, len(order) - 1, most).round().long()]


def _distribution(errors: torch.Tensor, threshold: float | None, label: dict[str, str]) -> dict[str, Any]:
    values = errors.numpy()
    lo, hi = float(values.min()), float(values.max())
    if hi - lo <= 1e-6 * hi:  # All the same, for what bins can tell apart.
        lo, hi = lo - 0.5, hi + 0.5
    counts, edges = np.histogram(values, BINS, (lo, hi))
    return {"kind": "distribution", "title": _both("Distribution of the error", "Distribució de l'error"), "edges": edges.tolist(),
            "series": [{"name": _both("Examples", "Exemples"), "counts": counts.tolist()}], "x_label": label,
            **({} if threshold is None else {"threshold": threshold})}
