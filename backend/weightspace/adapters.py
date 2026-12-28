"""Adapters: everything specific to one model family lives here."""
from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch
from torch import nn

from .activations import resolve
from .architecture import CEILING, Layers, describe, params
from .blocks import outline
from .i18n import speak, tr
from .problem import Problem
from .training import BROKEN, Recipe, fit, initial, tied, verdict

State = dict[str, torch.Tensor]
Steps = Generator[float, None, dict[str, Any]]


class Adapter(Protocol):
    """What the core uses of any family. An adapter is built from the dictionary saved in the model's file."""

    family: str
    state: State
    origin: dict[str, Any] | None

    def structure(self) -> dict[str, Any]:
        """The layers in a flat list, and in `tree` the same ones nested in blocks (see `blocks.py`).
        `flow` is "series" if the top blocks run one after another, and "unknown" otherwise."""
    def view(self) -> dict[str, Any]:
        """Fixed data that the family's evaluation panel needs. It is added to the model's description."""
    def evaluate(self, state: State, split: str) -> Steps:
        """Yields progress (0 to 1) and returns the result."""
    def metrics(self) -> list[dict[str, Any]]:
        """Validation metrics that can be criteria. `better` is "max" or "min"; the first is the default main one."""
    def score(self, metric: str, base: dict[str, Any], result: dict[str, Any]) -> float: ...
    def brief(self, result: dict[str, Any]) -> dict[str, Any]:
        """The figures of a result that are kept in the proposal log and in a model's origin."""
    def llm_task(self) -> str:
        """What each input and output means and how the network is computed. The core adds the weights."""
    def llm_examples(self, result: dict[str, Any]) -> str:
        """How a version does, with validation examples. Text for the LLM is in English."""
    def llm_effect(self, base: dict[str, Any], result: dict[str, Any]) -> str:
        """What a patch fixed and broke, in detail. Text for the LLM is in English."""
    def llm_line(self, base: dict[str, Any], result: dict[str, Any]) -> str:
        """The same in one line."""
    def export(self, state: State, note: str, origin: dict[str, Any] | None) -> dict[str, Any]:
        """The file of this model with other weights. The family decides whether it carries the data."""


@runtime_checkable
class Trainable(Adapter, Protocol):
    """A family that also takes architecture proposals."""

    layers: Layers

    def with_network(self, layers: Layers, state: State, note: str, origin: dict[str, Any] | None) -> dict[str, Any]:
        """The file of a new model with another network and the same data."""
    def train(self, layers: Layers, recipe: Recipe) -> Steps: ...
    def arch_metrics(self) -> list[dict[str, Any]]: ...
    def arch_context(self) -> str: ...
    def arch_line(self, t: dict[str, Any], known: bool = True) -> str: ...
    def arch_effect(self, t: dict[str, Any], ref: dict[str, Any] | None = None, known: bool = True) -> str: ...
    def test_of(self, t: dict[str, Any]) -> dict[str, Any]: ...
    def verdict(self, new: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
        """Whether a trained network is better, worse or tied with another."""
    def tied(self, a: dict[str, Any], b: dict[str, Any], metric: str) -> bool:
        """Whether two trained networks differ on the main metric by no more than chance."""


@runtime_checkable
class Inspectable(Adapter, Protocol):
    """A family whose neurons can be looked at. Its validation also splits into two halves, "explore" and "confirm":
    whoever explores only sees the first one (see `tools.py`)."""

    def evaluate(self, state: State, split: str, part: str | None = None) -> Steps:
        """With `part`, only that half of validation; the result then says which one in "part"."""
    def exploration(self) -> tuple[torch.Tensor, list[str]]:
        """The inputs of the exploration points and a short description of each one."""
    def activations(self, state: State, layer: str, x: torch.Tensor) -> torch.Tensor:
        """The values of the neurons of a layer for some inputs: one row per input."""
    def influence(self, state: State, layer: str) -> torch.Tensor:
        """Per neuron, gradient of the loss times activation, summed over the misclassified exploration points."""


FORMAT = "weightspace-mlp-2d-1"
FORMAT_2 = "weightspace-mlp-2d-2"  # One activation per layer, plus the origin when it comes from an architecture proposal.
GRID = 72
NOT_FINITE = ("With these weights some activation gives non-finite values and the network cannot be evaluated.",
              "Amb aquests pesos, alguna activació dona valors no finits i la xarxa no es pot avaluar.")


class MLP2D:
    family = "mlp-2d"
    def __init__(self, blob: dict[str, Any]):
        if blob.get("format") not in (FORMAT, FORMAT_2):
            raise ValueError("The file is not a WeightSpace Lab 2D MLP.")
        self.sizes: list[int] = blob["sizes"]
        hidden = self.sizes[1:-1]
        acts = blob["activations"] if blob["format"] == FORMAT_2 else [blob["activation"]] * len(hidden)
        self.layers: Layers = [{"units": n, "activation": a} for n, a in zip(hidden, acts, strict=True)]
        self._fns = [resolve(a) for a in acts]
        self.origin: dict[str, Any] | None = blob.get("origin")
        self.state: State = blob["state"]
        self.data: dict[str, tuple[torch.Tensor, torch.Tensor]] = blob["data"]
        note = blob.get("note", "")
        self.note: dict[str, str] = note if isinstance(note, dict) else {"en": note, "ca": note}  # The example has both.
        x = torch.cat([self.data["val"][0], self.data["test"][0]])
        lo, hi = x.min(0).values - 0.3, x.max(0).values + 0.3
        self.bounds = [round(v, 3) for v in (*lo.tolist(), *hi.tolist())]

    @classmethod
    def load(cls, path: Path) -> MLP2D:
        return cls(torch.load(path, map_location="cpu", weights_only=True))

    def export(self, state: State, note: str, origin: dict[str, Any] | None) -> dict[str, Any]:
        """With the data, so the file opens on its own."""
        return self.with_network(self.layers, state, note, origin)

    def with_network(self, layers: Layers, state: State, note: str, origin: dict[str, Any] | None) -> dict[str, Any]:
        """The file of a new model with another network and the same data."""
        return {"format": FORMAT_2, "sizes": [self.sizes[0], *(x["units"] for x in layers), self.sizes[-1]],
                "activations": [x["activation"] for x in layers], "state": state, "data": self.data,
                "note": note, "origin": origin}

    def _logits(self, state: State, x: torch.Tensor) -> torch.Tensor:
        n = len(self.sizes) - 1
        for i in range(1, n + 1):
            x = x @ state[f"capa{i}.weight"].T + state[f"capa{i}.bias"]
            if i < n:
                x = self._fns[i - 1](x)
        return x.squeeze(-1)

    def _forward(self, state: State, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self._logits(state, x))

    def part_ids(self, part: str | None) -> list[int]:
        """The validation points of one half, or all of them. The halves are fixed and have the classes in equal shares."""
        y = self.data["val"][1]
        if part is None:
            return list(range(len(y)))
        if part not in ("explore", "confirm"):
            raise ValueError(f"Unknown part of validation: {part}")
        gen = torch.Generator().manual_seed(0)
        by_class = []
        for c in y.unique():
            ids = (y == c).nonzero().squeeze(1)
            by_class.append(ids[torch.randperm(len(ids), generator=gen)])
        return sorted(torch.cat(by_class)[part == "confirm"::2].tolist())

    def exploration(self) -> tuple[torch.Tensor, list[str]]:
        ids = self.part_ids("explore")
        return self.data["val"][0][ids], [f"(x, y, true class) = {self._points([i], 1)}" for i in ids]

    def _hidden(self, state: State, x: torch.Tensor, depth: int) -> torch.Tensor:
        for i in range(1, depth + 1):
            x = self._fns[i - 1](x @ state[f"capa{i}.weight"].T + state[f"capa{i}.bias"])
        return x

    def _depth(self, layer: str) -> int:
        return [f"capa{i}" for i in range(1, len(self.sizes))].index(layer) + 1

    @torch.no_grad()
    def activations(self, state: State, layer: str, x: torch.Tensor) -> torch.Tensor:
        depth = self._depth(layer)
        if depth == len(self.sizes) - 1:
            return self._forward(state, x).unsqueeze(1)
        return self._hidden(state, x, depth)

    def influence(self, state: State, layer: str) -> torch.Tensor:
        depth, n = self._depth(layer), len(self.sizes) - 1
        if depth == n:
            raise Problem("Error influence only applies to hidden layers.",
                          "La influència en l'error només val per a capes ocultes.", 422)
        ids = self.part_ids("explore")
        x, y = (t[ids] for t in self.data["val"])
        with torch.no_grad():
            wrong = (self._forward(state, x) >= 0.5).int() != y.int()
        with torch.enable_grad():
            a = self._hidden(state, x[wrong], depth).detach().requires_grad_(True)
            out = a
            for i in range(depth + 1, n + 1):
                out = out @ state[f"capa{i}.weight"].T + state[f"capa{i}.bias"]
                if i < n:
                    out = self._fns[i - 1](out)
            loss = nn.functional.binary_cross_entropy_with_logits(out.squeeze(-1), y[wrong].float(), reduction="sum")
            grad, = torch.autograd.grad(loss, a)
        values = (grad * a.detach()).sum(0)
        if not torch.isfinite(values).all():
            raise Problem(*NOT_FINITE, 422)
        return values

    def train(self, layers: Layers, recipe: Recipe) -> Steps:
        """Trains an architecture from scratch, once per seed. Validation only measures."""
        if "train" not in self.data:
            raise Problem("This model has no training points, so no architecture can be trained on it.",
                          "Aquest model no porta punts d'entrenament, i no s'hi pot entrenar cap arquitectura.", 422)
        layers = [{"units": x["units"], "activation": x["activation"]} for x in layers]
        net = MLP2D(self.with_network(layers, {}, "", None))
        (x, y), (vx, vy) = self.data["train"], self.data["val"]
        loss = nn.functional.binary_cross_entropy_with_logits
        runs, states = [], []
        for seed in range(recipe.seeds):
            steps = fit(net._logits, initial(net.sizes, seed), x, y, recipe)
            while True:
                try:
                    done = next(steps)
                except StopIteration as end:
                    state, step = end.value
                    break
                yield 0.97 * (seed + done) / recipe.seeds
            with torch.no_grad():
                out = net._logits(state, vx)
                run = {"seed": seed, "step": step, "correct": int(((out >= 0) == (vy > 0)).sum()),
                       "loss": round(float(loss(out.double(), vy.double())), 6),
                       "train_loss": round(float(loss(net._logits(state, x).double(), y.double())), 6)}
            if not np.isfinite([run["loss"], run["train_loss"]]).all():
                raise Problem(*BROKEN, 422)
            runs.append(run)
            states.append(state)
        # The network shown is the median one, not the best, so as not to reward luck.
        median = sorted(range(len(runs)), key=lambda i: runs[i]["loss"])[(len(runs) - 1) // 2]
        steps = net.evaluate(states[median], "val")
        while True:
            try:
                yield 0.97 + 0.03 * next(steps)
            except StopIteration as end:
                val = end.value
                break
        hits = [r["correct"] for r in runs]
        return {"layers": layers, "params": params(layers, net.sizes[0], net.sizes[-1]), "runs": runs, "low": min(hits),
                "high": max(hits), "median": median, "state": states[median], "val": val}

    def structure(self) -> dict[str, Any]:
        n = len(self.sizes) - 1
        layers = []
        for i in range(1, n + 1):
            a, b = self.sizes[i - 1], self.sizes[i]
            layers.append({
                "id": f"capa{i}",
                "name": tr("Output", "Sortida") if i == n else tr(f"Layer {i}", f"Capa {i}"),
                "type": "Linear",
                "inputs": a,
                "outputs": b,
                "activation": "sigmoid" if i == n else self.layers[i - 1]["activation"],
                "params": a * b + b,
                "weight": f"capa{i}.weight",
                "bias": f"capa{i}.bias",
            })
        return {
            "family": self.family,
            "inputs": ["x", "y"],
            "layers": layers,
            "tree": outline(layers, "series"),
            "flow": "series",
            "params": sum(x["params"] for x in layers),
            "note": tr(self.note["en"], self.note["ca"]),
        }

    def view(self) -> dict[str, Any]:
        points = {
            split: {"x": [[round(v, 4) for v in p] for p in self.data[split][0].tolist()],
                    "y": self.data[split][1].int().tolist()}
            for split in ("val", "test")
        }
        return {"points": points, "bounds": self.bounds}

    def brief(self, result: dict[str, Any]) -> dict[str, Any]:
        return {k: result[k] for k in ("correct", "total", "loss")}

    def verdict(self, new: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
        return verdict(new, ref, self.data["val"][1].tolist())

    def tied(self, a: dict[str, Any], b: dict[str, Any], metric: str) -> bool:
        return tied(a, b, metric, self.data["val"][1].tolist())

    @torch.no_grad()
    def evaluate(self, state: State, split: str, part: str | None = None) -> Steps:
        x, y = self.data[split]
        if part is not None:
            if split != "val":
                raise ValueError("Only validation is split into parts.")
            ids = self.part_ids(part)
            x, y = x[ids], y[ids]
        p = self._forward(state, x)
        if not torch.isfinite(p).all():
            raise Problem(*NOT_FINITE, 422)
        pred = (p >= 0.5).int()
        loss = nn.functional.binary_cross_entropy(p.double().clamp(1e-7, 1 - 1e-7), y.double())
        result = {"split": split, "total": len(y), "correct": int((pred == y.int()).sum()),
                  "loss": round(float(loss), 6), "pred": pred.tolist()}
        if part is not None:
            result["part"] = part
        yield 0.1
        x0, y0, x1, y1 = self.bounds
        xs, rows = torch.linspace(x0, x1, GRID), []
        for i, yy in enumerate(torch.linspace(y0, y1, GRID)):
            line = self._forward(state, torch.stack([xs, yy.expand(GRID)], 1))
            if not torch.isfinite(line).all():
                raise Problem(*NOT_FINITE, 422)
            rows.append([round(v, 3) for v in line.tolist()])
            if i % 8 == 7:
                yield 0.1 + 0.9 * (i + 1) / GRID
        result["grid"] = rows
        return result

    def metrics(self) -> list[dict[str, Any]]:
        percent = {"unit": "%", "better": "max", "min": 0, "max": 100, "integer": False, "example": 90}
        return [
            {"id": "accuracy", "label": tr("Validation accuracy", "Precisió de validació"), **percent},
            {"id": "recall0", "label": tr("Class 0 hits", "Encerts de la classe 0"), **percent},
            {"id": "recall1", "label": tr("Class 1 hits", "Encerts de la classe 1"), **percent},
            {"id": "loss", "label": tr("Loss (cross-entropy)", "Pèrdua (entropia creuada)"), "unit": "", "better": "min",
             "min": 0, "max": 100, "integer": False, "example": 0.2},
            {"id": "broken", "label": tr("Broken points", "Punts espatllats"), "unit": tr("points", "punts"), "better": "min", "min": 0,
             "max": len(self.data["val"][1]), "integer": True, "example": 3},
        ]

    def arch_metrics(self) -> list[dict[str, Any]]:
        """The validation ones and, as the architecture changes, size and what is gained or lost against the reference."""
        cut = {"unit": "%", "better": "max", "min": 0, "max": 100, "integer": False, "example": 50}
        return [*self.metrics(),
                {"id": "params", "label": tr("Parameters", "Paràmetres"), "unit": "", "better": "min", "min": 1, "max": CEILING,
                 "integer": True, "example": 40},
                {"id": "params_cut", "label": tr("Parameter reduction", "Reducció de paràmetres"), **cut},
                {"id": "ops_cut", "label": tr("Reduction in operations per prediction", "Reducció d'operacions per predicció"), **cut},
                {"id": "drop", "label": tr("Accuracy lost against the reference", "Precisió perduda respecte de la referència"),
                 "unit": "p. p.", "better": "min",
                 "min": 0, "max": 100, "integer": False, "example": 1}]

    def score(self, metric: str, base: dict[str, Any], result: dict[str, Any]) -> float:
        if metric == "loss":
            return result["loss"]
        if metric == "broken":
            return len(self._diff(base, result)[1])
        if metric == "accuracy":
            return result["correct"] * 100 / result["total"]
        side = int(metric[-1])
        y = self.data["val"][1].tolist()
        hits = [p == side for p, i in zip(result["pred"], self.part_ids(result.get("part"))) if y[i] == side]
        return sum(hits) * 100 / max(1, len(hits))

    def _diff(self, base: dict[str, Any], result: dict[str, Any]) -> tuple[list[int], list[int], list[int]]:
        """The points fixed, broken and still wrong, as positions in validation."""
        if base.get("part") != result.get("part"):
            raise ValueError("Results on different parts of validation cannot be compared.")
        y = self.data["val"][1].tolist()
        ok = {i: (a == y[i], b == y[i]) for i, a, b in zip(self.part_ids(result.get("part")), base["pred"], result["pred"])}
        return ([i for i, o in ok.items() if o == (False, True)], [i for i, o in ok.items() if o == (True, False)],
                [i for i, o in ok.items() if o == (False, False)])

    def _points(self, ids: list[int], most: int) -> str:
        x, y = self.data["val"]
        more = f" and {len(ids) - most} more" if len(ids) > most else ""
        return ", ".join(f"({x[i][0]:.3f}, {x[i][1]:.3f}, {int(y[i])})" for i in ids[:most]) + more or "none"

    def llm_line(self, base: dict[str, Any], result: dict[str, Any]) -> str:
        fixed, broken, _ = self._diff(base, result)
        return (f"{result['correct']} correct out of {result['total']} (with the starting weights, {base['correct']}); "
                f"{len(fixed)} points fixed and {len(broken)} broken")

    def llm_effect(self, base: dict[str, Any], result: dict[str, Any]) -> str:
        fixed, broken, still = self._diff(base, result)
        return "\n".join([f"Result: {self.llm_line(base, result)}.", "Points as (x, y, true class).",
                          f"Fixed ({len(fixed)}): {self._points(fixed, 60)}",
                          f"Broken ({len(broken)}): {self._points(broken, 60)}",
                          f"Still wrong ({len(still)}): {self._points(still, 60)}"])

    def arch_context(self) -> str:
        n = {k: len(v[1]) for k, v in self.data.items()}
        return ("Task: classify points (x, y) into classes 0 and 1 with an MLP with 2 inputs and 1 sigmoid output.\n"
                f"Data: {n.get('train', 0)} points to train and {n['val']} for validation. "
                "All results are on validation.")

    def arch_line(self, t: dict[str, Any], known: bool = True) -> str:
        """The result of training an architecture, in one line. With `known` false it does not say which one it is."""
        r = t["runs"][t["median"]]
        hits = f"{t['low']}" if t["low"] == t["high"] else f"between {t['low']} and {t['high']}"
        with speak("en"):
            name = f"{describe(t['layers'])}, {t['params']} parameters: " if known else ""
        return (f"{name}{hits} correct out of {t['val']['total']} depending on the seed; loss {r['train_loss']:.4g} on training "
                f"and {r['loss']:.4g} on validation")

    def arch_effect(self, t: dict[str, Any], ref: dict[str, Any] | None = None, known: bool = True) -> str:
        y = self.data["val"][1].tolist()
        lines = [self.arch_line(t, known) + ".", "Validation points as (x, y, true class):"]
        if ref:
            fixed, broken, _ = self._diff(ref["val"], t["val"])
            lines += [f"Fixed compared with the reference ({len(fixed)}): {self._points(fixed, 40)}",
                      f"Broken compared with the reference ({len(broken)}): {self._points(broken, 40)}"]
        wrong = [i for i, p in enumerate(t["val"]["pred"]) if p != y[i]]
        return "\n".join([*lines, f"Misclassified ({len(wrong)}): {self._points(wrong, 60)}"])

    def test_of(self, t: dict[str, Any]) -> dict[str, Any]:
        """The test result of a trained architecture. Only measured on saving."""
        net = MLP2D(self.with_network(t["layers"], t["state"], "", None))
        steps = net.evaluate(t["state"], "test")
        while True:
            try:
                next(steps)
            except StopIteration as end:
                return end.value

    def _activations(self) -> str:
        acts = [x["activation"] for x in self.layers]
        if len(set(acts)) == 1:
            return f"{acts[0]} activation"
        return f"activations per layer {', '.join(acts)}" if acts else "no hidden layers"

    def llm_task(self) -> str:
        return "\n".join([
            f"Network: MLP {'-'.join(map(str, self.sizes))}, {self._activations()}, sigmoid output.",
            "Task: classify points (x, y) into classes 0 and 1. The output is P(class 1), with a 0.5 threshold.",
            "weight[i, j] connects input j to neuron i. bias[i] is the bias of neuron i."])

    def llm_examples(self, result: dict[str, Any]) -> str:
        wrong = self._diff(result, result)[2]
        right = [i for i in self.part_ids(result.get("part")) if i not in set(wrong)]
        return "\n".join([f"Validation: {result['correct']} correct out of {result['total']}.",
                          f"Misclassified points, as (x, y, true class): {self._points(wrong, 80)}",
                          f"Sample of correctly classified points: {self._points(right[:40], 40)}"])

    def llm_data(self, result: dict[str, Any]) -> list[dict[str, Any]]:
        """The points of a result as data, for a protocol in Python."""
        x, y = self.data["val"]
        return [{"x": [round(v, 4) for v in x[i].tolist()], "class": int(y[i]), "predicted": p}
                for i, p in zip(self.part_ids(result.get("part")), result["pred"])]


FAMILIES: dict[str, type] = {FORMAT: MLP2D, FORMAT_2: MLP2D}  # The `format` of a file says which class opens it.


EXAMPLE = Path(__file__).parent / "examples" / "mlp-2d.pt"  # Trained beforehand, with room for improvement on purpose.


def load_model(path: Path) -> Adapter:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    kind = blob.get("format") if isinstance(blob, dict) else None
    if not isinstance(kind, str) or kind not in FAMILIES:
        raise ValueError("The file is not a model of a known family.")
    return FAMILIES[kind](blob)


def moons(n: int, noise: float, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    t = rng.uniform(0, np.pi, n)
    y = np.arange(n) % 2
    x = np.where(y == 0, np.cos(t), 1 - np.cos(t))
    z = np.where(y == 0, np.sin(t), 0.5 - np.sin(t))
    pts = np.stack([x, z], 1) + rng.normal(0, noise, (n, 2))
    return torch.tensor(pts, dtype=torch.float32), torch.tensor(y, dtype=torch.int64)


def train_example(path: Path, seed: int = 7, steps: int = 150) -> None:
    """Trains the example MLP. It stops early on purpose, to leave room for improvement."""
    rng = np.random.default_rng(seed)
    data = {"train": moons(400, 0.2, rng), "val": moons(200, 0.2, rng), "test": moons(200, 0.2, rng)}
    sizes = [2, 8, 8, 1]
    gen = torch.Generator().manual_seed(seed)
    state: State = {}
    for i in range(1, len(sizes)):
        a, b = sizes[i - 1], sizes[i]
        state[f"capa{i}.weight"] = torch.randn(b, a, generator=gen) / a**0.5
        state[f"capa{i}.bias"] = torch.zeros(b)
    blob = {"format": FORMAT, "sizes": sizes, "activation": "tanh", "state": state, "data": data,
            "note": tr(f"Example MLP trained for {steps} steps on synthetic data (two moons, seed {seed}).",
                       f"MLP d'exemple entrenat {steps} passos amb dades sintètiques (dues llunes, llavor {seed}).")}
    model = MLP2D(blob)
    for p in state.values():
        p.requires_grad_(True)
    opt = torch.optim.SGD(list(state.values()), lr=0.1)
    x, y = data["train"]
    for _ in range(steps):
        opt.zero_grad()
        nn.functional.binary_cross_entropy(model._forward(state, x), y.float()).backward()
        opt.step()
    blob["state"] = {k: v.detach().clone() for k, v in state.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, path)
