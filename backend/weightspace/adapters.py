"""Adapters: everything specific to one model family lives here."""
from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import nn

from .activations import resolve
from .blocks import outline
from .i18n import tr
from .problem import Problem
from .results import Result, compare, fingerprint, summary

State = dict[str, torch.Tensor]
Layers = list[dict[str, Any]]  # The hidden ones: `units` and `activation`.
Steps = Generator[float, None, dict[str, Any]]


@dataclass(frozen=True)
class Can:
    """What can be done with a model. The core asks this, never which family it is."""
    run: bool = True  # Compute its output.
    measure: bool = True  # Evaluate some weights.
    inspect: bool = False  # Look at its neurons: see `Inspectable`.
    examples: bool = False  # Its results say how each example does.
    halves: bool = False  # Validation splits into "explore" and "confirm": whoever explores only sees the first one.


class Adapter(Protocol):
    """What the core uses of any model. An adapter is built from the dictionary saved in the model's file."""

    family: str
    can: Can
    state: State
    origin: dict[str, Any] | None

    def structure(self) -> dict[str, Any]:
        """The layers in a flat list, and in `tree` the same ones nested in blocks (see `blocks.py`). Each layer has its `size`,
        the number of weights, and its `params`: [{"name", "role", "shape"}], with role "weight", "bias" or another word.
        `flow` is "series" if the top blocks run one after another, and "unknown" otherwise."""
    def view(self) -> dict[str, Any]:
        """Fixed data that the views of its results need, by the kind of view."""
    def evaluate(self, state: State, split: str, part: str | None = None) -> Steps:
        """Yields progress (0 to 1) and returns the result (see `results.py`). `part` is only given if `can.halves`."""
    def upgrade(self, old: dict[str, Any]) -> Result:
        """A result in the shape that versions saved before 0.4.0 have, in the one of now."""
    def metrics(self) -> list[dict[str, Any]]:
        """Validation metrics that can be criteria. `better` is "max" or "min"; the first is the default main one."""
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


class Inspectable(Adapter, Protocol):
    """What a model whose neurons can be looked at (`can.inspect`) has too."""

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
    can = Can(inspect=True, examples=True, halves=True)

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
        self.measured_with = {"network": fingerprint([self.sizes, acts]),
                              "evaluation": fingerprint("classification-1", *(t for s in ("val", "test") for t in self.data[s]))}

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
                "size": a * b + b,
                "params": [{"name": f"capa{i}.weight", "role": "weight", "shape": [b, a]},
                           {"name": f"capa{i}.bias", "role": "bias", "shape": [b]}],
            })
        return {
            "family": self.family,
            "inputs": ["x", "y"],
            "layers": layers,
            "tree": outline(layers, "series"),
            "flow": "series",
            "params": sum(x["size"] for x in layers),
            "note": tr(self.note["en"], self.note["ca"]),
        }

    def view(self) -> dict[str, Any]:
        points = {
            split: {"x": [[round(v, 4) for v in p] for p in self.data[split][0].tolist()],
                    "y": self.data[split][1].int().tolist()}
            for split in ("val", "test")
        }
        return {"boundary": {"points": points, "bounds": self.bounds}}

    def _result(self, split: str, ids: list[int], pred: list[int], loss: float | None) -> Result:
        y = self.data[split][1].tolist()
        examples = [{"id": i, "ok": p == y[i], "output": p} for i, p in zip(ids, pred, strict=True)]

        def hits(side: int | None = None) -> float:
            marks = [x["ok"] for x in examples if side is None or y[x["id"]] == side]
            return sum(marks) * 100 / max(1, len(marks))

        return {"split": split, "metrics": {"accuracy": hits(), "recall0": hits(0), "recall1": hits(1), **({} if loss is None else {"loss": loss})},
                "examples": examples}

    def upgrade(self, old: dict[str, Any]) -> Result:
        return {**self._result(old["split"], list(range(len(old["pred"]))), old["pred"], old.get("loss")),
                "views": [{"kind": "boundary", "grid": old["grid"]}]}

    @torch.no_grad()
    def evaluate(self, state: State, split: str, part: str | None = None) -> Steps:
        if part is not None and split != "val":
            raise ValueError("Only validation is split into parts.")
        ids = self.part_ids(part) if split == "val" else list(range(len(self.data[split][1])))
        x, y = (t[ids] for t in self.data[split])
        p = self._forward(state, x)
        if not torch.isfinite(p).all():
            raise Problem(*NOT_FINITE, 422)
        pred = (p >= 0.5).int()
        loss = nn.functional.binary_cross_entropy(p.double().clamp(1e-7, 1 - 1e-7), y.double())
        result = {**self._result(split, ids, pred.tolist(), round(float(loss), 6)), "measured_with": self.measured_with,
                  **({"part": part} if part else {})}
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
        return {**result, "views": [{"kind": "boundary", "grid": rows}]}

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

    def _points(self, ids: list[int], most: int) -> str:
        x, y = self.data["val"]
        more = f" and {len(ids) - most} more" if len(ids) > most else ""
        return ", ".join(f"({x[i][0]:.3f}, {x[i][1]:.3f}, {int(y[i])})" for i in ids[:most]) + more or "none"

    def llm_line(self, base: dict[str, Any], result: dict[str, Any]) -> str:
        fixed, broken, _ = compare(base, result)
        now, before = (summary(r)["examples"] for r in (result, base))
        return (f"{now['ok']} correct out of {now['total']} (with the starting weights, {before['ok']}); "
                f"{len(fixed)} points fixed and {len(broken)} broken")

    def llm_effect(self, base: dict[str, Any], result: dict[str, Any]) -> str:
        fixed, broken, still = compare(base, result)
        return "\n".join([f"Result: {self.llm_line(base, result)}.", "Points as (x, y, true class).",
                          f"Fixed ({len(fixed)}): {self._points(fixed, 60)}",
                          f"Broken ({len(broken)}): {self._points(broken, 60)}",
                          f"Still wrong ({len(still)}): {self._points(still, 60)}"])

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
        right, wrong = ([x["id"] for x in result["examples"] if x["ok"] == ok] for ok in (True, False))
        return "\n".join([f"Validation: {len(right)} correct out of {len(result['examples'])}.",
                          f"Misclassified points, as (x, y, true class): {self._points(wrong, 80)}",
                          f"Sample of correctly classified points: {self._points(right[:40], 40)}"])

    def llm_data(self, result: dict[str, Any]) -> list[dict[str, Any]]:
        """The points of a result as data, for a protocol in Python."""
        x, y = self.data["val"]
        return [{"x": [round(v, 4) for v in x[e["id"]].tolist()], "class": int(y[e["id"]]), "predicted": e["output"]}
                for e in result["examples"]]


FAMILIES: dict[str, type] = {FORMAT: MLP2D, FORMAT_2: MLP2D}  # The `format` of a file says which class opens it.


EXAMPLE = Path(__file__).parent / "examples" / "mlp-2d.pt"  # Trained beforehand, with room for improvement on purpose.


def load_model(path: Path) -> Adapter:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    kind = blob.get("format") if isinstance(blob, dict) else None
    if not isinstance(kind, str) or kind not in FAMILIES:
        raise ValueError("The file is not a model of a known family.")
    return FAMILIES[kind](blob)
