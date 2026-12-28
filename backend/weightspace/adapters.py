"""Adapters: everything specific to one model family lives here."""
from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch

from .activations import canonical, resolve
from .blocks import outline
from .card import Card, LayerCard, Network
from .evaluation import NOT_FINITE, Classification
from .i18n import tr
from .network import Chain, State
from .problem import Problem
from .results import Result, fingerprint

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
    # Measuring takes its time: opening a model does not wait for it, the original starts without results and saving a version
    # keeps only the validation already measured. The rest is measured by a job (see `measures.py`).
    on_demand: bool = False


class Adapter(Protocol):
    """What the core uses of any model. A family's adapter is built from the dictionary saved in the model's file.

    One that cannot be measured (`can.measure`) has no `evaluate`, `upgrade`, `llm_line` nor `export`. One with `pack(state, path)`
    writes its export with it, as a package to import. Only an adapter with a card has `described`, its card and the notes about it, and `save_card`.

    Optional too: `measured_with`, the fingerprints {"network", "evaluation"} of what measures now, or None while nothing does;
    it may change while the model is open, and results with other ones are not compared (without it, all count as of now).
    `measured_name`, what it is called in the list of measurements. `definitions()`, the metrics with their texts in both
    languages. `change(state)`, how much the output of a network that can be run and not measured moves."""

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

    def example(self, state: State, layer: str, id: int) -> dict[str, Any]:
        """One validation example: {"id", "count", "values" of the neurons of the layer, "input" or None, "target", "output"}."""

    def exploration(self) -> tuple[torch.Tensor, list[str]]:
        """The inputs of the exploration points and a short description of each one."""
    def activations(self, state: State, layer: str, x: torch.Tensor) -> torch.Tensor:
        """The values of the neurons of a layer for some inputs: one row per input."""
    def influence(self, state: State, layer: str) -> torch.Tensor:
        """Per neuron, gradient of the loss times activation, summed over the misclassified exploration points."""


FORMAT = "weightspace-mlp-2d-1"
FORMAT_2 = "weightspace-mlp-2d-2"  # One activation per layer, plus the origin when it comes from an architecture proposal.


class MLP2D:
    """The file, read as a card, the chain of its layers and the evaluation of its points."""

    family = "mlp-2d"
    can = Can(inspect=True, examples=True, halves=True)

    def __init__(self, blob: dict[str, Any]):
        if blob.get("format") not in (FORMAT, FORMAT_2):
            raise ValueError("The file is not a WeightSpace Lab 2D MLP.")
        self.sizes: list[int] = blob["sizes"]
        hidden = self.sizes[1:-1]
        acts = blob["activations"] if blob["format"] == FORMAT_2 else [blob["activation"]] * len(hidden)
        self.layers: Layers = [{"units": n, "activation": a} for n, a in zip(hidden, acts, strict=True)]
        for a in acts:
            resolve(a)  # An empty one is a mistake here, and no activation for a card.
        layers = [LayerCard(type="linear", params=f"capa{i}", activation=a, source="recognised")
                  for i, a in enumerate([*acts, "sigmoid"], 1)]
        self.card = Card(name=f"MLP {'-'.join(map(str, self.sizes))}", task="classification", inputs=["x", "y"],
                         network=Network(kind="layers", layers=layers))
        self.chain = Chain(self.card.network)
        self.origin: dict[str, Any] | None = blob.get("origin")
        self.state: State = blob["state"]
        self.data: dict[str, tuple[torch.Tensor, torch.Tensor]] = blob["data"]
        note = blob.get("note", "")
        self.note: dict[str, str] = note if isinstance(note, dict) else {"en": note, "ca": note}  # The example has both.
        self.evaluation = Classification(self.data)
        self.bounds = self.evaluation.bounds
        network = [self.sizes, [(x.type, x.params, canonical(x.activation)) for x in self.card.network.layers]]
        self.measured_with = {"network": fingerprint(network), "evaluation": self.evaluation.fingerprint}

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
        return self.chain.logits(state, x).squeeze(-1)

    def _forward(self, state: State, x: torch.Tensor) -> torch.Tensor:
        return self.chain.forward(state, x).squeeze(-1)

    def part_ids(self, part: str | None) -> list[int]:
        return self.evaluation.part_ids(part)

    def exploration(self) -> tuple[torch.Tensor, list[str]]:
        return self.evaluation.exploration()

    @torch.no_grad()
    def activations(self, state: State, layer: str, x: torch.Tensor) -> torch.Tensor:
        return self.chain.activations(state, layer, x)

    @torch.no_grad()
    def example(self, state: State, layer: str, id: int) -> dict[str, Any]:
        x, y = self.data["val"]
        if layer not in self.chain.ids:
            raise Problem(f"There is no layer “{layer}”.", f"No existeix la capa «{layer}».", 404)
        if not 0 <= id < len(y):
            raise Problem(f"There is no example {id}: validation goes from 0 to {len(y) - 1}.",
                          f"No existeix l'exemple {id}: la validació va de 0 a {len(y) - 1}.", 404)
        one = x[id:id + 1]
        return {"id": id, "count": len(y), "values": self.chain.activations(state, layer, one)[0].tolist(), "input": one[0].tolist(),
                "target": int(y[id]), "output": self._forward(state, one).tolist()}

    def influence(self, state: State, layer: str) -> torch.Tensor:
        if layer == self.chain.ids[-1]:
            raise Problem("Error influence only applies to hidden layers.",
                          "La influència en l'error només val per a capes ocultes.", 422)
        x, y = self.evaluation.mistakes(lambda x: self._forward(state, x))
        with torch.enable_grad():
            a = self.chain.activations(state, layer, x).detach().requires_grad_(True)
            loss = self.evaluation.loss(self.chain.logits_from(state, layer, a), y)
            grad, = torch.autograd.grad(loss, a)
        values = (grad * a.detach()).sum(0)
        if not torch.isfinite(values).all():
            raise Problem(*NOT_FINITE, 422)
        return values

    def structure(self) -> dict[str, Any]:
        layers = self.chain.structure(self.state)
        return {
            "family": self.family,
            "inputs": self.card.inputs,
            "layers": layers,
            "tree": outline(layers, "series"),
            "flow": "series",
            "params": sum(x["size"] for x in layers),
            "note": tr(self.note["en"], self.note["ca"]),
        }

    def view(self) -> dict[str, Any]:
        return self.evaluation.view()

    def upgrade(self, old: dict[str, Any]) -> Result:
        return self.evaluation.upgrade(old)

    def evaluate(self, state: State, split: str, part: str | None = None) -> Steps:
        return self.evaluation.evaluate(lambda x: self._forward(state, x), self.measured_with, split, part)

    def metrics(self) -> list[dict[str, Any]]:
        return self.evaluation.metrics()

    def llm_line(self, base: dict[str, Any], result: dict[str, Any]) -> str:
        return self.evaluation.llm_line(base, result)

    def llm_effect(self, base: dict[str, Any], result: dict[str, Any]) -> str:
        return self.evaluation.llm_effect(base, result)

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
        return self.evaluation.llm_examples(result)

    def llm_data(self, result: dict[str, Any]) -> list[dict[str, Any]]:
        return self.evaluation.llm_data(result)


FAMILIES: dict[str, type] = {FORMAT: MLP2D, FORMAT_2: MLP2D}  # The `format` of a file says which class opens it.


EXAMPLE = Path(__file__).parent / "examples" / "mlp-2d.pt"  # Trained beforehand, with room for improvement on purpose.


def load_model(path: Path) -> Adapter:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    kind = blob.get("format") if isinstance(blob, dict) else None
    if not isinstance(kind, str) or kind not in FAMILIES:
        raise ValueError("The file is not a model of a known family.")
    return FAMILIES[kind](blob)
