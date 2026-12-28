"""Everything that is computed with a network that runs: it composes `network`, `datasets` and `measuring`. Here, in this
process; `runner.Runner` does the same in another one. Importable with only torch and numpy."""
from __future__ import annotations

import dataclasses
import math
import threading
from collections.abc import Generator
from contextvars import copy_context
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .problem import Problem

INPUTS = 256  # Generated to tell how much the output changes.
MOST = 200  # Numbers of one example that are sent to be shown.
TOLD, VALUES = 200, 64  # Exploration examples that are described to an LLM at once, and numbers of each.


class _Stopped(BaseException):
    """Nobody waits for the measurement any more. Not an Exception: the user's code must not catch it."""


class Bench:
    def __init__(self, network: dict | None, state: dict[str, Tensor], buffers: dict[str, Tensor], folder: Path | None,
                 evaluation: dict[str, Any] | None, aliases: dict[str, str] | None = None):
        from .measuring import Measurer
        from .network import Net

        self.state = state
        self.net = None if network is None else Net(network, state, buffers, folder, aliases)
        self._ran = False  # `net.ids` is only right once the network has run.
        self._wrong: tuple[dict[str, Tensor], set[int]] | None = None
        self.measurer = self.dataset = None
        self.batch = 1024
        if evaluation:
            spec = evaluation["spec"]
            self.measurer = Measurer(spec, Path(evaluation["folder"]), None)
            self.dataset = self.measurer.dataset
            self.batch = spec.get("batch") or self.batch

    @property
    def metrics(self) -> list[dict[str, Any]]:
        """They may grow with the first measurement: an evaluation.py only then shows whether it tells hits."""
        return self.measurer.metrics if self.measurer else []

    def info(self) -> dict[str, Any]:
        sizes = dict(self.dataset.sizes) if self.dataset else {"val": 0, "test": 0}
        shape = self.net.shape() if self.net else None
        out = self._try()
        output = None if out is None else list(out.shape[1:])
        return {"layers": list(self.net.ids) if self.net else [], "shape": shape, "output": output, "sizes": sizes,
                "halves": bool(self.dataset and self.dataset.halves), "metrics": self.metrics,
                "loss": bool(self.measurer and self.measurer.loss()), "notes": self.dataset.notes if self.dataset else []}

    def informing(self) -> Generator[float, None, dict[str, Any]]:
        """`info` for whoever is waiting for a measurement, as in `Runner`."""
        yield 0.0
        return self.info()

    def evaluate(self, state, split: str, part: str | None = None) -> Generator[float, None, dict]:
        """The measurer reports by calling, so it runs in a thread for this to be a generator."""
        measurer, forward = self._measurer(), self._forward(state)
        if not self._ran:
            self._try()  # So that a network that does not fit the data is explained as such.
        module = getattr(self.net, "module", None)
        done: dict[str, Any] = {}
        progress = [0.0]
        stop = threading.Event()

        def tick(fraction: float) -> None:
            if stop.is_set():
                raise _Stopped
            progress[0] = min(max(float(fraction), 0.0), 1.0)

        def work() -> None:
            try:
                with torch.no_grad():
                    done["result"] = measurer.evaluate(forward, module, split, part, tick)
            except BaseException as e:
                done["error"] = e

        thread = threading.Thread(target=copy_context().run, args=(work,), daemon=True)
        thread.start()
        try:
            while thread.is_alive():
                thread.join(0.1)
                if thread.is_alive():
                    yield progress[0]
        finally:
            stop.set()
        if "error" in done:
            raise done["error"]
        return done["result"]

    def exploration(self) -> tuple[Tensor, list[str]]:
        measurer = self._measurer()
        data = self._explored()
        return data.x, [measurer.describe(data, i) for i in range(len(data.ids))]

    def shown(self, ids: list[int] | None = None) -> list[dict[str, Any]]:
        """The exploration examples with these ids (the first ones, if None): {"id", "point" (its place), "line", "x", "target"}."""
        measurer, data = self._measurer(), self._explored()
        wanted = None if ids is None else set(ids)
        return [{"id": id, "point": i, "line": measurer.describe(data, i), "x": _plain(data.x[i].reshape(-1)[:VALUES]),
                 "target": None if data.y is None else _plain(data.y[i].reshape(-1)[:VALUES] if data.y[i].ndim else data.y[i])}
                for i, id in enumerate(data.ids) if wanted is None or id in wanted][:TOLD]

    def narrate(self, result: dict[str, Any]) -> str | None:
        """What the `describe` of the evaluation says of a result on the exploration examples. None if it has none."""
        measurer = self.measurer
        if not measurer or not measurer.code or not measurer.code.get("describe"):
            return None
        part = "explore" if self.dataset and self.dataset.halves else None
        return measurer.narrate(self._explored() if self.dataset else None, result, part)

    def _explored(self):
        dataset = self._dataset()
        return dataset.take("val", "explore" if dataset.halves else None)

    def activations(self, state, layer: str, x: Tensor) -> Tensor:
        net = self._layer(layer)
        with torch.no_grad():
            return torch.cat([net.activations(state, layer, piece) for piece in x.split(self.batch)])

    def influence(self, state, layer: str) -> Tensor:
        net, measurer, dataset = self._layer(layer), self._measurer(), self._dataset()
        loss = measurer.loss()
        if loss is None:
            raise Problem("The influence cannot be computed: this evaluation has no loss. Define “loss(output, data)” in its evaluation.py.",
                          "No es pot calcular la influència: l'avaluació no té pèrdua. Defineix «loss(output, data)» al seu evaluation.py.", 422)
        wrong = self._mistaken(state)
        data = dataset.take("val")
        rows = [i for i, id in enumerate(data.ids) if id in wrong]
        if not rows:
            return torch.zeros_like(self.activations(state, layer, data.x[:1])[0])
        total = 0
        for at in range(0, len(rows), self.batch):
            some = _rows(data, rows[at:at + self.batch])
            total = total + net.influence(state, layer, some.x, lambda out, some=some: loss(out, some))
        return total

    def _mistaken(self, state) -> set[int]:
        """Kept for the last weights: with an evaluation.py it is a whole measurement, and each layer would repeat it."""
        kept = self._wrong
        if not kept or kept[0].keys() != state.keys() or not all(torch.equal(t, state[k]) for k, t in kept[0].items()):
            self._wrong = kept = state, set(self.measurer.mistakes(self._forward(state)))
        return kept[1]

    def example(self, state, layer: str, id: int) -> dict[str, Any]:
        net, dataset = self._layer(layer), self._dataset()
        count = dataset.sizes["val"]
        if not 0 <= id < count:
            raise Problem(f"There is no validation example {id}: they go from 0 to {count - 1}.",
                          f"No hi ha cap exemple de validació {id}: van del 0 al {count - 1}.", 404)
        data = dataset.one("val", id)
        with torch.no_grad():
            values, output = net.activations(state, layer, data.x)[0], net.forward(state, data.x)[0]
        return {"id": id, "count": count, "values": _plain(values), "input": _plain(data.x[0]) if data.x[0].numel() <= MOST else None,
                "target": None if data.y is None else _plain(data.y[0]), "output": _plain(output.reshape(-1)[:MOST])}

    def change(self, state) -> dict[str, Any]:
        """How much the output moves from that of the original weights. It says nothing about being better."""
        if self.net is None:
            raise self._unrunnable()
        shape = self.net.shape()
        if shape is None and self.dataset and self.dataset.sizes.get("val"):
            shape = list(self.dataset.one("val", 0).x.shape[1:])
        if shape is None:
            raise Problem("The shape of one input is not known: write “shape” in [network] of the card.",
                          "No se sap quina forma té una entrada: escriu «shape» a [network] de la fitxa.", 422)
        x = torch.randn(INPUTS, *shape, generator=torch.Generator().manual_seed(0))
        self.net.check(x[:2])
        self._ran = True
        with torch.no_grad():
            a, b = (self.net.forward(s, x).double() for s in (self.state, state))
        apart = (a - b).abs()
        mean, most = apart.mean().item(), apart.max().item()
        if not math.isfinite(mean) or not math.isfinite(most):
            raise Problem("With these weights the output has values that are not finite.",
                          "Amb aquests pesos, la sortida té valors no finits.", 422)
        return {"relative": mean / (a.abs().mean().item() + 1e-12), "mean": mean, "max": most, "inputs": INPUTS}

    def close(self) -> None:
        pass  # There is nothing to let go of, unlike in `Runner`.

    def _try(self) -> Tensor | None:
        """Runs the network on an example of validation, or on zeros. With an evaluation.py a failure says nothing, as its code
        may prepare the data before giving it to the network."""
        if self.net is None:
            return None
        if self.dataset and self.dataset.sizes.get("val"):
            x = self.dataset.one("val", 0).x
        elif (shape := self.net.shape()) is not None:
            x = torch.zeros(1, *shape)
        else:
            return None
        try:
            out = self.net.check(x)
        except Problem:
            if getattr(self.measurer, "code", None):
                return None
            raise
        self._ran = True
        return out

    def _forward(self, state):
        if self.net is None:
            raise self._unrunnable()
        return lambda x: self.net.forward(state, x)

    def _layer(self, layer: str):
        if self.net is None:
            raise self._unrunnable()
        if not self._ran:
            self._try()
        if layer not in self.net.ids:
            raise Problem(f"The output of the layer “{layer}” cannot be looked at.", f"No es pot mirar la sortida de la capa «{layer}».", 404)
        return self.net

    def _unrunnable(self) -> Problem:
        return Problem("This model has no network that can be computed: describe it in [network] of the card.",
                       "Aquest model no té cap xarxa que es pugui calcular: descriu-la a [network] de la fitxa.", 422)

    def _measurer(self):
        if self.measurer is None:
            raise Problem("This model has no evaluation: choose one.", "Aquest model no té cap avaluació: tria'n una.", 422)
        return self.measurer

    def _dataset(self):
        if self.dataset is None:
            raise Problem("This evaluation has no data.", "Aquesta avaluació no té dades.", 422)
        return self.dataset


def _rows(data, rows: list[int]):
    """Some of the examples of a `Data`."""
    def pick(v):
        return None if v is None else [v[i] for i in rows] if isinstance(v, list) else v[rows]

    return dataclasses.replace(data, x=data.x[rows], y=pick(data.y), group=pick(data.group), ids=pick(data.ids),
                               extra={k: pick(v) for k, v in data.extra.items()})


def _plain(t: Tensor) -> Any:
    """As numbers that JSON can carry: what is not finite is left empty."""
    def clean(v):
        return [clean(x) for x in v] if isinstance(v, list) else None if isinstance(v, float) and not math.isfinite(v) else v

    return clean(t.tolist())
