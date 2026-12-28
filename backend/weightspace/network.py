"""The default network of a card: its layers one after another, computed with the tensors of a state."""
from __future__ import annotations

from typing import Any

import torch

from .activations import resolve
from .card import Network
from .i18n import tr
from .problem import Problem

State = dict[str, torch.Tensor]
ROLES = ("weight", "bias")


class Chain:
    """A layer is told from the others by the prefix of its tensors, which is its id. Only linear ones are computed so far."""

    def __init__(self, network: Network):
        if network.kind != "layers":
            raise Problem("Networks written in Python cannot be run yet.", "Encara no es poden executar xarxes escrites en Python.", 422)
        for x in network.layers:
            if x.type != "linear":
                raise Problem(f"Layers of type “{x.type}” cannot be computed yet.",
                              f"Encara no es poden calcular les capes de tipus «{x.type}».", 422)
        self.layers = network.layers
        self.ids = [x.params for x in self.layers]
        self._fns = [resolve(x.activation) if x.activation else None for x in self.layers]

    def _run(self, state: State, x: torch.Tensor, start: int, stop: int, last: bool = True) -> torch.Tensor:
        """Through the layers from `start` to before `stop`. Without `last`, the last layer of the network is left without
        its activation."""
        for i in range(start, stop):
            x = x @ state[f"{self.ids[i]}.weight"].T + state[f"{self.ids[i]}.bias"]
            fn = self._fns[i]
            if fn and (last or i < len(self.ids) - 1):
                x = fn(x)
        return x

    def logits(self, state: State, x: torch.Tensor) -> torch.Tensor:
        """The output before the last activation."""
        return self._run(state, x, 0, len(self.ids), last=False)

    def forward(self, state: State, x: torch.Tensor) -> torch.Tensor:
        return self._run(state, x, 0, len(self.ids))

    def activations(self, state: State, layer: str, x: torch.Tensor) -> torch.Tensor:
        """The output of a layer for some inputs: one row per input."""
        return self._run(state, x, 0, self.ids.index(layer) + 1)

    def logits_from(self, state: State, layer: str, a: torch.Tensor) -> torch.Tensor:
        """The logits when the output of a layer is `a`."""
        return self._run(state, a, self.ids.index(layer) + 1, len(self.ids), last=False)

    def structure(self, state: State) -> list[dict[str, Any]]:
        """The layers of `structure()`, with the shapes that their tensors have."""
        out = []
        for i, x in enumerate(self.layers, 1):
            params = [{"name": f"{x.params}.{role}", "role": role, "shape": list(state[f"{x.params}.{role}"].shape)} for role in ROLES]
            outputs, inputs = params[0]["shape"]
            out.append({
                "id": x.params,
                "name": tr("Output", "Sortida") if i == len(self.layers) else tr(f"Layer {i}", f"Capa {i}"),
                "type": "Linear",
                "inputs": inputs,
                "outputs": outputs,
                "activation": x.activation or "identity",
                "size": sum(state[p["name"]].numel() for p in params),
                "params": params,
            })
        return out
