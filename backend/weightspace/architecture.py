"""Architectures: hidden layers with units and activation. The task fixes input and output."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from .activations import canonical
from .activations import operations as activation_cost
from .i18n import both, tr
from .problem import Problem

Layers = list[dict[str, Any]]
CEILING = 1_000_000  # Hard cap on parameters, so that an oversized proposal cannot freeze the computer.


class Size(BaseModel):
    """The maximum size. None means no limit."""
    layers: int | None = Field(8, ge=0, le=1000)
    units: int | None = Field(256, ge=1, le=CEILING)
    params: int | None = Field(4000, ge=1, le=CEILING)


def params(layers: Layers, inputs: int = 2, outputs: int = 1) -> int:
    total, a = 0, inputs
    for b in (*(x["units"] for x in layers), outputs):
        total, a = total + a * b + b, b
    return total


def operations(layers: Layers, inputs: int = 2, outputs: int = 1) -> int:
    """Cost of classifying a point: a product and a sum per weight (bias included) plus the activations."""
    total, a = outputs, inputs  # The output sigmoid.
    for x in layers:
        total, a = total + 2 * a * x["units"] + x["units"] * activation_cost(x["activation"]), x["units"]
    return total + 2 * a * outputs


def num(n: int) -> str:
    return tr(f"{n:,}", f"{n:,}".replace(",", "."))


def check(layers: Any, size: Size) -> Layers:
    """Validates an architecture and writes its activations always the same way."""
    if not isinstance(layers, list) or not all(isinstance(x, dict) for x in layers):
        raise Problem("The architecture must be a list of layers.", "L'arquitectura ha de ser una llista de capes.", 422)
    if size.layers is not None and len(layers) > size.layers:
        raise Problem(f"It has {len(layers)} hidden layers and the maximum is {size.layers}.",
                      f"Té {len(layers)} capes ocultes i el màxim és {size.layers}.", 422)
    out = []
    for i, x in enumerate(layers, 1):
        n, act = x.get("units"), x.get("activation")
        if type(n) is not int or n < 1:
            raise Problem(f"Layer {i}: the number of units must be an integer greater than 0.",
                          f"Capa {i}: les neurones han de ser un enter més gran que 0.", 422)
        if n > CEILING:
            raise Problem(*both(lambda: tr(f"Layer {i}: too many units. The maximum is {num(min(size.units or CEILING, CEILING))}.",
                                           f"Capa {i}: té massa neurones. El màxim és {num(min(size.units or CEILING, CEILING))}.")), 422)
        if size.units is not None and n > size.units:
            raise Problem(*both(lambda: tr(f"Layer {i}: it has {num(n)} units and the maximum is {num(size.units)}.",
                                           f"Capa {i}: té {num(n)} neurones i el màxim és {num(size.units)}.")), 422)
        if not isinstance(act, str):
            raise Problem(f"Layer {i}: the activation is missing.", f"Capa {i}: falta l'activació.", 422)
        try:
            out.append({**x, "activation": canonical(act)})
        except Problem as e:
            raise Problem(f"Layer {i}: {e.en}", f"Capa {i}: {e.ca}", 422) from None
    most = min(size.params or CEILING, CEILING)
    if params(out) > most:
        raise Problem(*both(lambda: tr(f"It has {num(params(out))} parameters and the maximum is {num(most)}.",
                                       f"Té {num(params(out))} paràmetres i el màxim és {num(most)}.")), 422)
    return out


def _same(a: dict[str, Any], b: dict[str, Any]) -> int:
    return (a["units"] != b["units"]) + ("".join(a["activation"].split()) != "".join(b["activation"].split()))


def edits(a: Layers, b: Layers) -> int:
    """Edits from one architecture to another: adding or removing a layer, the width or the activation."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + _same(x, y)))
    return row[-1]


def signature(layers: Layers) -> str:
    return ";".join(f"{x['units']}:{''.join(x['activation'].split())}" for x in layers)


def describe(layers: Layers) -> str:
    shape = "-".join(map(str, (2, *(x["units"] for x in layers), 1)))
    return f"{shape} ({', '.join(x['activation'] for x in layers) or tr('no hidden layers', 'sense capes ocultes')})"
