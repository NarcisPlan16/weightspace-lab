"""Arquitectures: capes ocultes amb neurones i activació. L'entrada i la sortida les fixa la tasca."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from .activations import canonical
from .activations import operations as activation_cost
from .problem import Problem

Layers = list[dict[str, Any]]
CEILING = 1_000_000  # Topall tècnic de paràmetres, perquè una proposta desmesurada no bloquegi l'ordinador.


class Size(BaseModel):
    """La mida màxima. None vol dir sense límit."""
    layers: int | None = Field(8, ge=0, le=1000)
    units: int | None = Field(256, ge=1, le=CEILING)
    params: int | None = Field(4000, ge=1, le=CEILING)


def params(layers: Layers, inputs: int = 2, outputs: int = 1) -> int:
    total, a = 0, inputs
    for b in (*(x["units"] for x in layers), outputs):
        total, a = total + a * b + b, b
    return total


def operations(layers: Layers, inputs: int = 2, outputs: int = 1) -> int:
    """Cost de classificar un punt: un producte i una suma per pes (el biaix hi va inclòs) i les activacions."""
    total, a = outputs, inputs  # La sigmoide de la sortida.
    for x in layers:
        total, a = total + 2 * a * x["units"] + x["units"] * activation_cost(x["activation"]), x["units"]
    return total + 2 * a * outputs


def num(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def check(layers: Any, size: Size) -> Layers:
    """Valida una arquitectura i n'escriu les activacions sempre igual."""
    if not isinstance(layers, list) or not all(isinstance(x, dict) for x in layers):
        raise Problem("L'arquitectura ha de ser una llista de capes.", 422)
    if size.layers is not None and len(layers) > size.layers:
        raise Problem(f"Té {len(layers)} capes ocultes i el màxim és {size.layers}.", 422)
    out = []
    for i, x in enumerate(layers, 1):
        n, act = x.get("units"), x.get("activation")
        if type(n) is not int or n < 1:
            raise Problem(f"Capa {i}: les neurones han de ser un enter més gran que 0.", 422)
        if n > CEILING:
            raise Problem(f"Capa {i}: té massa neurones. El màxim és {num(min(size.units or CEILING, CEILING))}.", 422)
        if size.units is not None and n > size.units:
            raise Problem(f"Capa {i}: té {num(n)} neurones i el màxim és {num(size.units)}.", 422)
        if not isinstance(act, str):
            raise Problem(f"Capa {i}: falta l'activació.", 422)
        try:
            out.append({**x, "activation": canonical(act)})
        except Problem as e:
            raise Problem(f"Capa {i}: {e.message}", 422) from None
    most = min(size.params or CEILING, CEILING)
    if params(out) > most:
        raise Problem(f"Té {num(params(out))} paràmetres i el màxim és {num(most)}.", 422)
    return out


def _same(a: dict[str, Any], b: dict[str, Any]) -> int:
    return (a["units"] != b["units"]) + ("".join(a["activation"].split()) != "".join(b["activation"].split()))


def edits(a: Layers, b: Layers) -> int:
    """Canvis per passar d'una arquitectura a l'altra: afegir o treure una capa, l'amplada o l'activació."""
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
    return f"{shape} ({', '.join(x['activation'] for x in layers) or 'sense capes ocultes'})"
