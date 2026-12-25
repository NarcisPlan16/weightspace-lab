"""Entrenar una arquitectura des de zero i comparar-la amb una altra sense confondre la millora amb el soroll."""
from __future__ import annotations

import time
from collections.abc import Callable, Generator
from math import comb
from typing import Any, Literal

import torch
from pydantic import BaseModel, Field
from torch.nn import functional as F

from .problem import Problem

LR = 0.01
EVERY = 10  # Passos entre comprovacions.
TICK = 0.1  # Segons, com a màxim, sense avisar entre passos: així es pot aturar també una xarxa gran.
State = dict[str, torch.Tensor]
BROKEN = "L'entrenament ha donat valors no finits. Prova una altra activació."


class Recipe(BaseModel):
    """La mateixa per a la xarxa proposada i la de comparació. `patience` buit vol dir que no para sola."""
    seeds: int = Field(5, ge=1, le=20)
    steps: int = Field(3000, ge=1, le=100_000)
    watch: Literal["loss", "accuracy"] = "loss"
    patience: int | None = Field(500, ge=1, le=100_000)
    delta: float = Field(1e-4, ge=0, le=1000, allow_inf_nan=False)
    held: int = Field(80, ge=20, le=200)


def initial(sizes: list[int], seed: int) -> State:
    """Pesos i biaixos uniformes entre ±1/√entrades. Amb generador propi: la llavor global és compartida entre fils."""
    g = torch.Generator().manual_seed(seed)
    state = {}
    for i, (a, b) in enumerate(zip(sizes, sizes[1:]), 1):
        state[f"capa{i}.weight"] = (torch.rand(b, a, generator=g) * 2 - 1) / a**0.5
        state[f"capa{i}.bias"] = (torch.rand(b, generator=g) * 2 - 1) / a**0.5
    return state


def split(n: int, recipe: Recipe) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Quins punts entrenen i quins decideixen quan parar. Sempre els mateixos."""
    if recipe.patience is None:
        return torch.arange(n), None
    if n < 2 * recipe.held:
        raise Problem(f"Hi ha {n} punts d'entrenament i no se'n poden separar {recipe.held}.", 422)
    order = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    return order[:-recipe.held], order[-recipe.held:]


@torch.enable_grad()
def _step(logits: Callable[[State, torch.Tensor], torch.Tensor], state: State, opt: torch.optim.Optimizer,
          x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    opt.zero_grad()
    loss = F.binary_cross_entropy_with_logits(logits(state, x), y)
    loss.backward()
    opt.step()
    return loss.detach()


def fit(logits: Callable[[State, torch.Tensor], torch.Tensor], state: State, x: torch.Tensor, y: torch.Tensor,
        recipe: Recipe) -> Generator[float, None, tuple[State, int]]:
    """Entrena `state`. Fa `yield` del progrés i retorna els pesos que es queden i el pas on eren."""
    used, held = split(len(y), recipe)
    y = y.float()
    a, b = x[used], y[used]
    for p in state.values():
        p.requires_grad_(True)
    opt = torch.optim.Adam(list(state.values()), lr=LR)
    keep = lambda: {k: v.detach().clone() for k, v in state.items()}
    best, best_step, kept = float("inf"), 0, None
    ticked = time.monotonic()
    for step in range(1, recipe.steps + 1):
        loss = _step(logits, state, opt, a, b)
        if step % EVERY and step != recipe.steps:
            if time.monotonic() - ticked > TICK:
                yield step / recipe.steps
                ticked = time.monotonic()
            continue
        if not torch.isfinite(loss):
            raise Problem(BROKEN, 422)
        if held is not None:
            with torch.no_grad():
                out = logits(state, x[held])
                now = float(F.binary_cross_entropy_with_logits(out, y[held]) if recipe.watch == "loss"
                            else -((out >= 0) == (y[held] > 0.5)).sum())
            if now != now or now == float("inf"):
                raise Problem(BROKEN, 422)
            if kept is None or now < best - recipe.delta:
                best, best_step, kept = now, step, keep()
            elif step - best_step >= recipe.patience:
                break
        yield step / recipe.steps
        ticked = time.monotonic()
    return (keep(), recipe.steps) if kept is None else (kept, best_step)


def sign_test(fixed: int, broken: int) -> float:
    """Probabilitat de veure una diferència així o més gran si cada punt canviés a cara o creu."""
    n = fixed + broken
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(fixed, broken) + 1)) / 2**n)


def verdict(new: dict[str, Any], ref: dict[str, Any], y: list[int]) -> dict[str, Any]:
    """Millor o pitjor només si els rangs de les llavors no se solapen i els punts canviats no són atzar."""
    pairs = [(a == t, b == t) for a, b, t in zip(ref["val"]["pred"], new["val"]["pred"], y, strict=True)]
    fixed, broken = pairs.count((False, True)), pairs.count((True, False))
    p = sign_test(fixed, broken)
    kind = "tie"
    if min(len(new["runs"]), len(ref["runs"])) < 2:
        kind = None
    elif p < 0.05 and new["low"] > ref["high"] and fixed > broken:
        kind = "better"
    elif p < 0.05 and new["high"] < ref["low"] and broken > fixed:
        kind = "worse"
    return {"kind": kind, "p": p, "fixed": fixed, "broken": broken}
