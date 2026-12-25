"""Training an architecture from scratch and comparing it with another without mistaking noise for improvement."""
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
EVERY = 10  # Steps between checks.
TICK = 0.1  # Most seconds without reporting between steps, so that a large network can be stopped too.
State = dict[str, torch.Tensor]
BROKEN = ("Training produced non-finite values. Try another activation.",
          "L'entrenament ha donat valors no finits. Prova una altra activació.")


class Recipe(BaseModel):
    """The same for the proposed network and the one it is compared with. No `patience` means it never stops early."""
    seeds: int = Field(5, ge=1, le=20)
    steps: int = Field(3000, ge=1, le=100_000)
    watch: Literal["loss", "accuracy"] = "loss"
    patience: int | None = Field(500, ge=1, le=100_000)
    delta: float = Field(1e-4, ge=0, le=1000, allow_inf_nan=False)
    held: int = Field(80, ge=20, le=200)


def initial(sizes: list[int], seed: int) -> State:
    """Uniform weights and biases in ±1/√inputs. With its own generator: the global seed is shared between threads."""
    g = torch.Generator().manual_seed(seed)
    state = {}
    for i, (a, b) in enumerate(zip(sizes, sizes[1:]), 1):
        state[f"capa{i}.weight"] = (torch.rand(b, a, generator=g) * 2 - 1) / a**0.5
        state[f"capa{i}.bias"] = (torch.rand(b, generator=g) * 2 - 1) / a**0.5
    return state


def split(n: int, recipe: Recipe) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Which points train and which decide when to stop. Always the same ones."""
    if recipe.patience is None:
        return torch.arange(n), None
    if n < 2 * recipe.held:
        raise Problem(f"There are {n} training points and {recipe.held} cannot be held out.",
                      f"Hi ha {n} punts d'entrenament i no se'n poden separar {recipe.held}.", 422)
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
    """Trains `state`. Yields progress and returns the weights that are kept and the step they were at."""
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
            raise Problem(*BROKEN, 422)
        if held is not None:
            with torch.no_grad():
                out = logits(state, x[held])
                now = float(F.binary_cross_entropy_with_logits(out, y[held]) if recipe.watch == "loss"
                            else -((out >= 0) == (y[held] > 0.5)).sum())
            if now != now or now == float("inf"):
                raise Problem(*BROKEN, 422)
            if kept is None or now < best - recipe.delta:
                best, best_step, kept = now, step, keep()
            elif step - best_step >= recipe.patience:
                break
        yield step / recipe.steps
        ticked = time.monotonic()
    return (keep(), recipe.steps) if kept is None else (kept, best_step)


def sign_test(fixed: int, broken: int) -> float:
    """Probability of seeing a difference this large or larger if each point flipped on a coin toss."""
    n = fixed + broken
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(fixed, broken) + 1)) / 2**n)


def verdict(new: dict[str, Any], ref: dict[str, Any], y: list[int]) -> dict[str, Any]:
    """Better or worse only if the seed ranges do not overlap and the changed points are not chance."""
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


SIZES = ("params", "params_cut", "ops_cut")  # Exact measures: they do not depend on the seeds.


def tied(a: dict[str, Any], b: dict[str, Any], metric: str, y: list[int]) -> bool:
    """Whether the difference may be chance: the verdict on hits and, if the main metric looks at something else, that too.
    Size has no randomness: when it is the main metric, it rules."""
    if metric in SIZES:
        return False
    if verdict(a, b, y)["kind"] != "tie":
        return False
    if metric == "loss":
        x, z = ([r["loss"] for r in t["runs"]] for t in (a, b))
        return min(x) <= max(z) and min(z) <= max(x)
    if metric.startswith("recall"):
        side = int(metric[-1])
        pairs = [(p == t, q == t) for p, q, t in zip(a["val"]["pred"], b["val"]["pred"], y) if t == side]
        return sign_test(pairs.count((True, False)), pairs.count((False, True))) >= 0.05
    return True
