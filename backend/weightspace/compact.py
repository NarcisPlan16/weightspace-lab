"""Weights as text for an LLM: whole numbers with one scale per matrix, about half the size of decimals."""
from __future__ import annotations

import math

import torch

from .maps import largest

WRITTEN = 200_000  # Values that are written only to count their tokens.


def compact(name: str, t: torch.Tensor, digits: int = 3) -> str:
    """One header line and the values as integers: value = integer × scale.
    The rounding error is at most 0.5 % of the largest value in the matrix (with 3 digits)."""
    t = t.detach().double()
    exp = _exponent(largest(t), digits)
    shape = " x ".join(map(str, t.shape))
    what = "all values in one line" if t.dim() < 2 else "one line per row (neuron)"
    if not t.dim():
        shape, what = "a single number", "its value"
    elif t.dim() > 2:
        what = "one line per position of the first dimension, with the other dimensions flattened in order, the last one fastest"
    rows = t.reshape(1, -1) if t.dim() < 2 else t.reshape(t.shape[0], -1)
    whole = torch.round(rows * 10.0 ** -exp).tolist()
    lines = [" ".join(str(int(v)) if math.isfinite(v) else str(v) for v in row) for row in whole]
    return "\n".join([f"{name} ({shape}), scale 1e{exp}: {what}", *lines])


def _exponent(top: float, digits: int) -> int:
    """The largest value gets `digits` significant figures."""
    return math.floor(math.log10(top)) - (digits - 1) if top > 0 and math.isfinite(top) else 0


def estimate_tokens(text: str) -> int:
    """On the high side: digits use many tokens."""
    return _tokens(len(text))


def _tokens(chars: float) -> int:
    return math.ceil(chars / 1.5)


def weight_tokens(state: dict[str, torch.Tensor]) -> int:
    """The tokens of all the weights written with `compact`. Above `WRITTEN` values they are not written, which would take
    minutes: the length is worked out from a sample of each parameter."""
    total = sum(t.numel() for t in state.values())
    if total <= WRITTEN:
        return estimate_tokens("\n".join(compact(k, t) for k, t in state.items()))
    seed = torch.Generator().manual_seed(0)  # The same answer every time.
    chars = 0.0
    for name, t in state.items():
        chars += len(name) + 80  # The heading.
        if not t.numel():
            continue
        lo, hi = torch.aminmax(t.to(torch.uint8) if t.dtype == torch.bool else t)
        top = max(abs(float(lo)), abs(float(hi)))
        exp = _exponent(top if math.isfinite(top) else largest(t), 3)
        k = math.ceil(WRITTEN * t.numel() / total)
        some = t.detach().reshape(-1)
        if k < t.numel():
            some = some[torch.randint(t.numel(), (k,), generator=seed)]
        whole = torch.round(some.double() * 10.0 ** -exp).nan_to_num(nan=100, posinf=100, neginf=-100)  # "nan" is as long as 100.
        # Its digits, the minus sign and the space or line break after it.
        each = whole.abs().clamp(min=1).log10().floor() + 2 + (whole < 0)
        chars += float(each.mean()) * t.numel()
    return _tokens(chars)
