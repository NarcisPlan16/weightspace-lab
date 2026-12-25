"""Weights as text for an LLM: whole numbers with one scale per matrix, about half the size of decimals."""
from __future__ import annotations

import math

import torch


def compact(name: str, t: torch.Tensor, digits: int = 3) -> str:
    """One header line and the values as integers: value = integer × scale.
    The rounding error is at most 0.5 % of the largest value in the matrix (with 3 digits)."""
    t = t.detach().double()
    top = float(t.abs().max()) if t.numel() else 0.0
    # The largest value gets `digits` significant figures.
    exp = math.floor(math.log10(top)) - (digits - 1) if top > 0 and math.isfinite(top) else 0
    shape = " x ".join(map(str, t.shape))
    what = "all values in one line" if t.dim() < 2 else "one line per row (neuron)"
    rows = t.reshape(1, -1) if t.dim() < 2 else t.reshape(t.shape[0], -1)
    whole = torch.round(rows * 10.0 ** -exp).tolist()
    lines = [" ".join(str(int(v)) if math.isfinite(v) else str(v) for v in row) for row in whole]
    return "\n".join([f"{name} ({shape}), scale 1e{exp}: {what}", *lines])


def estimate_tokens(text: str) -> int:
    """On the high side: digits use many tokens."""
    return math.ceil(len(text) / 1.5)
