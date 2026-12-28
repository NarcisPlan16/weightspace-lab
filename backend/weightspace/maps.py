"""A large matrix summarised in zones, so that it can be drawn. A tensor of more than two dimensions is seen as the matrix
of its first two, for a position in the others."""
from __future__ import annotations

from typing import Any

import torch

from .problem import Problem


def plane(t: torch.Tensor, at: list[int] | None = None) -> torch.Tensor:
    """The matrix or vector at a position of the dimensions from the third on: the first one if it is not given."""
    rest = t.shape[2:]
    at = [0] * len(rest) if at is None else at
    if len(at) != len(rest) or not all(0 <= i < s for i, s in zip(at, rest)):
        raise Problem(f"“at” must have a position for each dimension from the third on of the shape {list(t.shape)}.",
                      f"«at» ha de tenir una posició per a cada dimensió a partir de la tercera de la forma {list(t.shape)}.", 422)
    if not t.dim():
        return t.reshape(1)
    return t[(slice(None), slice(None), *at)] if rest else t


def differs(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Where two tensors hold different values. NaN, unequal to itself, is the same as NaN."""
    d = a != b
    return d & ~(a.isnan() & b.isnan()) if a.is_floating_point() else d


def largest(t: torch.Tensor) -> float:
    """The largest absolute value among the finite ones. 0 if there is none."""
    t = t[torch.isfinite(t)]
    return float(t.double().abs().max()) if t.numel() else 0.0


def summarise(t: torch.Tensor, rows: int, cols: int) -> dict[str, Any]:
    """Splits a matrix in at most rows × cols zones and gives the signed mean and the largest absolute value of each.

    `rows` and `cols` of the result are the limits of the zones. A vector is one column. A zone with some value that is not
    finite has no mean and no peak.
    """
    t = t.detach().reshape(t.shape[0], -1).double()
    (ri, rlim), (ci, clim) = (_zones(n, most) for n, most in zip(t.shape, (rows, cols)))

    def fold(x: torch.Tensor, how: str) -> torch.Tensor:
        for dim, (index, lim) in enumerate(((ri, rlim), (ci, clim))):
            shape = [len(lim) - 1 if d == dim else n for d, n in enumerate(x.shape)]
            view = index.view([-1 if d == dim else 1 for d in range(2)]).expand_as(x)
            x = x.new_zeros(shape).scatter_reduce_(dim, view, x, how, include_self=False)
        return x

    sizes = torch.outer(rlim.diff(), clim.diff())
    bad = ~torch.isfinite(t)
    spoilt = fold(bad.double(), "sum") > 0
    held = t.masked_fill(bad, 0)

    def zones(x: torch.Tensor) -> list[list[float | None]]:
        return [[None if b else v for v, b in zip(row, spoils)] for row, spoils in zip(x.tolist(), spoilt.tolist())]

    return {"shape": list(t.shape), "rows": rlim.tolist(), "cols": clim.tolist(), "mean": zones(fold(held, "sum") / sizes),
            "peak": zones(fold(held.abs(), "amax")), "max": largest(t)}


def differences(a: torch.Tensor, b: torch.Tensor, rows: int = 32, cols: int = 32, at: list[int] | None = None) -> dict[str, Any]:
    """How many values differ between two tensors of the same shape, in all and in each zone of `summarise` of the matrix `at`."""
    differ = differs(a, b)
    d = plane(differ, at)
    d = d.reshape(d.shape[0], -1)
    (_, rlim), (ci, clim) = (_zones(n, most) for n, most in zip(d.shape, (rows, cols)))
    # Band by band, so that a tensor that changes whole does not need the position of every value.
    bands = torch.stack([d[i:j].sum(0) for i, j in zip(rlim[:-1], rlim[1:])])
    zones = bands.new_zeros(len(rlim) - 1, len(clim) - 1).index_add_(1, ci, bands)
    return {"count": int(differ.sum()), "zones": zones.tolist()}


def _zones(n: int, most: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The zone of each of the n positions, and where each zone starts, with n at the end. No zone is empty."""
    k = min(n, most)
    lim = torch.arange(k + 1) * n // k
    return torch.repeat_interleave(torch.arange(k), lim.diff()), lim
