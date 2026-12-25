"""A large matrix summarised in zones, so that it can be drawn."""
from __future__ import annotations

from typing import Any

import torch


def summarise(t: torch.Tensor, rows: int, cols: int) -> dict[str, Any]:
    """Splits a matrix in at most rows × cols zones and gives the signed mean and the largest absolute value of each.

    `rows` and `cols` of the result are the limits of the zones. A vector is one column.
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
    return {"shape": list(t.shape), "rows": rlim.tolist(), "cols": clim.tolist(), "mean": (fold(t, "sum") / sizes).tolist(),
            "peak": fold(t.abs(), "amax").tolist(), "max": float(t.abs().max())}


def _zones(n: int, most: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The zone of each of the n positions, and where each zone starts, with n at the end. No zone is empty."""
    k = min(n, most)
    lim = torch.arange(k + 1) * n // k
    return torch.repeat_interleave(torch.arange(k), lim.diff()), lim
