"""How the networks of the scripts and tests are trained. The app never imports this.

    python backend/scripts/recipe.py            # writes the shipped example again
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weightspace.adapters import EXAMPLE, FORMAT, MLP2D  # noqa: E402
from weightspace.problem import Problem  # noqa: E402

LR = 0.01
STEPS = 3000
EVERY = 10  # Steps between checks.
PATIENCE = 500  # Steps without the loss on the held-out points improving by DELTA.
DELTA = 1e-4
HELD = 80  # Training points that only decide when to stop.
State = dict[str, torch.Tensor]
BROKEN = ("Training produced non-finite values. Try another activation.",
          "L'entrenament ha donat valors no finits. Prova una altra activació.")


def moons(n: int, noise: float, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    t = rng.uniform(0, np.pi, n)
    y = np.arange(n) % 2
    x = np.where(y == 0, np.cos(t), 1 - np.cos(t))
    z = np.where(y == 0, np.sin(t), 0.5 - np.sin(t))
    pts = np.stack([x, z], 1) + rng.normal(0, noise, (n, 2))
    return torch.tensor(pts, dtype=torch.float32), torch.tensor(y, dtype=torch.int64)


@torch.enable_grad()
def train_example(path: Path, seed: int = 7, steps: int = 150) -> None:
    """Trains the example MLP. It stops early on purpose, to leave room for improvement."""
    rng = np.random.default_rng(seed)
    data = {"train": moons(400, 0.2, rng), "val": moons(200, 0.2, rng), "test": moons(200, 0.2, rng)}
    sizes = [2, 8, 8, 1]
    gen = torch.Generator().manual_seed(seed)
    state: State = {}
    for i in range(1, len(sizes)):
        a, b = sizes[i - 1], sizes[i]
        state[f"capa{i}.weight"] = torch.randn(b, a, generator=gen) / a**0.5
        state[f"capa{i}.bias"] = torch.zeros(b)
    note = {"en": f"Example MLP trained for {steps} steps on synthetic data (two moons, seed {seed}).",
            "ca": f"MLP d'exemple entrenat {steps} passos amb dades sintètiques (dues llunes, llavor {seed})."}
    blob = {"format": FORMAT, "sizes": sizes, "activation": "tanh", "state": state, "data": data, "note": note}
    model = MLP2D(blob)
    for p in state.values():
        p.requires_grad_(True)
    opt = torch.optim.SGD(list(state.values()), lr=0.1)
    x, y = data["train"]
    for _ in range(steps):
        opt.zero_grad()
        F.binary_cross_entropy(model._forward(state, x), y.float()).backward()
        opt.step()
    blob["state"] = {k: v.detach().clone() for k, v in state.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, path)


def initial(sizes: list[int], seed: int) -> State:
    """Uniform weights and biases in ±1/√inputs. With its own generator, so the global seed plays no part."""
    g = torch.Generator().manual_seed(seed)
    state = {}
    for i, (a, b) in enumerate(zip(sizes, sizes[1:]), 1):
        state[f"capa{i}.weight"] = (torch.rand(b, a, generator=g) * 2 - 1) / a**0.5
        state[f"capa{i}.bias"] = (torch.rand(b, generator=g) * 2 - 1) / a**0.5
    return state


@torch.enable_grad()
def train(net: MLP2D, seed: int = 0) -> State:
    """Trains the network from scratch on its training points and returns the best weights on the held-out ones,
    which are always the same."""
    x, y = net.data["train"]
    y = y.float()
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))
    used, held = order[:-HELD], order[-HELD:]
    a, b = x[used], y[used]
    state = initial(net.sizes, seed)
    for p in state.values():
        p.requires_grad_(True)
    opt = torch.optim.Adam(list(state.values()), lr=LR)
    best, best_step, kept = float("inf"), 0, {}
    for step in range(1, STEPS + 1):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(net._logits(state, a), b)
        loss.backward()
        opt.step()
        if step % EVERY and step != STEPS:
            continue
        with torch.no_grad():
            now = float(F.binary_cross_entropy_with_logits(net._logits(state, x[held]), y[held]))
        if not torch.isfinite(loss) or not np.isfinite(now):
            raise Problem(*BROKEN, 422)
        if not kept or now < best - DELTA:
            best, best_step, kept = now, step, {k: v.detach().clone() for k, v in state.items()}
        elif step - best_step >= PATIENCE:
            break
    return kept


if __name__ == "__main__":
    train_example(EXAMPLE)
    print(f"Written to {EXAMPLE}.")
