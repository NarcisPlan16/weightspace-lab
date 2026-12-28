"""The example of the guide “Bring your own network”: a small autoencoder of eight sensors and the data to measure it.

    python backend/scripts/make_autoencoder.py            # writes into data/
    python backend/scripts/make_autoencoder.py --out mine

Three hidden causes move the eight sensors. The autoencoder learns to give back normal readings, so a large error says that
something is wrong: that is the alarm. It is trained for few steps on purpose, to leave room for improvement. Everything is
synthetic and always the same, and it takes a few seconds. Nothing that exists is overwritten.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weightspace import card, evaluations  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NAME = "sensor-autoencoder"
SENSORS = ["inlet temperature", "outlet temperature", "motor current", "vibration", "flow", "pressure", "rotor speed", "valve position"]
# How much each sensor follows the load, the room temperature and the demand.
MIX = [[0.2, 1.0, 0.0], [0.7, 0.7, 0.0], [1.0, 0.0, 0.2], [0.8, 0.0, -0.4], [0.1, 0.0, 1.0], [-0.3, 0.2, 0.9], [0.9, 0.1, 0.4], [0.3, -0.5, 0.8]]
RUN = 40  # Consecutive samples of one run of the machine.
SEED = 5
STEPS = 200
LAYERS = ["encoder.0", "encoder.2", "decoder.0", "decoder.2"]


def run_of(rng: np.random.Generator, faulty: bool) -> np.ndarray:
    """One run: the causes drift slowly, and in a faulty one a sensor reads too high or too low."""
    causes = [rng.normal(0, 1, 3)]
    for _ in range(RUN - 1):
        causes.append(0.9 * causes[-1] + rng.normal(0, 0.44, 3))
    x = np.tanh(0.6 * np.array(causes) @ np.array(MIX).T) + rng.normal(0, 0.05, (RUN, len(SENSORS)))
    if faulty:
        x[:, rng.integers(len(SENSORS))] += rng.choice([-1, 1]) * rng.uniform(0.35, 0.9)
    return x.astype(np.float32)


def data_of(rng: np.random.Generator, normal: int, faulty: int, first: int) -> dict[str, np.ndarray]:
    kinds = [False] * normal + [True] * faulty
    return {"x": np.concatenate([run_of(rng, f) for f in kinds]), "y": np.repeat(np.array(kinds, np.int64), RUN),
            "group": np.repeat(np.arange(first, first + len(kinds)), RUN)}


@torch.enable_grad()
def train(x: torch.Tensor) -> nn.Module:
    torch.manual_seed(SEED)
    net = nn.ModuleDict({"encoder": nn.Sequential(nn.Linear(8, 6), nn.Tanh(), nn.Linear(6, 3), nn.Tanh()),
                         "decoder": nn.Sequential(nn.Linear(3, 6), nn.Tanh(), nn.Linear(6, 8))})
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(STEPS):
        optimizer.zero_grad()
        (net["decoder"](net["encoder"](x)) - x).square().mean().backward()
        optimizer.step()
    return net


def build(out: Path) -> dict[str, Path]:
    """Writes `models/<name>/` and `evaluations/<name>/` in `out`, the data folder of the application."""
    model, evaluation = out / "models" / NAME, out / "evaluations" / NAME
    for path in (model, evaluation, out / "models" / f"{NAME}.pt"):
        if path.exists():
            raise SystemExit(f"{path} already exists and nothing is overwritten. Delete it or choose another folder with --out.")
    rng = np.random.default_rng(SEED)
    training = torch.from_numpy(data_of(rng, 60, 0, 0)["x"])
    splits = {"val": data_of(rng, 16, 8, 100), "test": data_of(rng, 16, 8, 200)}
    net = train(training)
    with torch.no_grad():
        error = lambda x: (net["decoder"](net["encoder"](x)) - x).square().mean(1)
        threshold = round(float(error(training).quantile(0.98)), 5)
        known = float(error(torch.from_numpy(splits["val"]["x"])).double().mean())

    model.mkdir(parents=True)
    torch.save(net.state_dict(), model / "weights.pt")
    layers = [card.LayerCard(type="linear", params=p, activation="" if p == LAYERS[-1] else "tanh", source="user") for p in LAYERS]
    found = card.Card(name="Sensor autoencoder", task="reconstruction", inputs=SENSORS, evaluation=NAME,
                      description="Gives back the readings of eight sensors of a machine. A large error is an alarm.",
                      network=card.Network(kind="layers", layers=layers), known=card.Known(metric="mse", value=round(known, 7)))
    (model / card.FILE).write_text(card.write(found), "utf-8", newline="\n")

    evaluation.mkdir(parents=True)
    arrays = {k: np.concatenate([splits[s][k] for s in splits]) for k in ("x", "y", "group")}
    np.savez_compressed(evaluation / "data.npz", **arrays, split=np.repeat(list(splits), [len(d["x"]) for d in splits.values()]))
    spec = {"format": 1, "name": "Sensor faults", "description": "Synthetic runs of the machine, some with a faulty sensor (y = 1).",
            "task": "reconstruction", "data": "data.npz", "options": {"threshold": threshold, "labels": True}}
    (evaluation / evaluations.FILE).write_text(evaluations.write(evaluations.from_dict(spec, False)), "utf-8", newline="\n")
    return {"model": model, "evaluation": evaluation}


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--out", type=Path, default=ROOT / "data", help="the data folder of the application")
    for what, path in build(args.parse_args().out).items():
        print(f"Written the {what}: {path}")
