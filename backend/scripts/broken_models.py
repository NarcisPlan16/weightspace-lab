"""Models broken on purpose, for the trial with a real LLM: a 2-256-256-256-1 MLP is trained and three copies
are damaged in known ways. The model files do not say how: that goes in `answers.json`, next to them.

    python backend/scripts/broken_models.py            # writes data/trial/
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weightspace.adapters import MLP2D, train_example  # noqa: E402
from weightspace.problem import Problem  # noqa: E402
from weightspace.store import drain  # noqa: E402
from weightspace.training import Recipe  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SIZES = [2, 256, 256, 256, 1]
LOSS = 20  # Fewest points each fault must cost, on validation and on test.
NOTE = "MLP for the trial with an LLM."
SEED = 11


def correct(net: MLP2D, state: dict, split: str) -> int:
    try:
        return drain(net.evaluate(state, split))["correct"]
    except Problem:  # Values that are not finite: not a usable fault.
        return -1


def healthy_model(sizes: list[int]) -> MLP2D:
    """Trained with the app's recipe on the data of the example model."""
    with tempfile.TemporaryDirectory() as tmp:
        train_example(Path(tmp) / "data.pt")
        data = torch.load(Path(tmp) / "data.pt", weights_only=True)["data"]
    blob = {"format": "weightspace-mlp-2d-2", "sizes": sizes, "activations": ["tanh"] * (len(sizes) - 2),
            "state": {}, "data": data, "note": NOTE}
    net = MLP2D(blob)
    net.state = drain(net.train(net.layers, Recipe(seeds=1)))["state"]
    return net


def candidates(kind: str, state: dict, rows: int, rng: random.Random):
    """Faults of one kind, from the mildest to the strongest: (damaged weights, zone, description)."""
    if kind == "scale":  # Some neurons of layer 2, multiplied by a negative number.
        width = state["capa2.weight"].shape[0]
        for size in range(rows, width + 1, rows):  # A wide network shrugs off a few neurons.
            for factor in (-3.0, -5.0, -10.0):
                for _ in range(20):
                    a = rng.randrange(0, width - size + 1)
                    new = state["capa2.weight"].clone()
                    new[a:a + size] *= factor
                    yield ({**state, "capa2.weight": new}, {"param": "capa2.weight", "rows": [a, a + size], "cols": None},
                           f"capa2.weight[{a}:{a + size}, :] *= {factor:g}")
    elif kind == "bias":  # Every bias of layer 3, shifted.
        width = len(state["capa3.bias"])
        for size in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0):
            for shift in (size, -size):
                yield ({**state, "capa3.bias": state["capa3.bias"] + shift},
                       {"param": "capa3.bias", "rows": [0, width], "cols": None}, f"capa3.bias[:] += {shift:g}")
    else:  # The sign of the output weights of part of the inputs.
        width = state["capa4.weight"].shape[1]
        for size in range(rows, width + 1, rows):
            for _ in range(20):
                a = rng.randrange(0, width - size + 1)
                new = state["capa4.weight"].clone()
                new[0, a:a + size] *= -1
                yield ({**state, "capa4.weight": new}, {"param": "capa4.weight", "rows": [0, 1], "cols": [a, a + size]},
                       f"capa4.weight[0, {a}:{a + size}] *= -1")


def build(out: Path, sizes: list[int] = SIZES, rows: int = 16) -> dict:
    """Writes `healthy.pt`, `models/broken-N.pt` and `answers.json`. Always the same ones."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    net = healthy_model(sizes)
    healthy = {s: correct(net, net.state, s) for s in ("val", "test")}
    torch.save(net.export(net.state, NOTE, None), out / "healthy.pt")
    rng = random.Random(SEED)
    kinds = ["scale", "bias", "sign"]
    rng.shuffle(kinds)  # The number of a file does not say which fault it has.
    models = {}
    for n, kind in enumerate(kinds, 1):
        for state, zone, what in candidates(kind, net.state, rows, rng):
            scores = {s: correct(net, state, s) for s in healthy}
            if all(scores[s] >= 0 and healthy[s] - scores[s] >= LOSS for s in healthy):
                torch.save(net.export(state, NOTE, None), out / "models" / f"broken-{n}.pt")
                models[f"broken-{n}"] = {"fault": kind, "what": what, "zone": zone, "correct": scores}
                break
        else:
            raise SystemExit(f"No fault of kind “{kind}” costs {LOSS} points.")
    answers = {"sizes": sizes, "healthy": healthy, "models": models}
    (out / "answers.json").write_text(json.dumps(answers, indent=1), "utf-8")
    return answers


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--out", type=Path, default=ROOT / "data" / "trial")
    found = build(args.parse_args().out)
    print(f"Healthy: {found['healthy']}")
    for name, m in found["models"].items():
        print(f"{name}: {m['correct']} ({m['what']})")
