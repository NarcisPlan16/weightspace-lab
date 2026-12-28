"""Models broken on purpose, for the trial with a real LLM: a 2-256-256-256-1 MLP is trained and three copies
are damaged in known ways. The model files do not say how: that goes in `answers.json`, next to them.

    python backend/scripts/broken_models.py            # writes data/trial/

With `--model-file` it damages the same ways any network that the app can measure, a file of weights with its card or a
folder, with its evaluation. Nothing of the original is touched: what is needed is copied into data/trial-<name>/.

    python backend/scripts/broken_models.py --model-file data/models/sensor-autoencoder --metric far
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import recipe  # noqa: E402
from weightspace import card as cards  # noqa: E402
from weightspace import package  # noqa: E402
from weightspace.adapters import EXAMPLE, MLP2D  # noqa: E402
from weightspace.allowed import Allowed  # noqa: E402
from weightspace.evaluations import Evaluations  # noqa: E402
from weightspace.generic import Home, load_weights  # noqa: E402
from weightspace.llm import DEFAULTS, LLM, load_providers  # noqa: E402
from weightspace.problem import Problem  # noqa: E402
from weightspace.results import BROKEN, summary, told  # noqa: E402
from weightspace.store import Workspace, drain  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SIZES = [2, 256, 256, 256, 1]
LOSS = 20  # Fewest points each fault must cost, on validation and on test.
NOTE = "MLP for the trial with an LLM."
SEED = 11
KINDS = ("scale", "bias", "sign")


def correct(net: MLP2D, state: dict, split: str) -> int:
    try:
        return summary(drain(net.evaluate(state, split)))["examples"]["ok"]
    except Problem:  # Values that are not finite: not a usable fault.
        return -1


def healthy_model(sizes: list[int]) -> MLP2D:
    """Trained from scratch on the data of the example model."""
    data = torch.load(EXAMPLE, weights_only=True)["data"]
    blob = {"format": "weightspace-mlp-2d-2", "sizes": sizes, "activations": ["tanh"] * (len(sizes) - 2),
            "state": {}, "data": data, "note": NOTE}
    net = MLP2D(blob)
    net.state = recipe.train(net)
    return net


def candidates(kind: str, state: dict, rows: int, rng: random.Random, names=("capa2.weight", "capa3.bias", "capa4.weight")):
    """Faults of one kind, from the mildest to the strongest: (damaged weights, zone, description). `names` are the tensor
    that each kind damages."""
    name = names[KINDS.index(kind)]
    if kind == "scale":  # Some neurons of a hidden layer, multiplied by a negative number.
        width = state[name].shape[0]
        for size in range(min(rows, width), width + 1, rows):  # A wide network shrugs off a few neurons.
            for factor in (-3.0, -5.0, -10.0):
                for _ in range(20):
                    a = rng.randrange(0, width - size + 1)
                    new = state[name].clone()
                    new[a:a + size] *= factor
                    yield ({**state, name: new}, {"param": name, "rows": [a, a + size], "cols": None},
                           f"{name}[{a}:{a + size}, :] *= {factor:g}")
    elif kind == "bias":  # Every bias of a layer, shifted.
        width = len(state[name])
        for size in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0):
            for shift in (size, -size):
                yield ({**state, name: state[name] + shift}, {"param": name, "rows": [0, width], "cols": None},
                       f"{name}[:] += {shift:g}")
    else:  # The sign of the output weights of part of the inputs.
        out, width = state[name].shape[:2]
        for size in range(min(rows, width), width + 1, rows):
            for _ in range(20):
                a = rng.randrange(0, width - size + 1)
                new = state[name].clone()
                new[:, a:a + size] *= -1
                yield ({**state, name: new}, {"param": name, "rows": [0, out], "cols": [a, a + size]},
                       f"{name}[{0 if out == 1 else ':'}, {a}:{a + size}] *= -1")


def build(out: Path, sizes: list[int] = SIZES, rows: int = 16) -> dict:
    """Writes `healthy.pt`, `models/broken-N.pt` and `answers.json`. Always the same ones."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    net = healthy_model(sizes)
    healthy = {s: correct(net, net.state, s) for s in ("val", "test")}
    torch.save(net.export(net.state, NOTE, None), out / "healthy.pt")
    rng = random.Random(SEED)
    kinds = list(KINDS)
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


# ---- any network

def home(out: Path) -> Home:
    """What the copies of a model in `out` need to be measured: their own evaluation, and what may be sent where."""
    providers = LLM(load_providers(ROOT / "llm.json") or DEFAULTS).providers
    return Home(Evaluations(out / "evaluations"), Allowed(out / "allowed.json"), ROOT / ".secrets",
                frozenset(x["key_env"] for x in providers.values() if x.get("key_env")))


def opened(out: Path, folder: Path, name: str, versions: Path) -> Workspace:
    """A copy of the model in `out`, as the application opens it."""
    return Workspace(folder / "weights.pt", versions, name=name, card=folder / cards.FILE, home=home(out))


def measured(w: Workspace, state: dict, split: str, part: str | None = None) -> dict | None:
    """The result, or None if there is no such data or these weights cannot be measured."""
    try:
        return drain(w.adapter.evaluate(state, split, part))
    except Problem:
        return None


def layers_to_damage(state: dict, locked: set) -> list[str | None]:
    """A hidden weight, the biases of a hidden layer and the output weight, as in the example of four layers."""
    editable = [k for k, t in state.items() if k not in locked and t.is_floating_point()]
    matrices = [k for k in editable if state[k].ndim >= 2]
    biases = [k for k in editable if state[k].ndim == 1 and k.rsplit(".", 1)[-1] == "bias"]
    return [matrices[(len(matrices) - 1) // 2] if matrices else None,
            biases[min(len(biases) - 1, len(biases) // 2)] if biases else None, matrices[-1] if matrices else None]


def _source(path: Path, evaluation: Path | None) -> tuple[Path, Path, cards.Card, Path, Path]:
    """The weights, the card, the folder of the evaluation and the data folder of a model."""
    if not path.exists():
        raise SystemExit(f"There is no {path}.")
    entry = package.Entry(path, path / cards.FILE if path.is_dir() else path.with_suffix(".toml"))
    weights = entry.weights()
    if not entry.card.is_file():
        raise SystemExit(f"{entry.card} is missing: the card says how the network is computed and what measures it.")
    card = cards.read(entry.card.read_text("utf-8-sig"))
    data = path.resolve().parents[1]
    if evaluation is None:
        inside = path / package.EVALUATION
        evaluation = inside if path.is_dir() and inside.is_dir() else data / "evaluations" / card.evaluation
    if not (evaluation / "evaluation.toml").is_file():
        raise SystemExit(f"There is no evaluation in {evaluation}: give its folder with --evaluation.")
    return weights, entry.card, card, evaluation, data


def _copy(folder: Path, state: dict, shared: dict, card: cards.Card, code: dict[str, Path]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({**state, **{other: state[kept] for kept, others in shared.items() if kept in state for other in others}},
               folder / "weights.pt")
    (folder / cards.FILE).write_text(cards.write(card), "utf-8", newline="\n")
    for name, path in code.items():
        shutil.copyfile(path, folder / name)


def build_any(path: Path, out: Path, evaluation: Path | None = None, metric: str | None = None, loss: float | None = None,
              rows: int | None = None, say=print) -> dict:
    """As `build`, for any model that can be measured. `loss` is how much worse the metric must get, on validation and on
    test; without it, a tenth of its range, or half of its healthy value if it has none."""
    weights, card_path, card, evaluation, data = _source(path, evaluation)
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    found = load_weights(weights)
    eid = card.evaluation or evaluation.name
    card = dataclasses.replace(card, evaluation=eid, known=None)  # The known figure is that of the healthy weights.
    code = package.code_of(path) if path.is_dir() else {}
    entry = card.network.entry.rpartition(":")[0]
    if not path.is_dir() and card.network.kind == "python" and (card_path.parent / entry).is_file():
        code = {entry: card_path.parent / entry}
    shutil.copytree(evaluation, out / "evaluations" / eid, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".*", "__pycache__"))
    _copy(out / "healthy", found.state, found.shared, card, code)
    w = opened(out, out / "healthy", "healthy", out / "healthy-versions")
    try:
        spec = w.adapter._usable()
        if not spec:
            raise SystemExit(w.adapter.evaluating()["error"] or "The model has no evaluation that can be used.")
        url = (spec["spec"].get("endpoint") or {}).get("url")
        allowed = url and Allowed(data / "allowed.json").has(sha, url)  # Its copies may go where the original may.
        if allowed:
            Allowed(out / "allowed.json").add(w.sha, url)
        try:
            w.adapter.prepare()
            results = {"val": drain(w.adapter.evaluate(w.adapter.state, "val"))}
            if w.adapter.evaluating()["sizes"]["test"]:
                results["test"] = drain(w.adapter.evaluate(w.adapter.state, "test"))
            # What an LLM may be told of the healthy model: never a figure with the confirmation half in it.
            seen = drain(w.adapter.evaluate(w.adapter.state, "val", "explore")) if w.adapter.can.halves else results["val"]
        except Problem as e:
            raise SystemExit(f"The healthy model could not be measured. {e.en}") from None
        definitions = told(w.adapter.definitions())
        by_id = {m["id"]: m for m in definitions}
        metric = metric or definitions[0]["id"]
        if metric == BROKEN:
            raise SystemExit("“broken” compares two results, so it cannot be the main metric.")
        if metric not in by_id or any(metric not in r["metrics"] for r in results.values()):
            raise SystemExit(f"This model has no metric “{metric}” on all its data. There are: {', '.join(by_id)}.")
        m = by_id[metric]
        sign = 1 if m["better"] == "max" else -1
        need = {s: loss if loss is not None else (m["max"] - m["min"]) / 10 if m["min"] is not None and m["max"] is not None
                else max(abs(r["metrics"][metric]) / 2, 1e-12) for s, r in results.items()}
        names = layers_to_damage(found.state, found.buffers)
        rng = random.Random(SEED)
        kinds = list(KINDS)
        rng.shuffle(kinds)
        models: dict = {}
        for kind in kinds:
            if names[KINDS.index(kind)] is None:
                say(f"Left out “{kind}”: the network has no such weights.")
                continue
            name = names[KINDS.index(kind)]
            step = rows or max(1, found.state[name].shape[1 if kind == "sign" else 0] // 16)
            for state, zone, what in candidates(kind, found.state, step, rng, names):
                values = {}
                for split, well in results.items():
                    got = measured(w, state, split)
                    value = got and got["metrics"].get(metric)
                    if value is None or sign * (well["metrics"][metric] - value) < need[split]:
                        break
                    values[split] = value
                else:
                    model = f"broken-{len(models) + 1}"
                    _copy(out / "models" / model, state, found.shared, card, code)
                    if allowed:
                        Allowed(out / "allowed.json").add(hashlib.sha256((out / "models" / model / "weights.pt").read_bytes()).hexdigest(), url)
                    models[model] = {"fault": kind, "what": what, "zone": zone, "correct": values}
                    break
            else:
                say(f"Left out “{kind}”: no fault of this kind makes {metric} that much worse.")
    finally:
        w.adapter.close()
    if not models:
        raise SystemExit(f"No fault makes {metric} worse enough. Lower --loss or choose another --metric.")
    answers = {"generic": True, "source": str(path.resolve()), "sha": sha, "metric": metric, "metrics": definitions,
               "healthy": {s: r["metrics"] for s, r in results.items()},
               "seen": seen["metrics"], "models": models}
    (out / "answers.json").write_text(json.dumps(answers, indent=1), "utf-8")
    return answers


def default_out(model_file: Path | None) -> Path:
    return ROOT / "data" / (f"trial-{model_file.resolve().stem}" if model_file else "trial")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--out", type=Path)
    args.add_argument("--model-file", type=Path, help="any model: a file of weights with its card, or a folder")
    args.add_argument("--evaluation", type=Path, help="the folder of its evaluation, if it is not the one of the card")
    args.add_argument("--metric", help="the one that the faults must make worse; by default, the first one")
    args.add_argument("--loss", type=float, help="how much worse it must get")
    a = args.parse_args()
    if not a.model_file and (a.evaluation or a.metric or a.loss is not None):
        args.error("--evaluation, --metric and --loss go with --model-file")
    out = a.out or default_out(a.model_file)
    found = build_any(a.model_file, out, a.evaluation, a.metric, a.loss) if a.model_file else build(out)
    print(f"Healthy: {found['healthy']}")
    for name, m in found["models"].items():
        print(f"{name}: {m['correct']} ({m['what']})")
