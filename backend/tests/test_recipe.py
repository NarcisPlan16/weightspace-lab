"""The training recipe of the scripts, and the shipped example that it writes."""
import sys
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from weightspace.adapters import EXAMPLE, MLP2D
from weightspace.problem import Problem
from weightspace.results import summary
from weightspace.store import drain

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import recipe  # noqa: E402


def network(*hidden, activation="tanh"):
    """A network to train on the data of the example."""
    return MLP2D({"format": "weightspace-mlp-2d-2", "sizes": [2, *hidden, 1], "activations": [activation] * len(hidden),
                  "state": {}, "data": torch.load(EXAMPLE, weights_only=True)["data"]})


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def watch(net):
    """Every input the network is run on, with what came out."""
    seen, logits = [], net._logits

    def spy(state, x):
        out = logits(state, x)
        seen.append((x, out.detach()))
        return out

    net._logits = spy
    return seen


def test_the_example_is_what_the_recipe_writes(tmp_path):
    recipe.train_example(tmp_path / "m.pt")
    a, b = (torch.load(p, weights_only=True) for p in (tmp_path / "m.pt", EXAMPLE))
    assert a.keys() == b.keys() and all(a[k] == b[k] for k in ("format", "sizes", "activation", "note"))
    assert a["state"].keys() == b["state"].keys()
    for k in a["state"]:
        torch.testing.assert_close(a["state"][k], b["state"][k], rtol=1e-4, atol=1e-5)  # Other CPUs may round otherwise.
    for split in ("train", "val", "test"):
        torch.testing.assert_close(a["data"][split], b["data"][split])


def test_is_reproducible():
    torch.manual_seed(1)
    a = recipe.train(network(4))
    torch.manual_seed(2)
    assert same(a, recipe.train(network(4)))
    assert not same(a, recipe.train(network(4), seed=1))


def test_training_from_scratch_improves_the_example():
    net, example = network(8, 8), MLP2D.load(EXAMPLE)
    trained = drain(net.evaluate(recipe.train(net), "val"))
    assert summary(trained)["examples"]["ok"] > summary(drain(example.evaluate(example.state, "val")))["examples"]["ok"]


def test_stops_early_and_keeps_the_best_weights(monkeypatch):
    monkeypatch.setattr(recipe, "PATIENCE", 20)
    net = network(16, 16)
    seen = watch(net)
    state = recipe.train(net)
    (x, y), y_of = net.data["train"], {}
    for point, label in zip(x, y):
        y_of[tuple(point.tolist())] = float(label)
    loss = lambda points, out: float(F.binary_cross_entropy_with_logits(out, torch.tensor([y_of[tuple(p)] for p in points.tolist()])))
    checks = [(points, loss(points, out)) for points, out in seen if len(points) == recipe.HELD]
    assert sum(len(points) != recipe.HELD for points, _ in seen) < 1000 < recipe.STEPS
    held = checks[0][0]
    assert loss(held, MLP2D._logits(net, state, held)) <= min(v for _, v in checks) + recipe.DELTA


def test_the_held_out_points_are_always_the_same_and_never_train(monkeypatch):
    monkeypatch.setattr(recipe, "STEPS", 20)
    splits = []
    for seed in (0, 1):
        net = network(4)
        seen = watch(net)
        recipe.train(net, seed)
        points = lambda held: {tuple(p) for x, _ in seen if (len(x) == recipe.HELD) == held for p in x.tolist()}
        used, held = points(False), points(True)
        assert len(held) == recipe.HELD and not used & held
        assert used | held == {tuple(p) for p in net.data["train"][0].tolist()}
        splits.append(held)
    assert splits[0] == splits[1]


def test_validation_and_test_play_no_part():
    net = network(4)
    a = recipe.train(net)
    for k in ("val", "test"):
        x, y = net.data[k]
        net.data[k] = (x + 1, 1 - y)
    assert same(a, recipe.train(net))


@pytest.mark.parametrize("act", ["log(x)", "x / (x - x)", "exp(exp(exp(x*9)))"])
def test_non_finite_values(monkeypatch, act):
    monkeypatch.setattr(recipe, "STEPS", 20)
    with pytest.raises(Problem) as e:
        recipe.train(network(4, activation=act))
    assert "no finits" in e.value.message


def test_an_activation_without_gradient_does_not_crash():
    # hardshrink is zero over a whole interval: it trains badly, but it is valid.
    net = network(2, activation="hardshrink")
    assert summary(drain(net.evaluate(recipe.train(net), "val")))["examples"]["total"] == 200
