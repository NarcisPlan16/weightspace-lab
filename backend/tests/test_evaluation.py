import pytest
import torch

from weightspace.adapters import EXAMPLE, MLP2D
from weightspace.card import read, write
from weightspace.evaluation import GRID, Classification
from weightspace.problem import Problem


def data():
    x = torch.tensor([[-2.0, 0], [-1, 0], [1, 0], [2, 0], [3, 1], [-3, 1]])
    y = torch.tensor([0, 1, 1, 0, 1, 0])
    return {split: (x, y) for split in ("train", "val", "test")}


def forward(x):
    return torch.sigmoid(x[:, 0])  # Class 1 on the right.


def run(steps):
    progress = []
    while True:
        try:
            progress.append(next(steps))
        except StopIteration as end:
            return progress, end.value


def test_result_and_view():
    ev = Classification(data())
    progress, r = run(ev.evaluate(forward, {"network": "n"}, "val", None))
    assert [e["output"] for e in r["examples"]] == [0, 0, 1, 1, 1, 0] and [e["ok"] for e in r["examples"]] == [True, False, True, False, True, True]
    assert r["metrics"]["accuracy"] == 400 / 6 and r["metrics"]["recall0"] == r["metrics"]["recall1"] == 200 / 3
    assert r["measured_with"] == {"network": "n"} and "part" not in r
    assert progress == [0.1, *(0.1 + 0.9 * (i + 1) / GRID for i in range(7, GRID, 8))]
    assert len(r["views"][0]["grid"]) == len(r["views"][0]["grid"][0]) == GRID
    assert ev.view()["boundary"]["bounds"] == ev.bounds == [-3.3, -0.3, 3.3, 1.3]


def test_halves():
    ev = Classification(data())
    explore, confirm = ev.part_ids("explore"), ev.part_ids("confirm")
    assert sorted(explore + confirm) == ev.part_ids(None) and not set(explore) & set(confirm)
    assert run(ev.evaluate(forward, {}, "val", "explore"))[1]["part"] == "explore"
    with pytest.raises(ValueError):
        run(ev.evaluate(forward, {}, "test", "explore"))
    x, y = ev.mistakes(forward)
    assert len(x) == len(y) == sum((i in (1, 3)) for i in explore)


def test_non_finite_output():
    with pytest.raises(Problem):
        run(Classification(data()).evaluate(lambda x: x[:, 0] / 0, {}, "val", None))


def test_an_old_result_is_upgraded():
    old = {"split": "val", "pred": [0, 0, 1, 1, 1, 0], "grid": [[0.5]], "correct": 4, "total": 6}
    new = Classification(data()).upgrade(old)
    assert new["metrics"]["accuracy"] == 400 / 6 and "loss" not in new["metrics"] and new["views"] == [{"kind": "boundary", "grid": [[0.5]]}]


def test_the_mlp_is_a_card():
    m = MLP2D.load(EXAMPLE)
    assert read(write(m.card)) == m.card and {x.source for x in m.card.network.layers} == {"recognised"}
    assert [(x.params, x.activation) for x in m.card.network.layers] == [("capa1", "tanh"), ("capa2", "tanh"), ("capa3", "sigmoid")]


def test_the_network_fingerprint_is_of_the_computation():
    m = MLP2D.load(EXAMPLE)

    def mark(*activations, units=8, note=""):
        layers = [{"units": units, "activation": a} for a in activations]
        return MLP2D(m.with_network(layers, m.state, note, None)).measured_with["network"]

    assert mark("tanh", "tanh", note="other") == m.measured_with["network"] == mark("Tanh", " tanh ")
    assert len({m.measured_with["network"], mark("relu", "tanh"), mark("tanh", "tanh", units=4)}) == 3
