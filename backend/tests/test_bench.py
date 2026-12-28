"""`Bench` only composes the network, the data and what measures: small fakes stand in for the three."""
import dataclasses
import math
import sys
import time
import types

import pytest
import torch

from weightspace import runner
from weightspace.bench import Bench
from weightspace.problem import Problem


@dataclasses.dataclass
class Data:
    x: torch.Tensor
    y: torch.Tensor | None
    group: list | None
    ids: list
    extra: dict


class Dataset:
    def __init__(self, arrays):
        self.arrays, self.sizes, self.halves, self.notes = arrays, {"val": len(arrays["x"]), "test": 0}, True, []

    def take(self, split, part=None):
        ids = list(range(self.sizes[split]))
        if part:
            ids = ids[part == "confirm"::2]
        return Data(self.arrays["x"][ids], self.arrays["y"][ids], None, ids, {"name": [f"e{i}" for i in ids]})

    def one(self, split, id):
        d = self.take(split)
        return Data(d.x[id:id + 1], d.y[id:id + 1], None, [id], {})


def load(path, targets=()):
    x = torch.arange(10.0).reshape(5, 2)
    return {"x": x, "y": x.sum(1)}


class Net:
    """y = x·w, with one layer."""

    def __init__(self, network, state, buffers, folder, aliases=None):
        self.ids, self.batches = ["l"], []

    def shape(self):
        return [2]

    def check(self, x):
        return torch.zeros(len(x), 1)

    def forward(self, state, x):
        return x @ state["w"].t()

    def activations(self, state, layer, x):
        return self.forward(state, x)

    def influence(self, state, layer, x, loss):
        self.batches.append(len(x))
        return loss(self.forward(state, x)).reshape(1)


class Measurer:
    def __init__(self, spec, folder, dataset):
        assert dataset is None  # It loads the data itself.
        self.spec, self.metrics = spec, [{"id": "m"}]
        self.dataset = Dataset(load(folder / spec["data"])) if spec.get("data") else None

    def evaluate(self, forward, module, split, part, progress):
        for i in range(self.spec.get("steps", 3)):
            progress(i / 3)
            time.sleep(self.spec.get("pause", 0))
        if self.spec.get("fail"):
            raise KeyError("boom")
        return {"metrics": {"m": float(forward(self.dataset.take(split, part).x).sum())}}

    def loss(self):
        return None if self.spec.get("no_loss") else lambda out, data: (out[:, 0] - data.y).abs().sum()

    def mistakes(self, forward):
        return self.spec.get("wrong", [0, 2, 4])

    def describe(self, data, i):
        return data.extra["name"][i]


def fakes(into):
    for name, have in (("network", {"Net": Net}), ("datasets", {"Dataset": Dataset, "load": load}), ("measuring", {"Measurer": Measurer})):
        module = types.ModuleType(f"weightspace.{name}")
        module.__dict__.update(have)
        into(f"weightspace.{name}", module)


@pytest.fixture(autouse=True)
def composed(monkeypatch):
    fakes(lambda name, module: monkeypatch.setitem(sys.modules, name, module))


W = {"w": torch.tensor([[1.0, 1.0]])}


def bench(spec=None, network={"kind": "layers"}, **more):
    return Bench(network, W, {}, None, {"spec": {"data": "d.npz", **(spec or {}), **more}, "folder": "."})


def evaluate(b, state=W):
    steps = b.evaluate(state, "val")
    return runner._drain(steps)


def test_info():
    assert bench().info() == {"layers": ["l"], "shape": [2], "output": [1], "sizes": {"val": 5, "test": 0}, "halves": True,
                              "metrics": [{"id": "m"}], "loss": True, "notes": []}
    alone = Bench({"kind": "layers"}, W, {}, None, None).info()
    assert (alone["sizes"], alone["metrics"], alone["loss"], alone["output"]) == ({"val": 0, "test": 0}, [], False, [1])


def test_evaluate_yields_progress_and_passes_on_errors():
    steps = bench(steps=3, pause=0.15).evaluate(W, "val")
    seen = []
    with pytest.raises(StopIteration) as end:
        while True:
            seen.append(next(steps))
    assert end.value.value == {"metrics": {"m": 45.0}} and seen and seen == sorted(seen)
    with pytest.raises(KeyError):
        evaluate(bench(fail=True))


def test_evaluate_closed_stops_its_thread():
    b = bench(steps=1000, pause=0.01)
    steps = b.evaluate(W, "val")
    next(steps)
    steps.close()


def test_exploration_and_influence():
    b = bench(batch=1)
    x, told = b.exploration()
    assert x.tolist() == [[0, 1], [4, 5], [8, 9]] and told == ["e0", "e2", "e4"]
    twice = {"w": W["w"] * 2}
    assert b.influence(twice, "l").tolist() == [27.0]  # |2s - s| over the sums 1, 9 and 17.
    assert b.net.batches == [1, 1, 1]
    assert bench(wrong=[]).influence(W, "l").tolist() == [0.0]
    with pytest.raises(Problem) as no:
        bench(no_loss=True).influence(W, "l")
    assert no.value.status == 422


def test_example_and_change():
    b = bench()
    assert b.example(W, "l", 1) == {"id": 1, "count": 5, "values": [5.0], "input": [2.0, 3.0], "target": 5.0, "output": [5.0]}
    assert b.example({"w": W["w"] * math.inf}, "l", 1)["output"] == [None]
    for bad in (lambda: b.example(W, "l", 5), lambda: b.example(W, "other", 0)):
        with pytest.raises(Problem) as e:
            bad()
        assert e.value.status == 404
    assert b.change(W) == {"relative": 0.0, "mean": 0.0, "max": 0.0, "inputs": 256}
    assert b.change({"w": W["w"] * 2})["relative"] == pytest.approx(1.0)


@pytest.mark.parametrize("call", [lambda b: b.change(W), lambda b: b.activations(W, "l", torch.zeros(1, 2)), lambda b: evaluate(b)])
def test_without_a_network(call):
    with pytest.raises(Problem):
        call(bench(network=None))
