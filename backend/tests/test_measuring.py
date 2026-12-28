import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from weightspace import measuring, results
from weightspace.datasets import Dataset
from weightspace.measuring import Measurer
from weightspace.problem import Problem

SPLIT = np.array(["val"] * 16 + ["test"] * 4)


def measure(m, forward, split="val", part=None):
    seen = []
    out = m.evaluate(forward, None, split, part, seen.append)
    assert seen == sorted(seen) and all(0 <= p <= 1 for p in seen)
    json.dumps(out, allow_nan=False)
    return out


def said(f):
    with pytest.raises(Problem) as e:
        f()
    return e.value.en


def points(**more):
    gen = torch.Generator().manual_seed(1)
    x = (torch.rand(20, 2, generator=gen) * 2 - 1).numpy()
    return Dataset({"x": x, "y": (x[:, 0] > 0).astype(int), "split": SPLIT, **more})


def test_classification_with_probability_logit_and_scores_agrees():
    data = points()
    m = Measurer({"task": "classification", "batch": 3}, None, data)
    logit = measure(m, lambda x: 4 * x[:, :1] + x[:, 1:])
    prob = measure(m, lambda x: torch.sigmoid(4 * x[:, :1] + x[:, 1:]))
    scores = measure(m, lambda x: torch.cat([torch.zeros(len(x), 1), 4 * x[:, :1] + x[:, 1:]], 1))
    for out in (prob, scores):
        assert out["metrics"] == pytest.approx(logit["metrics"], abs=1e-5)
    assert set(logit["metrics"]) == {"accuracy", "recall_0", "recall_1", "loss"}
    assert [v["kind"] for v in logit["views"]] == ["confusion", "boundary"] and len(logit["views"][1]["grid"]) == 72
    assert logit["examples"][0].keys() == {"id", "ok", "output"}
    assert [x["id"] for x in m.metrics] == ["accuracy", "recall_0", "recall_1", "loss", "broken"]
    assert results.check_metrics(m.metrics[:-1])
    forward = lambda x: x[:, 1]  # noqa: E731
    explore = measure(m, forward, "val", "explore")
    assert m.mistakes(forward) == [x["id"] for x in explore["examples"] if not x["ok"]] != []
    total = m.loss()(forward(data.take("val").x), data.take("val"))
    assert total.item() == pytest.approx(measure(m, forward)["metrics"]["loss"] * 16, rel=1e-4)
    assert m.describe(data.take("val"), 0).startswith("x=(") and "class=" in m.describe(data.take("val"), 0)


def test_many_classes_and_class_names():
    d = Dataset({"x": np.eye(12, dtype=np.float32), "y": np.array([f"c{i:02}" for i in range(12)])})
    m = Measurer({"task": "classification"}, None, d)
    out = measure(m, lambda x: x)
    assert set(out["metrics"]) == {"accuracy", "loss"} and out["metrics"]["accuracy"] == 100
    assert out["views"][0]["labels"][3] == "c03" and [v["kind"] for v in out["views"]] == ["confusion"]
    assert "only tells 3 apart" in said(lambda: measure(m, lambda x: x[:, :3]))


def test_regression():
    x = np.arange(20, dtype=np.float32)[:, None]
    m = Measurer({"task": "regression"}, None, Dataset({"x": x, "y": x[:, 0] * 2, "split": SPLIT}))
    out = measure(m, lambda t: t * 2 + 1)
    assert out["metrics"] == {"mse": 1, "mae": 1, "r2": pytest.approx(1 - 16 / (4 * ((np.arange(16) - 7.5) ** 2).sum()))}
    assert out["examples"][3] == {"id": 3, "output": 7, "error": 1} and [v["kind"] for v in out["views"]] == ["lines", "distribution"]
    assert "shape (16, 2) and the target “y” has shape (16,)" in said(lambda: measure(m, lambda t: torch.cat([t, t], 1)))
    assert m.mistakes(lambda t: t) != [] and len(m.mistakes(lambda t: t)) == 2  # A quarter of the 8 to explore.


def faults():
    x = np.zeros((20, 3), np.float32)
    x[1::2] = 2  # The odd ones are faults, and a network that gives zeros does not reconstruct them.
    x[3] = 0  # A fault that goes unnoticed.
    y = np.arange(20) % 2
    return {"x": x, "y": y, "split": SPLIT, "group": np.arange(20) // 2}


CODE = '''
from weightspace_eval import Metric, Result
METRICS = [Metric("mse", {"en": "Error", "ca": "Error"}, better="min"), Metric("mae", better="min"),
           Metric("fdr", "FDR", unit="%"), Metric("far", "FAR", unit="%", better="min")]

def load(ctx):
    with np.load(ctx.folder / "data.npz") as f:
        return dict(f)

def evaluate(net, data, ctx):
    diff = net(data.x) - data.x
    errors = diff.square().mean(1)
    alarm, fault = errors > ctx.options["threshold"], data.y != 0
    ctx.progress(1.0)
    return Result({"mse": diff.square().mean(), "mae": np.float64(diff.abs().mean()),
                   "fdr": alarm[fault].float().mean() * 100, "far": alarm[~fault].float().mean() * 100},
                  examples=[{"id": i, "ok": a == f, "output": int(a), "error": e, "group": g}
                            for i, a, f, e, g in zip(data.ids, alarm, fault, errors, data.group)])

def loss(output, data):
    return (output - data.x).square().mean(1).sum()
'''


def test_reconstruction_built_in_and_in_python_give_the_same(tmp_path):
    np.savez(tmp_path / "data.npz", **faults())
    spec = {"task": "reconstruction", "data": "data.npz", "options": {"threshold": 0.5, "labels": True}, "batch": 5}
    built = Measurer(spec, tmp_path, None)
    (tmp_path / "evaluation.py").write_text(CODE, encoding="utf-8")
    before = list(sys.path)
    own = Measurer(spec, tmp_path, None)
    for split, part in (("val", None), ("val", "confirm"), ("test", None)):
        a, b = measure(built, torch.zeros_like, split, part), measure(own, torch.zeros_like, split, part)
        assert b["metrics"] == pytest.approx(a["metrics"]) and b["examples"] == a["examples"]
    assert a["metrics"]["far"] == 0 and a["metrics"]["fdr"] == 100
    assert [m["id"] for m in own.metrics] == [m["id"] for m in built.metrics] == ["mse", "mae", "fdr", "far", "broken"]
    assert own.mistakes(torch.zeros_like) == built.mistakes(torch.zeros_like)
    data = built.dataset.take("val")
    assert own.loss()(data.x * 0, data) == built.loss()(data.x * 0, data)
    assert sys.path == before and "weightspace_eval" not in sys.modules
    assert not (tmp_path / "__pycache__").exists()


def test_reconstruction_without_labels_or_threshold():
    m = Measurer({"task": "reconstruction"}, None, Dataset({"x": faults()["x"]}))
    out = measure(m, torch.zeros_like)
    assert set(out["metrics"]) == {"mse", "mae"} and "ok" not in out["examples"][0]
    assert len(m.mistakes(torch.zeros_like)) == 5
    assert [v["kind"] for v in out["views"]] == ["lines", "distribution"]


def test_bad_outputs_are_explained():
    m = Measurer({"task": "reconstruction", "batch": 4}, None, Dataset({"x": np.ones((10, 2), np.float32)}))
    assert "shape (10, 1) and the target “x” has shape (10, 2)" in said(lambda: measure(m, lambda x: x[:, :1]))
    calls = iter(range(10))

    def forward(x):
        return x * (float("nan") if next(calls) == 1 else 1)

    assert "for example 4 of validation" in said(lambda: measure(m, forward))
    assert "one row per example" in said(lambda: measure(m, lambda x: x.sum()))
    assert "no test data" in said(lambda: measure(m, torch.zeros_like, "test"))


def test_examples_above_the_limit_are_left_out(monkeypatch):
    monkeypatch.setattr(measuring, "MAX_EXAMPLES", 3)
    m = Measurer({"task": "reconstruction"}, None, Dataset({"x": np.arange(10, dtype=np.float32)}))
    out = measure(m, torch.zeros_like)
    assert len(out["examples"]) == 3 and out["metrics"]["mae"] == 4.5


def evaluation(tmp_path, code):
    (tmp_path / "evaluation.py").write_text("METRICS = [Metric('a')]\n" + code, encoding="utf-8")
    return Measurer({}, tmp_path, None)


def test_plain_results_helpers_and_errors_of_the_code(tmp_path):
    (tmp_path / "helper_of_eval.py").write_text("def fail():\n    raise ValueError('boom')\n", encoding="utf-8")
    m = evaluation(tmp_path, "def evaluate(net, data, ctx):\n    return {'a': torch.tensor([2.0])}\n")
    assert measure(m, None) == {"metrics": {"a": 2.0}} and m.loss() is None and m.mistakes(None) == []
    m = evaluation(tmp_path, "def evaluate(net, data, ctx):\n    raise ValueError('boom')\n")
    assert said(lambda: measure(m, None)) == "evaluation.py, line 3: ValueError: boom"
    m = evaluation(tmp_path, "def evaluate(net, data, ctx):\n    import helper_of_eval\n    helper_of_eval.fail()\n")
    assert said(lambda: measure(m, None)) == "helper_of_eval.py, line 2: ValueError: boom"
    assert "helper_of_eval" not in sys.modules
    assert said(lambda: evaluation(tmp_path, "def evaluate(:\n")).startswith("evaluation.py, line 2: SyntaxError")
    m = evaluation(tmp_path, "def evaluate(net, data, ctx):\n    return {'a': float('nan')}\n")
    assert "metrics.a must be a finite number" in said(lambda: measure(m, None))
    m = evaluation(tmp_path, "def evaluate(net, data, ctx):\n    return {'b': 1}\n")
    assert "metrics.b was not declared" in said(lambda: measure(m, None))
    assert "define “evaluate" in said(lambda: evaluation(tmp_path, ""))


def test_wrong_tasks_and_missing_things(tmp_path):
    assert "Did you mean “regression”" in said(lambda: Measurer({"task": "regresion"}, None, None))
    assert "no data" in said(lambda: Measurer({"task": "regression"}, tmp_path, None))
    assert "needs “y”" in said(lambda: Measurer({"task": "classification"}, None, Dataset({"x": np.zeros((2, 2))})))


def test_imports_with_torch_and_numpy_alone():
    code = ("import sys\nfor n in ('fastapi', 'httpx', 'safetensors', 'tomllib', 'weightspace.card'): sys.modules[n] = None\n"
            "import weightspace.datasets, weightspace.measuring\n")
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parents[1], check=True)
