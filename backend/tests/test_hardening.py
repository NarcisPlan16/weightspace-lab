"""Failures found in review: what reaches the LLM, what opening runs, and what hangs."""
import threading
import time

import numpy as np
import pytest
import torch

from test_end_to_end import M, SPEC, build, endpoint, get, measure, save, trained  # noqa: F401
from test_app import fake, make, wait  # noqa: F401
from waiting import settle
from weightspace.allowed import Allowed
from weightspace.context import measure_part
from weightspace.evaluations import Evaluations
from weightspace.generic import Home
from weightspace.measuring import Measurer
from weightspace.datasets import Dataset
from weightspace.problem import Problem
from weightspace.remote import Remote
from weightspace.store import Workspace
from weightspace.tools import Tools


def opened(root):
    home = Home(Evaluations(root / "evaluations"), Allowed(root / "allowed.json"))
    folder = root / "models" / "ae"
    return Workspace(folder / "ae.pt", root / "versions", name="ae", card=folder / "model.toml", home=home)


def test_a_server_model_keeps_its_halves_when_its_card_changes(tmp_path, trained, monkeypatch):
    asked = []

    def info(self):
        return {"layers": [], "shape": None, "output": None, "halves": True, "metrics": [], "loss": False, "notes": [],
                "sizes": {"val": 60, "test": 40}, "version": "1"}

    def evaluate(self, state, split, part=None):
        asked.append(part)
        yield 0.0
        return {"metrics": {"mse": 1.0}}

    monkeypatch.setattr(Remote, "info", info)
    monkeypatch.setattr(Remote, "evaluate", evaluate)
    build(tmp_path, trained, spec=endpoint("http://127.0.0.1:1"))
    w = opened(tmp_path)
    w.adapter.prepare()
    assert w.adapter.can.halves
    card = tmp_path / "models/ae/model.toml"
    card.write_text(card.read_text("utf-8").replace('"tanh"', '"relu"'), "utf-8")
    Tools(w.adapter, w.state("original")).run("try", {"statements": ["2.bias[0] = 1"]})
    measure_part(w, w.state("original"), "explore")
    assert asked and None not in asked, asked


LEAKY = '''METRICS = [Metric("mse", "MSE", better="min", min=0)]


def evaluate(net, data, ctx):
    out = net(data.x)
    if out.abs().max() > 50:
        print("PRINTED-SECRET")
        raise ValueError("RAISED-SECRET")
    return {"mse": (out - data.x).square().mean().item()}
'''


def test_what_the_code_of_the_user_says_does_not_reach_the_llm(tmp_path, trained):
    build(tmp_path, trained, code=True)
    (tmp_path / "evaluations/rec/evaluation.py").write_text(LEAKY, "utf-8")
    w = opened(tmp_path)
    w.adapter.prepare()
    said = Tools(w.adapter, w.state("original")).run("try", {"statements": ["2.bias[0] = 100"]})
    assert said.startswith("Error:") and "SECRET" not in said, said
    from weightspace.context import Context
    state = dict(w.state("original"))
    state["2.bias"] = state["2.bias"] + 100
    with pytest.raises(Problem) as failed:
        list(w.adapter.evaluate(state, "val"))
    assert "RAISED-SECRET" in failed.value.en  # The user is told all of it.
    ctx = Context(w, "original", "go", error=failed.value)
    assert "SECRET" not in ctx.field("error") and "SECRET" not in ctx.data()["error"]


def test_mistakes_stay_on_the_exploration_half(tmp_path):
    (tmp_path / "evaluation.py").write_text(
        'METRICS = [Metric("m")]\ndef evaluate(net, data, ctx):\n'
        '    return Result({"m": 1}, [{"id": i, "ok": False} for i in range(8)])\n', "utf-8")
    data = Dataset({"x_val": np.zeros((8, 2)), "x_test": np.zeros((4, 2))})
    m = Measurer({}, tmp_path, data)
    assert set(m.mistakes(lambda x: x)) <= set(data.take("val", "explore").ids)


def test_opening_a_model_with_old_results_runs_no_code(make, tmp_path, trained):
    build(tmp_path, trained, code=True)
    c = make()
    measure(c, splits=["val"])
    change = {"param": "2.bias", "index": [0], "after": 0.4, "author": "manual"}
    j = wait(c, c.post(f"{M}/evaluate", json={"base": "original", "changes": [change]}))
    save(c, j["result"]["evaluation"])
    ran = tmp_path / "ran"
    mark = f"open({str(ran)!r}, 'w').close()\n"
    for file in (tmp_path / "evaluations/rec/evaluation.py", tmp_path / "models/ae/network.py"):
        file.write_text(mark + file.read_text("utf-8"), "utf-8")
    (tmp_path / "versions/ae/measures/v1.json").unlink()  # As a version whose results are only in its file.
    for p in (tmp_path / "versions/ae/info.json",):
        p.unlink(missing_ok=True)
    m = get(make())
    assert m["versions"][1]["others"] and not ran.exists()


def test_a_measurement_can_be_cancelled_while_the_code_loads(make, tmp_path, trained):
    build(tmp_path, trained, code=True)
    started = tmp_path / "started"
    network = tmp_path / "models/ae/network.py"
    network.write_text(f"import time\nopen({str(started)!r}, 'w').close()\ntime.sleep(300)\n" + network.read_text("utf-8"), "utf-8")
    c = make()
    before = threading.active_count()
    j = c.post(f"{M}/versions/original/measure", json={"splits": ["val"]}).json()
    end = time.monotonic() + 60
    while not started.exists() and time.monotonic() < end:
        time.sleep(0.05)
    c.post(f"/api/jobs/{j['id']}/cancel")
    end = time.monotonic() + 10
    while any(t.name == f"job-{j['id']}" for t in threading.enumerate()) and time.monotonic() < end:
        time.sleep(0.1)
    assert not any(t.name == f"job-{j['id']}" for t in threading.enumerate())


def test_a_run_does_not_compare_figures_of_two_evaluations(make, tmp_path, trained, fake):
    build(tmp_path, trained, spec=SPEC + "[options]\nthreshold = 0.5\n")
    c = make()
    measure(c)
    fake.reply = {"summary": "s", "edits": [{"statement": "2.bias[1] = 0.05", "reason": "r"}]}
    auto = {"criteria": [{"metric": "mse", "target": 0}], "limits": {"rounds": 2, "stalled": None}}
    pre = c.post(f"{M}/preview", json={"provider": "claude", "model": "m", "base": "original", "goal": "", "auto": auto})
    assert pre.status_code == 200, pre.text
    spec = tmp_path / "evaluations/rec/evaluation.toml"
    spec.write_text(SPEC + "[options]\nthreshold = 0.001\n", "utf-8")  # Edited before the run starts.
    run = c.post(f"/api/previews/{pre.json()['id']}/start").json()
    run = settle(c, "run", run["id"])
    assert run["reason"] == "error" and not any(x["val"] for x in run["rounds"]), run


def test_a_full_disk_while_measuring_is_explained(tmp_path, trained, monkeypatch):
    build(tmp_path, trained, code=True)
    w = opened(tmp_path)

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(torch, "save", full)
    with pytest.raises(Problem) as failed:
        list(w.adapter.evaluate(w.state("original"), "val"))
    assert failed.value.status == 507


def test_a_data_file_that_breaks_is_not_quoted_to_the_llm(tmp_path, trained):
    build(tmp_path, trained)
    folder = tmp_path / "evaluations/rec"
    head = ",".join([*(f"s{i}" for i in range(6)), "split"])
    good = [",".join([*(f"0.{i}{j}" for j in range(6)), "val" if i % 2 else "test"]) for i in range(1, 9)]
    (folder / "data.csv").write_text("\n".join([head, *good]), "utf-8")
    spec = (folder / "evaluation.toml").read_text("utf-8").replace("data.npz", "data.csv")
    (folder / "evaluation.toml").write_text(spec, "utf-8")
    w = opened(tmp_path)
    w.adapter.prepare()
    tools = Tools(w.adapter, w.state("original"))
    assert "Error" not in tools.run("activations", {"layer": "0", "examples": [0]})
    (folder / "data.csv").write_text("\n".join([head, *good, "SECRET,0,0,0,0,0,test"]), "utf-8")
    for tool, args in (("activations", {"layer": "0", "examples": [0]}), ("top_neurons", {"layer": "0", "by": "error_influence"}),
                       ("try", {"statements": ["2.bias[0] = 1"]})):
        said = tools.run(tool, args)
        assert said.startswith("Error:") and "SECRET" not in said and "row" not in said, said
