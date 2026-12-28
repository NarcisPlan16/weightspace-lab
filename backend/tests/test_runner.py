"""The process of `Runner`, with a fake bench that does what the user's code could."""
import gc
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from weightspace import runner
from weightspace.bench import Bench
from weightspace.i18n import speak
from weightspace.problem import Problem

FAKE = '''
import os, subprocess, sys, threading, time
from pathlib import Path
import torch
from weightspace.problem import Problem


def pid_file(folder, pid):
    with open(folder / "pids", "a") as f:
        f.write(f"{pid}\\n")


class Bench:
    def __init__(self, network, state, buffers, folder, evaluation, aliases=None):
        self.network, self.state, self.folder = network, state, folder
        pid_file(folder, os.getpid())
        if network.get("broken"):
            sys.path.insert(0, str(folder))
            import user_code

    def info(self):
        print("said by the user's code")
        return {"layers": ["l"], "pid": os.getpid(), "path": sys.path, "env": sorted(os.environ)}

    def evaluate(self, state, split, part=None):
        how = self.network.get("how", "answer") if split == "val" else "answer"
        print("starting", how)
        if how == "loop":
            (self.folder / "looping").touch()
            while True:
                pass
        if how == "exit":
            os._exit(3)
        if how == "raise":
            sys.path.insert(0, str(self.folder))
            import user_code
        if how == "problem":
            raise Problem("Bad thing.", "Cosa dolenta.", 409)
        if how == "stdin":
            os.close(0)
            sys.stdin.close()
        if how == "children":
            pid_file(self.folder, subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]).pid)
            threading.Thread(target=time.sleep, args=(60,)).start()
            sys.__stdout__.write("noise\\n" * 10000)
        if how == "pool":
            import multiprocessing
            with multiprocessing.get_context("spawn").Pool(1) as pool:
                assert pool.map(abs, [-1]) == [1]
        if how == "slow":
            time.sleep(1)
        for i in range(3):
            yield i / 3
        return {"metrics": {"sum": float(sum(t.sum() for t in state.values()))}}

    def exploration(self):
        return torch.ones(2, 2), ["a", "b"]

    def activations(self, state, layer, x):
        return x * state["w"] + state["b"]
'''
STATE = {"w": torch.tensor([2.0]), "b": torch.tensor([1.0])}


def alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    return not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"


def pids(folder):
    return [int(x) for x in (folder / "pids").read_text().split()]


def gone(folder):
    end = time.monotonic() + 5
    while any(map(alive, pids(folder))):
        assert time.monotonic() < end, "a process was left alive"
        time.sleep(0.05)


@pytest.fixture
def make(tmp_path):
    (tmp_path / "fake_bench.py").write_text(FAKE, encoding="utf-8")
    (tmp_path / "user_code.py").write_text("x = 1\n\nraise ValueError('nope')\n", encoding="utf-8")
    made = []

    def make(how="answer", cls=runner.Runner, **options):
        r = cls({"how": how, **options.pop("network", {})}, STATE, {}, tmp_path, None, **options)
        r.bench, r.paths = "fake_bench:Bench", (*runner.Runner.paths, str(tmp_path))
        made.append(r)
        return r

    yield make
    for r in made:
        r.close()
    if (tmp_path / "pids").exists():
        gone(tmp_path)


def looping(folder, steps=None):
    """Waits until the process is in its endless loop, pulling `steps` if they are what moves the call."""
    end = time.monotonic() + 180  # Importing torch can be slow on a busy machine.
    while not (folder / "looping").exists():
        assert time.monotonic() < end
        if steps:
            next(steps)
        else:
            time.sleep(0.05)
    (folder / "looping").unlink()


def evaluate(r, split="val", state=STATE):
    return runner._drain(r.evaluate(state, split))


def failing(r, *said, status=422):
    with pytest.raises(Problem) as e:
        evaluate(r)
    assert e.value.status == status
    for text in said:
        assert text in e.value.en, e.value.en
    return e.value


def test_calls_and_tensors(make, monkeypatch):
    monkeypatch.setenv("SOME_API_KEY", "x")
    r = make()
    info = r.info()
    assert "SOME_API_KEY" not in info["env"] and str(runner.CHILD.parent) not in info["path"]
    assert not set(runner.Runner.paths) & set(info["path"])
    assert evaluate(r) == {"metrics": {"sum": 3.0}}
    assert evaluate(r, state={**STATE, "w": torch.tensor([5.0])}) == {"metrics": {"sum": 6.0}}
    assert evaluate(r) == {"metrics": {"sum": 3.0}}  # A change does not stay.
    x, names = r.exploration()
    assert names == ["a", "b"] and torch.equal(x, torch.ones(2, 2))
    assert r.activations({**STATE, "b": torch.tensor([7.0])}, "l", torch.tensor([1.0, 2.0])).tolist() == [9.0, 11.0]
    assert r.info()["pid"] == info["pid"]


def test_endless_loop_is_stopped(make):
    r = make("loop", seconds=3)
    e = failing(r, "3 seconds", "“seconds” in the evaluation", "starting loop")
    assert "«seconds»" in e.ca
    assert evaluate(r, "test")


def test_endless_loop_while_loading_is_stopped(make, tmp_path):
    (tmp_path / "user_code.py").write_text("while True:\n    pass\n", encoding="utf-8")
    with pytest.raises(Problem, match="did not finish"):
        make(network={"broken": True}, seconds=1).info()


def test_cancelling_and_abandoning(make, tmp_path):
    r = make("loop")
    for drop in (lambda s: s.close(), lambda s: None):
        steps = r.evaluate(STATE, "val")
        looping(tmp_path, steps)
        began = time.monotonic()
        drop(steps)
        del steps
        gc.collect()
        assert time.monotonic() - began < 2
        gone(tmp_path)
    assert evaluate(r, "test")


def test_yields_while_it_waits_and_a_waiting_call_can_be_dropped(make, tmp_path):
    r = make("loop")
    first, second = r.evaluate(STATE, "val"), r.evaluate(STATE, "test")
    looping(tmp_path, first)
    began = time.monotonic()
    assert [next(second) for _ in range(3)] == [0.0] * 3 and time.monotonic() - began < 2
    second.close()
    next(first)
    assert alive(pids(tmp_path)[-1])  # Dropping the one that waited did not kill the other.
    first.close()


def test_two_threads_at_once(make):
    r = make("slow")
    out = []
    threads = [threading.Thread(target=lambda: out.append(evaluate(r))) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert out == [{"metrics": {"sum": 3.0}}] * 2


def test_close_in_the_middle(make, tmp_path):
    r = make("loop")
    failed = []

    def work():
        try:
            evaluate(r)
        except Problem as e:
            failed.append(e.status)

    threads = [threading.Thread(target=work) for _ in range(2)]
    for t in threads:
        t.start()
    looping(tmp_path)
    began = time.monotonic()
    r.close()
    for t in threads:
        t.join(5)
    assert failed == [409, 409] and time.monotonic() - began < 3
    assert evaluate(r, "test")


def test_crash(make):
    r = make("exit")
    failing(r, "ended without an answer (code 3)", "starting exit")
    assert evaluate(r, "test")


def test_user_errors(make):
    r = make("raise")
    e = failing(r, "user_code.py, line 3: ValueError: nope", "It had printed:\nstarting raise")
    assert "línia 3" in e.ca and "said by" not in e.en
    assert evaluate(r, "test")
    r = make("problem")
    e = failing(r, "Bad thing.", status=409)
    assert e.ca.startswith("Cosa dolenta.")


def test_noise_closed_stdin_and_children(make):
    assert evaluate(make("stdin"))
    r = make("children")
    assert evaluate(r)
    assert evaluate(r, "test")  # The fixture checks that the child of the child ends too.


def test_processes_of_the_user_that_import_the_child_again(make):
    """As those of a DataLoader on Windows."""
    assert evaluate(make("pool", seconds=120))


def test_idle_closing(make, tmp_path):
    r = make(idle=0.3)
    assert evaluate(r)
    folder = Path(r._held.folder)
    gone(tmp_path)
    assert evaluate(r) and len(pids(tmp_path)) == 2
    r.close()
    assert not folder.exists()


def test_dropping_the_runner_ends_the_process(make, tmp_path):
    r = runner.Runner({}, STATE, {}, tmp_path, None)
    r.bench, r.paths = "fake_bench:Bench", (*runner.Runner.paths, str(tmp_path))
    r.info()
    del r
    gc.collect()
    gone(tmp_path)


@pytest.mark.parametrize("end", ["", "import os; os._exit(0)"])
def test_the_application_ending_leaves_nothing(make, tmp_path, end):
    """Normally, or killed while the process is in an endless loop."""
    script = textwrap.dedent(f"""
        import sys, threading, time, torch
        from pathlib import Path
        from weightspace import runner
        r = runner.Runner({{"how": "loop"}}, {{"w": torch.ones(1)}}, {{}}, {str(tmp_path)!r}, None)
        r.bench, r.paths = "fake_bench:Bench", (*runner.Runner.paths, {str(tmp_path)!r})
        r.info()
        threading.Thread(target=lambda: list(r.evaluate({{}}, "val")), daemon=True).start()
        while not Path({str(tmp_path / "looping")!r}).exists():
            time.sleep(0.05)
        {end}
    """)
    done = subprocess.run([sys.executable, "-c", script], cwd=runner.Runner.paths[0], capture_output=True, timeout=180)
    assert done.returncode == 0, done.stderr
    gone(tmp_path)


def test_interpreters_that_will_not_do(make, tmp_path):
    with pytest.raises(Problem, match="cannot be run"):
        make(python=str(tmp_path / "nothing")).info()
    if os.name != "posix":
        return
    old = tmp_path / "old"
    old.write_text("#!/bin/sh\necho 3 8\n", encoding="utf-8")
    old.chmod(0o755)
    with pytest.raises(Problem, match="is Python 3.8, and 3.10 or later"):
        make(python=str(old)).info()


@pytest.mark.skipif(os.name != "posix", reason="a shell script stands in for the interpreter")
def test_yields_while_it_asks_a_slow_interpreter(make, tmp_path):
    slow = tmp_path / "slow"
    slow.write_text("#!/bin/sh\nexec sleep 30\n", encoding="utf-8")
    slow.chmod(0o755)
    steps = make(python=str(slow)).evaluate(STATE, "val")
    began = time.monotonic()
    assert [next(steps) for _ in range(5)] == [0.0] * 5
    steps.close()
    assert time.monotonic() - began < 2


def test_interpreter_without_torch(make, tmp_path):
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(tmp_path / "venv")], check=True)
    python = tmp_path / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    with pytest.raises(Problem, match="cannot import torch"):
        make(python=str(python)).info()


def test_real_bench_in_the_process(make, tmp_path):
    """With the fakes of `test_bench.py` for what it composes."""
    (tmp_path / "composed.py").write_text(textwrap.dedent("""
        import sys
        from test_bench import fakes
        from weightspace.bench import Bench
        fakes(sys.modules.__setitem__)
    """), encoding="utf-8")
    spec = {"spec": {"data": "d.npz"}, "folder": str(tmp_path)}
    w = {"w": torch.tensor([[1.0, 1.0]])}
    r = runner.Runner({"kind": "layers"}, w, {}, tmp_path, spec)
    r.bench, r.paths = "composed:Bench", (*r.paths, str(tmp_path), str(Path(__file__).parent))
    try:
        assert r.info()["sizes"] == {"val": 5, "test": 0}
        assert evaluate(r, state=w) == {"metrics": {"m": 45.0}}
        assert r.influence({"w": w["w"] * 2}, "l").tolist() == [27.0]
        assert r.example(w, "l", 1)["values"] == [5.0] and r.change(w)["max"] == 0.0
        assert r.exploration()[1] == ["e0", "e2", "e4"]
    finally:
        r.close()


# With the real network, data and measurer.

NETWORK_PY = """
from torch import nn


class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc, self.dec = nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False)
        self.dec.weight = self.enc.weight

    def forward(self, x):
        return self.dec(self.enc(x).tanh())


def build():
    return AE()
"""
EVALUATION_PY = """
METRICS = [Metric("error", better="min")]


def evaluate(net, data, ctx):
    errors = (net(data.x / 2) - data.x / 2).square().mean(1)  # What the network is given is not the data as it is.
    ctx.progress(0.5)
    examples = [{"id": i, "error": e, "ok": (e > 0.1) == bool(y)} for i, e, y in zip(data.ids, errors.tolist(), data.y.tolist())]
    return Result({"error": errors.mean().item()}, examples=examples)


def loss(output, data):
    return (output - data.x / 2).square().sum()
"""


def autoencoder(folder, code):
    """Weights, buffers, aliases and the two dictionaries of a tiny autoencoder, with data in groups and a test."""
    g = torch.Generator().manual_seed(1)
    arrays = {}
    for split, n in (("val", 12), ("test", 6)):
        y = torch.arange(n) % 2
        arrays |= {f"x_{split}": (torch.randn(n, 4, generator=g) + y[:, None]).numpy(), f"y_{split}": y.numpy(),
                   f"group_{split}": (torch.arange(n) // 2).numpy()}
    np.savez(folder / "data.npz", **arrays)
    spec = {"data": "data.npz", "batch": 4}
    w = lambda: torch.randn(4, 4, generator=g) / 2
    if code:
        (folder / "network.py").write_text(NETWORK_PY, encoding="utf-8")
        (folder / "evaluation.py").write_text(EVALUATION_PY, encoding="utf-8")
        network = {"kind": "python", "entry": "network.py:build", "layers": [], "shape": [4]}
        state, aliases = {"enc.weight": w()}, {"dec.weight": "enc.weight"}
    else:
        spec |= {"task": "reconstruction", "options": {"threshold": 0.5, "labels": True}}
        layers = [{"type": "linear", "params": "enc", "activation": "tanh"}, {"type": "linear", "params": "dec", "activation": ""}]
        network = {"kind": "layers", "layers": layers, "entry": "", "shape": []}
        state, aliases = {"enc.weight": w(), "enc.bias": torch.zeros(4), "dec.weight": w(), "dec.bias": torch.zeros(4)}, None
    return network, state, aliases, {"spec": spec, "folder": str(folder)}


@pytest.mark.parametrize("code", [False, True], ids=["card", "python"])
def test_the_same_figures_here_and_in_the_process(tmp_path, code):
    network, state, aliases, evaluation = autoencoder(tmp_path, code)
    here = Bench(network, state, {}, tmp_path, evaluation, aliases)
    there = runner.Runner(network, state, {}, tmp_path, evaluation, aliases=aliases)
    changed = {**state, "enc.weight": state["enc.weight"] * 1.5}

    def everything(b):
        info = b.info()
        layer = info["layers"][0]
        results = [runner._drain(b.evaluate(s, split, part)) for s in (state, changed)
                   for split, part in (("val", None), ("val", "explore"), ("val", "confirm"), ("test", None))]
        x, told = b.exploration()
        return (info, results, b.metrics, x.tolist(), told, b.activations(changed, layer, x).tolist(), b.influence(changed, layer).tolist(),
                b.example(changed, layer, 3), b.change(changed))

    try:
        ours, theirs = everything(here), everything(there)
        assert ours == theirs
        info, results, metrics = ours[:3]
        assert info["sizes"] == {"val": 12, "test": 6} and info["halves"] and info["loss"] and info["output"] == [4]
        assert results[0] != results[4] and metrics[-1]["id"] == "broken"
        assert info["layers"] == ["enc", "dec"]
        # A process started again has not found out yet that there are hits, but the runner does not forget.
        there._held.stop()
        assert there.info()["metrics"] == metrics
        with speak("ca"):
            with pytest.raises(Problem) as no:
                there.example(state, "enc", 99)
        assert "validació" in no.value.ca and no.value.status == 404
    finally:
        there.close()
