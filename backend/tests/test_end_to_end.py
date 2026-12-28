"""A network of the user from its file of weights to its measurements, through the HTTP interface: by its card alone, with code
and by a server. The network is a small tanh autoencoder trained for an instant, on data with groups, validation and test."""
import importlib.util
import json
import threading
from pathlib import Path

import httpx
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from torch import nn

from test_app import fake, make, wait  # noqa: F401
from waiting import settle
from weightspace.app import create_app
from weightspace.llm import DEFAULTS, LLM

M = "/api/models/ae"
SERVER = Path(__file__).parent.parent / "scripts" / "evaluation_server.py"

CARD = """name = "AE"
task = "reconstruction"
evaluation = "rec"

[network]
kind = "layers"

[[network.layers]]
type = "linear"
params = "0"
activation = "{activation}"

[[network.layers]]
type = "linear"
params = "2"
"""
PYTHON_CARD = """name = "AE"
task = "reconstruction"
evaluation = "rec"

[network]
kind = "python"
entry = "network.py:build"
shape = [6]
"""
NETWORK = """from torch import nn


def build():
    return nn.Sequential(nn.Linear(6, 3), nn.Tanh(), nn.Linear(3, 6))
"""
SPEC = """format = 1
name = "Rec"
task = "reconstruction"
data = "data.npz"
"""
CODE = """METRICS = [Metric("mse", "MSE", better="min", min=0), Metric("mae", "MAE", better="min", min=0)]


def evaluate(net, data, ctx):
    error = (net(data.x) - data.x).double()
    return {"mse": error.square().mean().item(), "mae": error.abs().mean().item()}
"""


@pytest.fixture(scope="module")
def trained():
    """Weights and data: points near a plane of three dimensions, in groups of five."""
    torch.manual_seed(0)
    mix = torch.randn(3, 6) / 2
    data = {}
    for split, groups in (("val", 12), ("test", 8)):
        data[f"x_{split}"] = (torch.randn(groups * 5, 3) @ mix + torch.randn(groups * 5, 6) * 0.05).numpy().astype(np.float32)
        data[f"group_{split}"] = np.repeat(np.arange(groups) + (100 if split == "test" else 0), 5)
    net = nn.Sequential(nn.Linear(6, 3), nn.Tanh(), nn.Linear(3, 6))
    x = torch.from_numpy(data["x_val"])
    optimizer = torch.optim.Adam(net.parameters(), 0.02)
    for _ in range(60):
        optimizer.zero_grad()
        (net(x) - x).square().mean().backward()
        optimizer.step()
    return net.state_dict(), data


def build(root, trained, activation="tanh", code=False, spec=SPEC, known=""):
    """A data folder with the model and its evaluation."""
    state, data = trained
    folder, evaluation = root / "models" / "ae", root / "evaluations" / "rec"
    folder.mkdir(parents=True, exist_ok=True)
    evaluation.mkdir(parents=True, exist_ok=True)
    torch.save(state, folder / "ae.pt")
    (folder / "model.toml").write_text((PYTHON_CARD if code else CARD.format(activation=activation)) + known, "utf-8")
    np.savez(evaluation / "data.npz", **data)
    (evaluation / "evaluation.toml").write_text(spec, "utf-8")
    if code:
        (folder / "network.py").write_text(NETWORK, "utf-8")
        (evaluation / "evaluation.py").write_text(CODE, "utf-8")


def get(c):
    r = c.get(M)
    assert r.status_code == 200, r.text
    return r.json()


def versions(c):
    return {v["id"]: v for v in get(c)["versions"]}


def measure(c, vid="original", splits=("val", "test"), status="done"):
    j = wait(c, c.post(f"{M}/versions/{vid}/measure", json={"splits": list(splits)}))
    assert j["status"] == status, j
    return j["result"] if status == "done" else j["error"]


def figures(version, split="val"):
    return version["evaluation"][split]["metrics"]


def patch(c, value=0.4):
    change = {"param": "2.bias", "index": [0], "after": value, "author": "manual"}
    j = wait(c, c.post(f"{M}/evaluate", json={"base": "original", "changes": [change]}))
    assert j["status"] == "done", j
    return j["result"]


def save(c, evaluation):
    r = c.post(f"{M}/versions", json={"evaluation": evaluation})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture
def serve(tmp_path, trained):
    """The example server, measuring the same data."""
    spec = importlib.util.spec_from_file_location("evaluation_server", SERVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    started = []

    def start(measure=None):
        root = tmp_path / "server"
        root.mkdir(exist_ok=True)
        torch.save(trained[0], root / "ae.pt")
        np.savez(root / "data.npz", **trained[1])
        if measure:
            module.measure = measure
        server = module.Server(("127.0.0.1", 0), root / "data.npz", "tanh,identity", str(root / "ae.pt"))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        started.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}"

    start.module = module
    yield start
    for server in started:
        server.shutdown()
        server.server_close()


def endpoint(url, extra=""):
    return f'format = 1\nname = "Rec"\n{extra}[endpoint]\nurl = "{url}"\n'


def same(a, b):
    for key in ("mse", "mae"):
        assert a[key] == pytest.approx(b[key], rel=1e-6)


def test_the_card_the_code_and_the_server_measure_the_same(make, tmp_path, trained, serve):
    build(tmp_path, trained)
    m = get(make())
    assert m["can"] == {"run": True, "measure": True, "inspect": False, "examples": False, "halves": False, "on_demand": True}
    assert m["versions"][0]["evaluation"] == {} and m["evaluating"]["id"] == "rec" and m["running"]["kind"] == "layers"
    c = make()
    card = measure(c)
    after = get(c)
    assert after["can"]["halves"] and after["can"]["inspect"] and [x["id"] for x in after["metrics"]] == ["mse", "mae"]
    assert after["evaluating"]["sizes"] == {"val": 60, "test": 40}

    build(tmp_path, trained, code=True)
    code = measure(make())
    (tmp_path / "evaluations/rec/evaluation.py").unlink()
    build(tmp_path, trained, spec=endpoint(serve()))
    server = measure(make())
    for split in ("val", "test"):
        same(figures(card, split), figures(code, split))
        same(figures(card, split), figures(server, split))


def test_a_server_that_fails_is_late_or_answers_badly(make, tmp_path, trained, serve):
    good = serve.module.measure

    def fails(*args):
        raise RuntimeError("no memory")

    def late(server, state, split, job):
        while not job["cancelled"]:
            threading.Event().wait(0.05)

    url = serve()
    build(tmp_path, trained, spec=endpoint(url, "seconds = 2\n"))
    c = make()
    first = measure(c)["evaluation"]
    saved = save(c, patch(c)["evaluation"])
    for wrong, said in ((fails, "no memory"), (late, "2 s"), (lambda *a: {"metrics": {"mse": "?"}}, "metrics.mse")):
        serve.module.measure = wrong
        error = measure(c, saved["id"], ["test"], "failed")
        assert said in error, error
    serve.module.measure = good
    now = versions(make())
    assert list(now) == ["original", saved["id"]] and now[saved["id"]]["changes"] == saved["changes"]
    assert now["original"]["evaluation"] == first and now[saved["id"]]["evaluation"]["val"] == saved["evaluation"]["val"]
    assert measure(c, saved["id"], ["test"])["evaluation"]["test"]["metrics"]["mse"] > 0


def test_a_server_elsewhere_gets_nothing_until_allowed(make, tmp_path, trained, monkeypatch):
    from weightspace import remote

    build(tmp_path, trained, spec=endpoint("http://example.invalid:9000"))
    sent = []
    monkeypatch.setattr(remote.Jobs, "request", lambda self, *a, **k: sent.append(a) or b"{}")
    c = make()
    assert get(c)["evaluating"]["allow"]["url"] == "http://example.invalid:9000"
    r = c.post(f"{M}/versions/original/measure", json={})
    assert r.status_code == 403 and "example.invalid" in r.json()["error"] and not sent
    assert c.post(f"{M}/endpoint/allow", json={"url": "http://other:1"}).status_code == 409
    assert c.post(f"{M}/endpoint/allow", json={"url": "http://example.invalid:9000"}).status_code == 200
    assert get(c)["evaluating"]["allow"] is None


def test_a_wrong_activation_does_not_give_the_known_figure(make, tmp_path, trained):
    build(tmp_path, trained)
    value = figures(measure(make(), splits=["val"]))["mse"]
    known = f'\n[known]\nmetric = "mse"\nvalue = {value!r}\n'
    for activation, ok in (("relu", False), ("tanh", True)):
        build(tmp_path, trained, activation=activation, known=known)
        c = make()
        measure(c, splits=["val"])
        found = get(c)["known"]
        assert found["ok"] is ok and found["value"] == value and found["measured"] is not None, found


def test_measuring_again_while_it_runs_gives_the_same_job(make, tmp_path, trained):
    build(tmp_path, trained, code=True, spec=SPEC + "seconds = 60\n")
    (tmp_path / "evaluations/rec/evaluation.py").write_text(CODE.replace("    error = ", "    while True:\n        pass\n    error = "), "utf-8")
    c = make()
    first, second = (c.post(f"{M}/versions/original/measure", json={}).json() for _ in range(2))
    assert first["id"] == second["id"] and second["status"] == "running"
    assert c.post(f"/api/jobs/{first['id']}/cancel").json()["status"] == "cancelled"
    third = c.post(f"{M}/versions/original/measure", json={}).json()
    assert third["id"] != first["id"]
    c.post(f"/api/jobs/{third['id']}/cancel")


def test_an_evaluation_with_a_loop_or_an_error(make, tmp_path, trained):
    build(tmp_path, trained, code=True, spec=SPEC + "seconds = 4\n")
    c = make()
    code = tmp_path / "evaluations/rec/evaluation.py"
    code.write_text(CODE.replace("    error = ", "    while True:\n        pass\n    error = "), "utf-8")
    assert "4" in measure(c, splits=["val"], status="failed")
    code.write_text(CODE.replace("    error = ", "    raise ValueError('wrong here')\n    error = "), "utf-8")
    error = measure(c, splits=["val"], status="failed")
    assert "evaluation.py, línia 5" in error and "wrong here" in error
    code.write_text(CODE, "utf-8")
    assert figures(measure(c, splits=["val"]))["mse"] > 0


def test_changing_the_evaluation_or_the_network_does_not_mix_measures(make, tmp_path, trained):
    build(tmp_path, trained)
    c = make()
    first = figures(measure(c))
    key = versions(c)["original"]["evaluation"]["val"]["measured_with"]
    r = c.put("/api/evaluations/rec", json={"spec": {"name": "Rec", "task": "reconstruction", "data": "data.npz",
                                                     "options": {"threshold": 0.1}}})
    assert r.status_code == 200, r.text
    now = versions(c)["original"]
    assert now["evaluation"] == {} and [x["evaluation"]["val"]["metrics"] for x in now["others"]] == [first]
    assert measure(c)["evaluation"]["val"]["measured_with"]["evaluation"] != key["evaluation"]
    card = get(c)["card"]
    card["network"]["layers"][0]["activation"] = "relu"
    assert c.put(f"{M}/card", json={"card": card}).status_code == 200
    now = versions(c)["original"]
    assert now["evaluation"] == {} and len(now["others"]) == 2
    assert figures(measure(c))["mse"] != pytest.approx(first["mse"])
    assert c.delete("/api/evaluations/rec").status_code == 409  # The model uses it.


def test_save_reopen_export_and_import_elsewhere(make, tmp_path, trained, fake):
    build(tmp_path, trained, code=True)
    c = make()
    measure(c)
    saved = save(c, patch(c)["evaluation"])
    measured = measure(c, saved["id"], ["test"])
    again = make()
    there = versions(again)[saved["id"]]
    assert there["evaluation"] == measured["evaluation"] and set(there["evaluation"]) == {"val", "test"}
    r = again.get(f"{M}/versions/{saved['id']}/export?data=1")
    assert r.status_code == 200 and r.headers["content-disposition"].endswith('.zip"'), r.text

    other = TestClient(create_app(tmp_path / "other", LLM(DEFAULTS, httpx.MockTransport(fake))))
    iid = other.post("/api/imports").json()["id"]
    assert other.put(f"/api/imports/{iid}/files/ae.zip", content=r.content).status_code == 200
    seen = other.post(f"/api/imports/{iid}/inspect").json()
    assert set(seen["code"]) == {"network.py", "evaluation/evaluation.py"} and seen["evaluation"] == {"name": "Rec", "data": True}
    refused = other.post(f"/api/imports/{iid}", json={"name": "ae", "card": seen["card"]})
    assert refused.status_code == 409
    assert other.post(f"/api/imports/{iid}", json={"name": "ae", "card": seen["card"], "allow_code": True}).status_code == 200
    got = measure(other)  # What was exported is the original of the new model.
    for split in ("val", "test"):
        same(figures(got, split), figures(versions(again)[saved["id"]], split))


def test_automatic_rounds_never_tell_of_the_test(make, tmp_path, trained, fake):
    state, data = trained
    data = {**data, "x_test": np.full_like(data["x_test"], 7.777)}  # Nothing else has this figure.
    build(tmp_path, (state, data))
    c = make()
    test = figures(measure(c), "test")
    fake.reply = {"summary": "s", "edits": [{"statement": "2.bias[1] = 0.05", "reason": "r"}]}
    auto = {"criteria": [{"metric": "mse", "target": 0}], "limits": {"rounds": 2, "stalled": None}}
    for tools in (None, {"queries": 3, "trials": 2}):
        pre = c.post(f"{M}/preview", json={"provider": "claude", "model": "m", "base": "original", "goal": "", "auto": auto, "tools": tools})
        assert pre.status_code == 200, pre.text
        run = c.post(f"/api/previews/{pre.json()['id']}/start").json()
        run = settle(c, "run", run["id"])
        assert run["reason"] == "rounds" and len(run["rounds"]) == 2 and all("val" in x for x in run["rounds"]), run
    sent = "".join(r.content.decode() for r in fake.requests)
    assert "exploration" in sent and "mse" in sent
    assert "7.777" not in sent and f"{test['mse']:.4g}" not in sent and f"{test['mae']:.4g}" not in sent
