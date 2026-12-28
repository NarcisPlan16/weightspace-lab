"""A second family of models, minimal and only for the tests, goes through the common core untouched."""
import json
import time

import pytest
import torch
from torch.nn import functional as F

from test_app import fake, make, wait  # noqa: F401
from weightspace import adapters
from weightspace.blocks import outline
from weightspace.context import Context
from weightspace.library import Library
from weightspace.results import fingerprint
from weightspace.store import Workspace
from weightspace.tools import Tools

FORMAT = "tiny-ae-1"
M = "/api/models/tiny"
CHANGE = {"param": "dec.bias", "index": [0], "after": 0.5, "author": "manual"}
PATCH = {"summary": "s", "edits": [{"statement": "dec.bias[1] = 0.3", "reason": "r"}]}


class TinyAE:
    """A 4-2-4 autoencoder with a normalization in the middle, so nothing fits the shape of an MLP: an encoder without bias
    and a layer whose weight is a vector. Its results have no hits, only a reconstruction error."""

    family = "tiny-ae"
    can = adapters.Can()

    def __init__(self, blob):
        self.state, self.data, self.origin = blob["state"], blob.get("data"), blob.get("origin")

    def structure(self):
        def layer(id, kind, inputs, outputs, *params):
            found = [{"name": f"{id}.{role}", "role": role, "shape": list(self.state[f"{id}.{role}"].shape)} for role in params]
            return {"id": id, "name": id, "type": kind, "inputs": inputs, "outputs": outputs, "activation": "identity",
                    "size": sum(self.state[p["name"]].numel() for p in found), "params": found}

        layers = [layer("enc.linear", "Linear", 4, 2, "weight"), layer("enc.norm", "LayerNorm", 2, 2, "weight", "bias"),
                  layer("dec", "Linear", 2, 4, "weight", "bias")]
        return {"family": self.family, "inputs": ["a", "b", "c", "d"], "layers": layers, "tree": outline(layers, "series"), "flow": "series",
                "params": sum(x["size"] for x in layers), "note": ""}

    def view(self):
        return {}

    def evaluate(self, state, split, part=None):
        assert part is None  # It has no halves.
        x = self.data[split]
        h = F.layer_norm(x @ state["enc.linear.weight"].T, (2,), state["enc.norm.weight"], state["enc.norm.bias"])
        yield 0.5
        out = h @ state["dec.weight"].T + state["dec.bias"]
        return {"split": split, "metrics": {"error": round(float(((out - x) ** 2).mean()), 6)},
                "measured_with": {"network": fingerprint("tiny-ae"), "evaluation": fingerprint("mse", x)}}

    def metrics(self):
        return [{"id": "error", "label": "Error", "unit": "", "better": "min", "min": 0, "max": 100, "integer": False, "example": 0.1}]

    def llm_task(self):
        return "Autoencoder."

    def llm_examples(self, result):
        return f"Error: {result['metrics']['error']}."

    def llm_effect(self, base, result):
        return f"Result: {self.llm_line(base, result)}."

    def llm_line(self, base, result):
        return f"error {result['metrics']['error']} (with the starting weights, {base['metrics']['error']})"

    def export(self, state, note, origin):
        return {"format": FORMAT, "state": state, "note": note, "origin": origin}


def blob():
    g = torch.Generator().manual_seed(0)
    state = {k: torch.randn(*s, generator=g) / 2 for k, s in
             (("enc.linear.weight", (2, 4)), ("enc.norm.weight", (2,)), ("enc.norm.bias", (2,)), ("dec.weight", (4, 2)), ("dec.bias", (4,)))}
    return {"format": FORMAT, "state": state, "data": {s: torch.randn(20, 4, generator=g) for s in ("val", "test")}}


@pytest.fixture
def api(make, tmp_path, monkeypatch):
    monkeypatch.setitem(adapters.FAMILIES, FORMAT, TinyAE)
    (tmp_path / "models").mkdir()
    torch.save(blob(), tmp_path / "models/tiny.pt")
    return make()


def evaluate(c, *changes):
    j = wait(c, c.post(f"{M}/evaluate", json={"base": "original", "changes": list(changes or [CHANGE])}))
    assert j["status"] == "done", j
    return j["result"]


def ask(c, **kw):
    return c.post(f"{M}/preview", json={"provider": "claude", "model": "m", "base": "original", "goal": "g", **kw})


def log(tmp_path):
    return [json.loads(f.read_text("utf-8")) for f in (tmp_path / "proposals").glob("*.json")]


def test_it_opens_evaluates_saves_and_opens_again(api, make):
    m = api.get(M).json()
    assert m["family"] == "tiny-ae" and not {"trainable", "layers", "arch_metrics", "points", "bounds"} & set(m)
    assert m["can"] == {"run": True, "measure": True, "inspect": False, "examples": False, "halves": False, "on_demand": False}
    assert m["origin"] is None and m["view"] == {} and m["metrics"][0]["id"] == "error"
    s = m["structure"]
    enc, norm, dec = s["layers"]
    assert [(p["role"], p["shape"]) for p in enc["params"]] == [("weight", [2, 4])] and enc["size"] == 8
    assert [(p["role"], p["shape"]) for p in norm["params"]] == [("weight", [2]), ("bias", [2])] and norm["size"] == 4
    assert [x["size"] for x in s["layers"]] == [8, 4, 12] and s["params"] == 24 and dec["type"] == "Linear"
    assert [(n["id"], n["params"]) for n in s["tree"]] == [("enc", 12), ("dec", 12)]
    assert api.get(f"{M}/versions/original/params/enc.norm.weight").json()["shape"] == [2, 1]
    assert api.get(f"{M}/versions/original/params/enc.linear.weight/map").status_code == 200
    r = evaluate(api, CHANGE, {"param": "enc.norm.weight", "index": [0], "after": 2.0, "author": "manual"})
    assert set(r["val"]) == {"split", "metrics", "measured_with"} and "parts" not in r
    assert r["val"]["metrics"] != m["versions"][0]["evaluation"]["val"]["metrics"]
    v = api.post(f"{M}/versions", json={"evaluation": r["evaluation"]}).json()
    assert v["id"] == "v1" and v["format"] == 5 and set(v["evaluation"]["test"]) == {"split", "metrics", "measured_with"}
    again = make().get(M).json()
    assert [x["id"] for x in again["versions"]] == ["original", "v1"] and again["versions"][1]["evaluation"] == v["evaluation"]
    assert make().get(f"{M}/versions/v1/params/enc.norm.weight").json()["values"][0] == [2.0]


def test_the_2d_mlp_says_what_it_is(api, tmp_path):
    api.post("/api/models/example")
    m = api.get("/api/models/mlp-2d").json()
    assert m["family"] == "mlp-2d" and m["origin"] is None and not {"trainable", "layers", "arch_metrics", "points", "bounds"} & set(m)
    assert m["can"] == {"run": True, "measure": True, "inspect": True, "examples": True, "halves": True, "on_demand": False}
    assert m["view"]["boundary"]["points"]["val"]["y"] and len(m["view"]["boundary"]["bounds"]) == 4
    assert adapters.load_model(tmp_path / "models/mlp-2d.pt").can.inspect


def test_queries_and_trials_work_without_neuron_tools(api, tmp_path):
    w = Workspace(tmp_path / "models/tiny.pt", tmp_path / "versions")
    tools = Tools(w.adapter, w.state("original"))
    assert [t["name"] for t in tools.available()] == ["read", "stats", "try"]
    assert "rows 0:2 of enc.norm.weight" in tools.run("read", {"param": "enc.norm.weight"})
    layer = tools.run("stats", {"target": "enc.norm"})
    assert "enc.norm as a whole: 4 values" in layer and "enc.norm.bias (shape [2])" in layer
    block = tools.run("stats", {"target": "enc"})
    assert "enc as a whole: 12 values" in block and "enc.linear.weight (shape [2, 4])" in block
    out = tools.run("try", {"statements": ["enc.norm.weight[0] *= 3"]})
    assert "Weights changed: 1" in out and "Validation metrics, before -> after:" in out and "\nerror: " in out
    assert "Result: error " in out
    for name, args in (("top_neurons", {"layer": "dec", "by": "norm"}), ("activations", {"layer": "dec", "points": [0]})):
        assert tools.run(name, args).startswith("Error: There is no tool")


def test_weights_over_the_threshold_are_told_in_figures(api, tmp_path):
    ctx = Context(Workspace(tmp_path / "models/tiny.pt", tmp_path / "versions"), "original", "g",
                  budget={"queries": 1, "trials": 1, "threshold": 1})
    text = Library(tmp_path / "protocols").load("default").request(ctx).text
    assert "too many to send them all" in text and "- enc.norm: LayerNorm 2 -> 2, identity" in text
    assert "enc.linear.weight (shape [2, 4])" in text and "scale" not in text and "influential neurons" not in text
    assert "Autoencoder." in text and "Error: " in text


def test_python_protocols_read_the_layers(api, fake, tmp_path):
    from test_protocols import put  # It imports this module.

    put(tmp_path, "py", code="""
def request(ctx):
    return Request(messages=str([(x["id"], x["params"], x.get("weight"), x.get("bias")) for x in ctx.layers]) + str(ctx.metrics))

def reply(ctx, answer):
    return Proposal(summary="py", statements=["enc.norm.bias[1] += 0.5"])
""")
    pre = ask(api, protocol="py")
    text = pre.json()["request"]["messages"][0]["content"]
    assert "('enc.linear', 8, 'enc.linear.weight', None)" in text and "('enc.norm', 4, 'enc.norm.weight', 'enc.norm.bias')" in text
    assert "'error': " in text
    fake.reply = {"anything": 1}
    j = wait(api, api.post(f"/api/previews/{pre.json()['id']}/send"))
    assert j["status"] == "done" and j["result"]["summary"] == "py", j


def test_a_proposal_logs_the_summary_of_the_family(api, fake, tmp_path):
    fake.reply = PATCH
    j = wait(api, api.post(f"/api/previews/{ask(api).json()['id']}/send"))
    assert j["status"] == "done", j
    patched = {**CHANGE, "index": [1], "after": 0.3, "author": "llm"}
    j = wait(api, api.post(f"{M}/evaluate", json={"base": "original", "changes": [patched], "proposal": j["result"]["id"]}))
    [r] = log(tmp_path)[0]["results"]
    assert set(r) == {"changes", "metrics"} and r["metrics"] == j["result"]["val"]["metrics"]


def test_automatic_rounds_with_a_metric_of_their_own(api, fake, tmp_path):
    fake.reply = PATCH
    auto = {"criteria": [{"metric": "error", "target": 0}], "limits": {"rounds": 1}}
    pre = ask(api, goal="", auto=auto)
    assert pre.status_code == 200, pre.text
    run = api.post(f"/api/previews/{pre.json()['id']}/start").json()
    for _ in range(500):
        if run["status"] != "running":
            break
        time.sleep(0.01)
        run = api.get(f"/api/runs/{run['id']}").json()
    [entry] = run["rounds"]
    assert run["reason"] == "rounds" and entry["scores"][0]["value"] == entry["val"]["metrics"]["error"] and "parts" not in entry
    assert set(log(tmp_path)[0]["results"][0]) == {"changes", "metrics"}


def test_a_request_larger_than_the_context_is_not_made(api, fake):
    r = ask(api, context=21)
    assert r.status_code == 422 and "21" in r.json()["error"] and "tokens" in r.json()["error"]


def test_the_export_carries_no_data(api, tmp_path):
    (tmp_path / "x.pt").write_bytes(api.get(f"{M}/versions/original/export").content)
    x = torch.load(tmp_path / "x.pt", weights_only=True)
    assert "data" not in x and x["format"] == FORMAT and x["exported"]["version"] == "original"


@pytest.mark.parametrize("name", ["tiny", "mlp-2d"])
def test_no_architecture_proposals(api, name):
    api.post("/api/models/example")
    for path in ("train", "architectures"):
        assert api.post(f"/api/models/{name}/{path}", json={}).status_code in (404, 405), path  # 405 with the frontend built.
    r = api.post(f"/api/models/{name}/preview", json={"mode": "architecture", "provider": "claude", "model": "m", "base": "original"})
    assert r.status_code == 422


@pytest.mark.parametrize("content", ["unknown", "list", "corrupt"])
def test_unreadable_files(api, tmp_path, content):
    f = tmp_path / "models/bad.pt"
    if content == "corrupt":
        f.write_bytes(b"not a model")
    else:
        torch.save({"format": "other-1"} if content == "unknown" else [1], f)
    with pytest.raises(Exception) as e:
        adapters.load_model(f)
    assert content == "corrupt" or e.type is ValueError
    for lang in ("en", "ca"):
        r = api.get("/api/models/bad", headers={"Accept-Language": lang})
        assert r.status_code == 422 and "bad.pt" in r.json()["error"] and "2D" not in r.json()["error"]


def test_saved_figures_keep_their_order(api, fake, tmp_path):
    """The log keeps the figures of a measurement, without the detail, always in this order."""
    api.post("/api/models/example")
    mlp = "/api/models/mlp-2d"
    fake.reply = {"summary": "s", "edits": [{"statement": "capa1.bias[0] = 0.3", "reason": "r"}]}
    pre = api.post(f"{mlp}/preview", json={"provider": "claude", "model": "m", "base": "original", "goal": "g"}).json()
    pid = wait(api, api.post(f"/api/previews/{pre['id']}/send"))["result"]["id"]
    change = {"param": "capa1.bias", "index": [0], "after": 0.3, "author": "llm"}
    wait(api, api.post(f"{mlp}/evaluate", json={"base": "original", "changes": [change], "proposal": pid}))
    [r] = log(tmp_path)[0]["results"]
    assert list(r) == ["changes", "metrics", "examples"] and list(r["metrics"]) == ["accuracy", "recall0", "recall1", "loss"]
    assert list(r["examples"]) == ["ok", "total"] and r["examples"]["total"] == 200
