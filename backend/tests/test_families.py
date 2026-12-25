"""A second family of models, minimal and only for the tests, goes through the common core untouched."""
import json
import time

import pytest
import torch

from test_app import fake, make, wait  # noqa: F401
from weightspace import adapters
from weightspace.blocks import outline

FORMAT = "tiny-ae-1"
M = "/api/models/tiny"
CHANGE = {"param": "dec.bias", "index": [0], "after": 0.5, "author": "manual"}
PATCH = {"summary": "s", "changes": [{"param": "dec.bias", "index": [1], "value": 0.3, "reason": "r"}]}


class TinyAE:
    """A 4-2-4 linear autoencoder. Its results have no hits, only a reconstruction error."""

    family = "tiny-ae"
    max_llm_params = 100

    def __init__(self, blob):
        self.state, self.data, self.origin = blob["state"], blob.get("data"), blob.get("origin")

    def structure(self):
        layers = [{"id": k, "name": k, "type": "Linear", "inputs": a, "outputs": b, "activation": "identity",
                   "params": a * b + b, "weight": f"{k}.weight", "bias": f"{k}.bias"} for k, a, b in (("enc", 4, 2), ("dec", 2, 4))]
        return {"family": self.family, "inputs": ["a", "b", "c", "d"], "layers": layers, "tree": outline(layers, "series"), "flow": "series",
                "params": 22, "note": ""}

    def view(self):
        return {}

    def evaluate(self, state, split):
        x = self.data[split]
        h = x @ state["enc.weight"].T + state["enc.bias"]
        yield 0.5
        out = h @ state["dec.weight"].T + state["dec.bias"]
        return {"split": split, "error": round(float(((out - x) ** 2).mean()), 6)}

    def metrics(self):
        return [{"id": "error", "label": "Error", "unit": "", "better": "min", "min": 0, "max": 100, "integer": False, "example": 0.1}]

    def score(self, metric, base, result):
        return result["error"]

    def brief(self, result):
        return {"error": result["error"]}

    def llm_context(self, state, result):
        return f"Autoencoder. Error: {result['error']}."

    def llm_effect(self, base, result):
        return f"Result: {self.llm_line(base, result)}."

    def llm_line(self, base, result):
        return f"error {result['error']} (with the starting weights, {base['error']})"

    def export(self, state, note, origin):
        return {"format": FORMAT, "state": state, "note": note, "origin": origin}


def blob():
    g = torch.Generator().manual_seed(0)
    state = {k: torch.randn(*s, generator=g) / 2 for k, s in
             (("enc.weight", (2, 4)), ("enc.bias", (2,)), ("dec.weight", (4, 2)), ("dec.bias", (4,)))}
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
    assert m["family"] == "tiny-ae" and m["trainable"] is False
    assert m["layers"] == [] and m["arch_metrics"] == [] and "points" not in m and m["metrics"][0]["id"] == "error"
    r = evaluate(api)
    assert set(r["val"]) == {"split", "error"}
    v = api.post(f"{M}/versions", json={"evaluation": r["evaluation"]}).json()
    assert v["id"] == "v1" and set(v["evaluation"]["test"]) == {"split", "error"}
    again = make().get(M).json()
    assert [x["id"] for x in again["versions"]] == ["original", "v1"] and again["versions"][1]["evaluation"] == v["evaluation"]


def test_the_2d_mlp_says_what_it_is(api, tmp_path):
    api.post("/api/models/example")
    m = api.get("/api/models/mlp-2d").json()
    assert m["family"] == "mlp-2d" and m["trainable"] is True
    assert m["layers"] and m["arch_metrics"] and m["points"]["val"]["y"] and len(m["bounds"]) == 4
    assert isinstance(adapters.load_model(tmp_path / "models/mlp-2d.pt"), adapters.Trainable)


def test_a_proposal_logs_the_summary_of_the_family(api, fake, tmp_path):
    fake.reply = PATCH
    j = wait(api, api.post(f"/api/previews/{ask(api).json()['id']}/send"))
    assert j["status"] == "done", j
    patched = {**CHANGE, "index": [1], "after": 0.3, "author": "llm"}
    j = wait(api, api.post(f"{M}/evaluate", json={"base": "original", "changes": [patched], "proposal": j["result"]["id"]}))
    [r] = log(tmp_path)[0]["results"]
    assert set(r) == {"changes", "error"} and r["error"] == j["result"]["val"]["error"]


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
    assert run["reason"] == "rounds" and run["rounds"][0]["scores"][0]["value"] == run["rounds"][0]["val"]["error"]
    assert set(log(tmp_path)[0]["results"][0]) == {"changes", "error"}


def test_the_family_sets_how_large_a_model_can_be_sent(api, monkeypatch):
    monkeypatch.setattr(TinyAE, "max_llm_params", 21)
    r = ask(api)
    assert r.status_code == 422 and "21" in r.json()["error"]


def test_the_export_carries_no_data(api, tmp_path):
    (tmp_path / "x.pt").write_bytes(api.get(f"{M}/versions/original/export").content)
    x = torch.load(tmp_path / "x.pt", weights_only=True)
    assert "data" not in x and x["format"] == FORMAT and x["exported"]["version"] == "original"


def test_no_architecture_proposals(api):
    net = {"trained": "a", "reference": "b", "version": "original", "name": "n"}
    for path, body in (("train", {"layers": []}), ("architectures", net),
                       ("preview", {"mode": "architecture", "provider": "claude", "model": "m", "base": "original"})):
        r = api.post(f"{M}/{path}", json=body)
        assert r.status_code == 422 and r.json()["error"] == "Aquesta família de models no admet propostes d'arquitectura.", path
    r = api.post(f"{M}/train", json={"layers": []}, headers={"Accept-Language": "en"})
    assert r.json()["error"] == "This family of models does not support architecture proposals."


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
    """Files written by earlier versions have these keys in this order, and new ones must look the same."""
    api.post("/api/models/example")
    mlp = "/api/models/mlp-2d"
    fake.reply = {"summary": "s", "changes": [{"param": "capa1.bias", "index": [0], "value": 0.3, "reason": "r"}]}
    pre = api.post(f"{mlp}/preview", json={"provider": "claude", "model": "m", "base": "original", "goal": "g"}).json()
    pid = wait(api, api.post(f"/api/previews/{pre['id']}/send"))["result"]["id"]
    change = {"param": "capa1.bias", "index": [0], "after": 0.3, "author": "llm"}
    wait(api, api.post(f"{mlp}/evaluate", json={"base": "original", "changes": [change], "proposal": pid}))
    assert list(log(tmp_path)[0]["results"][0]) == ["changes", "correct", "total", "loss"]
    recipe = {"seeds": 1, "steps": 10, "patience": None}
    layers = [{"units": 2, "activation": "tanh"}]
    ref = wait(api, api.post(f"{mlp}/train", json={"layers": layers, "recipe": recipe, "proposal": pid}))["result"]["id"]
    assert list(log(tmp_path)[0]["results"][1])[-4:] == ["correct", "total", "loss", "recipe"]
    r = api.post(f"{mlp}/architectures", json={"trained": ref, "reference": ref, "version": "original", "name": "small"})
    assert r.status_code == 200, r.text
    origin = api.get("/api/models/small").json()["origin"]
    for x in (origin, origin["reference"]):
        assert list(x["val"]) == list(x["test"]) == ["total", "correct", "loss"]
