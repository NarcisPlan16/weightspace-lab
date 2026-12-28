"""Any file of weights of a network made with PyTorch, from the models folder to the exported package: the forward pass of the
real module is the proof that the weights that come out are the right ones."""
import copy
import io
import json
import zipfile

import pytest
import torch
from safetensors.torch import load as load_safetensors, save_file
from torch import nn

from test_app import fake, make, wait  # noqa: F401
from weightspace import card as cards
from weightspace import matrices
from weightspace.compact import compact, weight_tokens
from weightspace.context import Context
from weightspace.edits import whole
from weightspace.rounds import patch_key
from weightspace.store import Workspace
from weightspace.tools import Tools


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(6, 4), nn.ReLU(), nn.Linear(4, 2))
        self.decoder = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 6))

    def forward(self, x):
        return self.decoder(self.encoder(x))


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv, self.bn, self.head = nn.Conv2d(1, 4, 3), nn.BatchNorm2d(4), nn.Linear(4 * 6 * 6, 3)

    def forward(self, x):
        return self.head(torch.relu(self.bn(self.conv(x))).flatten(1))


class Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb, self.out = nn.Embedding(10, 4), nn.Linear(4, 10, bias=False)
        self.out.weight = self.emb.weight

    def forward(self, x):
        return self.out(self.emb(x))


def change(param, index, after):
    return {"param": param, "index": index, "after": after, "author": "manual"}


def op(param, rows, cols, how="mul", value=0.5, **more):
    return {"param": param, "rows": rows, "cols": cols, "op": how, "value": value, "author": "manual", **more}


def mlp():
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))


# Module, file, input and a patch.
CASES = {
    "mlp": (mlp, "mlp.pt", lambda: torch.randn(5, 4), [change("0.weight", [1, 2], 3.0)], [op("2.bias", [0, 3], None, "add", 1.0)]),
    "autoencoder": (Autoencoder, "ae.pth", lambda: torch.randn(5, 6), [change("decoder.2.bias", [5], -2.0)],
                    [op("encoder.0.weight", [0, 4], [1, 2])]),
    "cnn": (CNN, "cnn.pt", lambda: torch.randn(5, 1, 8, 8), [change("conv.weight", [1, 0, 2, 2], 4.0)],
            [op("conv.weight", [0, 2], [0, 1], rest=[[0, 3], [0, 1]]), op("bn.weight", [2, 4], None, "set", 0.25)]),
    "tied": (Tied, "tied.pt", lambda: torch.arange(10), [change("emb.weight", [3, 1], 2.0)], [op("emb.weight", [0, 10], [0, 1])]),
    "half": (lambda: mlp().half(), "half.pt", lambda: torch.randn(5, 4).half(), [change("0.weight", [0, 0], 1.5)],
             [op("2.weight", [0, 3], [0, 8])]),
    "safetensors": (CNN, "cnnst.safetensors", lambda: torch.randn(5, 1, 8, 8), [change("head.bias", [2], 1.0)],
                    [op("conv.weight", [0, 4], [0, 1], rest=[[1, 2], [0, 3]])]),
}


def write(path, state):
    if path.suffix == ".safetensors":
        save_file(state, path)
    else:
        torch.save({"state_dict": state, "epoch": 3} if path.stem == "ae" else state, path)


def read(raw, name):
    return load_safetensors(raw) if name.endswith(".safetensors") else torch.load(io.BytesIO(raw), weights_only=True)


def expected(module, changes, ops):
    """The module with the patch applied by hand."""
    out = copy.deepcopy(module)
    state = out.state_dict()  # The tensors of the module itself.
    for o in ops:
        ranges = [o["rows"], *([o["cols"]] if o["cols"] else []), *o.get("rest", [])]
        where = tuple(slice(*r) for r in ranges)
        t = state[o["param"]]
        t[where] = t[where] * o["value"] if o["op"] == "mul" else t[where] + o["value"] if o["op"] == "add" else o["value"]
    for c in changes:
        state[c["param"]][tuple(c["index"])] = c["after"]
    return out


@torch.no_grad()
def same(module, state, x):
    other = copy.deepcopy(module)
    for p in other.parameters():
        p.add_(1)  # So that what is not loaded shows.
    other.load_state_dict(state)
    assert torch.equal(module.eval()(x), other.eval()(x))


def exported(c, name, vid):
    r = c.get(f"/api/models/{name}/versions/{vid}/export")
    assert r.status_code == 200 and r.headers["content-disposition"].endswith('.zip"'), r.text
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        [weights] = [n for n in z.namelist() if n != "model.toml"]
        return r.content, weights, read(z.read(weights), weights), z.read("model.toml").decode()


def imported(c, files, name):
    iid = c.post("/api/imports").json()["id"]
    for filename, raw in files.items():
        assert c.put(f"/api/imports/{iid}/files/{filename}", content=raw).status_code == 200
    seen = c.post(f"/api/imports/{iid}/inspect")
    assert seen.status_code == 200, seen.text
    r = c.post(f"/api/imports/{iid}", json={"name": name, "card": seen.json()["card"]})
    assert r.status_code == 200, r.text
    return seen.json()


def evaluate(c, name, **body):
    j = wait(c, c.post(f"/api/models/{name}/evaluate", json={"base": "original", "changes": [], **body}))
    assert j["status"] == "done", j
    return j["result"]


@pytest.fixture
def api(make, tmp_path):
    (tmp_path / "models").mkdir()
    return make()


@pytest.mark.parametrize("case", CASES)
def test_the_round_trip(api, make, tmp_path, case):
    torch.manual_seed(1)
    build, filename, inputs, changes, ops = CASES[case]
    module, x = build(), inputs()
    stem, suffix = filename.split(".")
    write(tmp_path / "models" / filename, module.state_dict())

    m = api.get(f"/api/models/{stem}").json()
    assert m["family"] == "weights" and m["can"]["measure"] is False and m["can"]["run"] is (case in ("mlp", "autoencoder", "half"))
    assert m["metrics"] == [] and m["view"] == {} and m["versions"][0]["evaluation"] == {} and m["notes"]
    assert m["card"]["name"] == stem

    # Exported and imported as it is, then edited.
    package, weights, state, _ = exported(api, stem, "original")
    assert weights == ("weights.safetensors" if suffix == "safetensors" else "weights.pt")
    same(module, state, x)
    imported(api, {"m.zip": package}, "again")
    assert (tmp_path / "models/again/model.toml").is_file() and (tmp_path / "models/again" / weights).is_file()
    result = evaluate(api, "again", changes=changes, ops=ops)
    assert result["val"] is None and "parts" not in result
    v = api.post("/api/models/again/versions", json={"evaluation": result["evaluation"]}).json()
    assert v["evaluation"] == {} and v["format"] == (6 if any(c["param"].startswith("conv.weight") for c in [*changes, *ops]) else 5)

    reopened = make()
    assert [x["id"] for x in reopened.get("/api/models/again").json()["versions"]] == ["original", "v1"]
    diff = reopened.post("/api/models/again/diff", json={"base": "v1", "changes": [], "against": "original"}).json()
    assert set(diff["params"]) == {c["param"] for c in [*changes, *ops]}

    wanted = expected(module, changes, ops)
    package, _, state, _ = exported(reopened, "again", "v1")
    same(wanted, state, x)
    imported(reopened, {"m.zip": package}, "third")
    _, _, state, _ = exported(reopened, "third", "original")
    same(wanted, state, x)


def test_a_2d_mlp_of_the_app_is_opened_and_imported_as_it_is(api, tmp_path):
    api.post("/api/models/example")
    raw = (tmp_path / "models/mlp-2d.pt").read_bytes()
    m = api.get("/api/models/mlp-2d").json()
    assert m["card"] is None and m["notes"] == [] and m["can"]["measure"]
    seen = imported(api, {"other.pt": raw}, "copy")
    assert seen["card"] is None and seen["structure"]["family"] == "mlp-2d"
    assert (tmp_path / "models/copy.pt").read_bytes() == raw
    r = api.put("/api/models/copy/card", json={"card": {"name": "x", "task": "other", "network": {"kind": "unknown"}}})
    assert r.status_code == 422


def test_names_that_clash_are_all_reachable(api, tmp_path):
    models = tmp_path / "models"
    for name in ("net.pt", "net.pth", "net.safetensors"):
        write(models / name, mlp().state_dict())
    (models / "net").mkdir()
    torch.save(mlp().state_dict(), models / "net/w.pt")
    (models / "net/model.toml").write_text('name = "Folder"\ntask = "other"\n[network]\nkind = "unknown"\n')
    (models / "alone.toml").write_text("nothing")
    (models / ".hidden.pt").write_bytes(b"")
    names = api.get("/api/models").json()
    assert names == ["net", "net (2)", "net.pth", "net.safetensors"]
    assert all(api.get(f"/api/models/{n}").status_code == 200 for n in names)
    assert api.get("/api/models/net (2)").json()["card"]["name"] == "Folder"


def test_a_folder_needs_one_file_of_weights(api, tmp_path):
    (tmp_path / "models/two").mkdir()
    (tmp_path / "models/two/model.toml").write_text('name = "x"\ntask = "other"\n[network]\nkind = "unknown"\n')
    r = api.get("/api/models/two")
    assert r.status_code == 422 and "two" in r.json()["error"]


def test_the_card(api, make, tmp_path):
    torch.save(CNN().state_dict(), tmp_path / "models/cnn.pt")
    card = api.get("/api/models/cnn").json()["card"]
    v = api.post("/api/models/cnn/versions",
                 json={"evaluation": evaluate(api, "cnn", changes=[change("head.bias", [0], 1.0)])["evaluation"]}).json()
    sha = api.get("/api/models/cnn").json()["sha256"]
    card.update(name="Digits", description="Small digits.")
    r = api.put("/api/models/cnn/card", json={"card": card})
    assert r.status_code == 200 and r.json()["card"]["name"] == "Digits" and r.json()["card"]["description"] == "Small digits."
    assert [x["id"] for x in r.json()["versions"]] == ["original", v["id"]] and r.json()["sha256"] == sha
    assert cards.read((tmp_path / "models/cnn.toml").read_text()).name == "Digits"
    assert make().get("/api/models/cnn").json()["card"]["description"] == "Small digits."

    wrong = copy.deepcopy(card)
    wrong["network"]["layers"][0]["params"] = "cnov"
    r = api.put("/api/models/cnn/card", json={"card": wrong})
    assert r.status_code == 422 and "cnov" in r.json()["error"]
    assert api.get("/api/models/cnn").json()["card"] == card and not list((tmp_path / "models").glob(".*"))


@pytest.mark.parametrize("text", ["this is not TOML [", 'name = "x"\ntask = "other"\n[network]\nkind = "layers"\n'])
def test_a_damaged_card_does_not_stop_the_model(api, tmp_path, text):
    torch.save(mlp().state_dict(), tmp_path / "models/net.pt")
    (tmp_path / "models/net.toml").write_text(text)
    m = api.get("/api/models/net").json()
    assert m["card"]["name"] == "net" and m["notes"][0]["level"] == "warning" and "net.toml" in m["notes"][0]["text"]
    assert (tmp_path / "models/net.toml").read_text() == text


def test_a_module_with_weights_and_modules_inside(api, tmp_path):
    state = {"a.weight": torch.ones(3, 2), "a.b.weight": torch.ones(2, 2), "c.weight": torch.ones(2, 2), "a.d.weight": torch.ones(2, 2)}
    torch.save(state, tmp_path / "models/odd.pt")
    s = api.get("/api/models/odd").json()["structure"]
    blocks = []

    def walk(nodes):
        for n in nodes:
            if n["kind"] != "layer":
                blocks.append(n["id"])
            walk(n.get("children", []))

    walk(s["tree"])
    assert len(blocks) == len(set(blocks)) and not set(blocks) & {x["id"] for x in s["layers"]}
    leaves = [n["name"] for n in s["tree"] if n["kind"] == "layer"]
    assert [x["name"] for x in s["layers"]] == ["a", "a.b", "c", "a.d"] and leaves == ["c"] and s["flow"] == "unknown"


def test_internal_memories_are_never_changed(api, fake, tmp_path):
    torch.save(CNN().state_dict(), tmp_path / "models/cnn.pt")
    memory = change("bn.running_mean", [0], 1.0)
    for body in ({"changes": [memory]}, {"changes": [], "excluded": [memory], "ops": [op("head.bias", [0, 1], None)]},
                 {"changes": [], "ops": [op("bn.running_var", [0, 4], None)]}):
        r = api.post("/api/models/cnn/evaluate", json={"base": "original", **body})
        assert r.status_code == 422 and "memòria interna" in r.json()["error"]
    j = round_of(api, fake, {"summary": "s", "edits": [{"statement": "bn.running_mean[0] = 1", "reason": "r"}]}, name="cnn")
    assert j["status"] == "failed" and "memòria interna" in j["error"]


# The LLM.

PATCH = {"summary": "s", "edits": [{"statement": "0.weight[0, 0:2] *= 0.5", "reason": "r"}]}


def ask(c, name="net", **kw):
    return c.post(f"/api/models/{name}/preview", json={"provider": "claude", "model": "m", "base": "original", "goal": "g", **kw})


def round_of(c, fake, reply, name="net", **kw):
    fake.reply = reply
    return wait(c, c.post(f"/api/previews/{ask(c, name, **kw).json()['id']}/send"))


def told(r, system=False):
    """What the user's messages of a request say, and its instructions too with `system`."""
    body = r.json()["request"]
    parts = [*([body["system"]] if system else []), *(m["content"] for m in body["messages"])]
    return "\n".join(x if isinstance(x, str) else "\n".join(y["text"] for y in x) for x in parts)


def log(tmp_path):
    return [json.loads(f.read_text("utf-8")) for f in (tmp_path / "proposals").glob("*.json")]


@pytest.fixture
def net(api, tmp_path):
    torch.save(mlp().state_dict(), tmp_path / "models/net.pt")
    return api


def test_rounds_by_hand_without_measuring(net, fake, tmp_path):
    first = ask(net)
    text = told(first)
    assert "Nothing is measured" in text and "0.weight" in text and "activation relu (assumed)" in text
    assert "one after another" in text and not {"fixed", "broken", "improve the result", "Result:"} & set(text.split("\n"))
    j = round_of(net, fake, PATCH)
    assert j["status"] == "done", j
    result = evaluate(net, "net", changes=[], ops=j["result"]["ops"], proposal=j["result"]["id"])
    [entry] = log(tmp_path)
    assert result["val"] is None and set(entry["results"][0]) == {"changes", "ops"}
    text = told(ask(net, evaluation=result["evaluation"], history=[result["evaluation"]]))
    assert "Patch you must start from" in text and "Nothing was measured" in text
    assert "Patches of earlier rounds (nothing was measured):\n- changes: 0.weight[0, 0:2] *= 0.5" in text
    for word in ("fixed", "broken", "did not improve", "Evaluated", "points"):
        assert word not in text


def test_there_is_no_automatic_iteration(net):
    r = ask(net, auto={"criteria": [{"metric": "accuracy", "target": 1}], "limits": {"rounds": 1}})
    assert r.status_code == 422 and "no hi ha res per mesurar" in r.json()["error"]


def test_the_tools_read_and_try_without_measuring(net, fake):
    budget = {"queries": 3, "trials": 2, "threshold": 1}
    request = ask(net, tools=budget)
    text = told(request, system=True)
    assert "Layers, one after another from input to output" in text and "Nothing is measured: nothing tells" in text
    assert "You only see the exploration half" not in text and "and measured" not in text
    replies = iter([{"action": "look", "tool": "stats", "args": '{"target": "0"}', "summary": "", "edits": []},
                    {"action": "try", "tool": "", "args": "", "summary": "", "edits": PATCH["edits"]},
                    {"action": "propose", "tool": "", "args": "", **PATCH}])
    fake.__class__ = type("Turns", (fake.__class__,), {"__call__": lambda self, r: (
        setattr(self, "reply", next(replies)) if not r.url.path.endswith("/models") else None, super(type(self), self).__call__(r))[1]})
    j = wait(net, net.post(f"/api/previews/{ask(net, tools=budget).json()['id']}/send"))
    assert j["status"] == "done", j
    stats, tried = (s["result"] for s in j["result"]["steps"])
    assert "0.weight" in stats and "Weights changed: 2" in tried and "Nothing is measured" in tried and "metrics" not in tried


def test_a_python_protocol(net, fake, tmp_path):
    folder = tmp_path / "protocols/seen"
    folder.mkdir(parents=True)
    (folder / "protocol.md").write_text("---\nname: Seen\n---\n# User\nx\n")
    (folder / "protocol.py").write_text(
        "import json\n"
        "def request(ctx):\n"
        "    return Request('', [{'role': 'user', 'content': json.dumps([ctx.metrics, ctx.examples, ctx.field('examples'),\n"
        "        ctx.field('history'), ctx.layers[0]['inputs'], sorted(ctx.weights)])}])\n"
        "def reply(ctx, answer):\n"
        "    return Proposal('s', ['0.bias[0] = 1'])\n")
    seen = json.loads(told(ask(net, protocol="seen")))
    assert seen == [{}, [], "", "", 4, ["0.bias", "0.weight", "2.bias", "2.weight"]]
    j = round_of(net, fake, "anything", protocol="seen")
    assert j["status"] == "done" and j["result"]["changes"][0]["after"] == 1


def test_weights_that_cannot_fit_are_not_even_written(net, tmp_path, monkeypatch):
    monkeypatch.setattr("weightspace.context.compact", lambda *a: pytest.fail("written"))
    r = ask(net, context=50)
    assert r.status_code == 422 and "context del model és de 50" in r.json()["error"]
    w = Workspace(tmp_path / "models/net.pt", tmp_path / "versions")
    with pytest.raises(pytest.fail.Exception):
        Context(w, "original", "g", room=10**6).field("weights")


def test_the_overview_of_a_layer_without_sizes(api, tmp_path):
    torch.save({"odd.scale": torch.ones(2, 3, 4), "odd.shift": torch.ones(5)}, tmp_path / "models/odd.pt")
    text = told(ask(api, "odd", tools={"queries": 1, "trials": 0, "threshold": 1}))
    assert "None" not in text and "scale [2, 3, 4]" in text and "in the order of the file" in text


def test_the_log_of_a_model_without_measures_can_be_listed(net, fake):
    round_of(net, fake, PATCH)
    assert [x["model"] for x in net.get("/api/storage/log").json()] == ["net"]


def test_a_version_with_nan_weights_can_be_deleted_around(api, tmp_path):
    state = mlp().state_dict()
    state["2.weight"][0, 0] = float("nan")
    torch.save(state, tmp_path / "models/nan.pt")
    for base, value in (("original", 1.0), ("v1", 2.0)):
        e = evaluate(api, "nan", base=base, changes=[change("0.weight", [0, 0], value)])
        api.post("/api/models/nan/versions", json={"evaluation": e["evaluation"]})
    r = api.post("/api/storage/versions/delete", json={"ids": ["nan/v1"]})
    assert r.status_code == 200 and r.json()["count"] == 1


def test_nothing_is_assumed_once_the_card_assumes_nothing(api, tmp_path):
    torch.save({"state_dict": mlp().state_dict()}, tmp_path / "models/net.pt")
    m = api.get("/api/models/net").json()
    assert {n["level"] for n in m["notes"]} >= {"assumed"}
    for x in m["card"]["network"]["layers"]:
        x["source"] = "user"
    notes = api.put("/api/models/net/card", json={"card": m["card"]}).json()["notes"]
    assert "assumed" not in {n["level"] for n in notes} and any("state_dict" in n["text"] for n in notes)


def test_protocols_are_tried_and_storage_is_listed(net, fake, tmp_path):
    shown = net.post("/api/models/net/protocols/default/preview", json={"base": "original", "goal": "g"})
    assert shown.status_code == 200 and "Nothing is measured" in shown.json()["text"]
    r = net.post("/api/models/net/protocols/default/read", json={"base": "original", "text": json.dumps(PATCH)})
    assert r.status_code == 200 and r.json()["weights"] == 2
    folder = tmp_path / "protocols/whole"
    folder.mkdir(parents=True)
    (folder / "protocol.md").write_text("---\nname: Whole\nreply: matrices\n---\n# User\n{{weights}}\n{{reply_format}}\n")
    reply = {"summary": "s", "matrices": [{"param": "2.bias", "values": [[1, 2, 3]], "reason": "r"}]}
    j = round_of(net, fake, reply, protocol="whole")
    assert j["status"] == "done", j
    drafted = net.get("/api/storage/matrices")
    assert drafted.status_code == 200 and len(drafted.json()) == 1
    e = evaluate(net, "net", ops=j["result"]["ops"])
    net.post("/api/models/net/versions", json={"evaluation": e["evaluation"], "proposals": [j["result"]["id"]]})
    [version] = net.get("/api/storage/versions").json()
    [entry] = net.get("/api/storage/log").json()
    assert version["model"] == "net" and entry["used"] == [version["name"]] and net.get("/api/storage/matrices").status_code == 200


def test_weights_that_are_not_finite(api, tmp_path):
    torch.manual_seed(0)
    module = CNN()
    with torch.no_grad():
        module.conv.weight[0, 0, 0, 0], module.conv.weight[1, 0, 0, 0], module.head.bias[0] = float("nan"), float("inf"), float("-inf")
        module.bn.running_mean[0] = float("nan")
    torch.save(module.state_dict(), tmp_path / "models/cnn.pt")
    r = api.get("/api/models/cnn")
    assert r.status_code == 200 and r.json()["weight_tokens"] > 0
    at = "/api/models/cnn/versions/original/params"
    w = api.get(f"{at}/conv.weight").json()
    finite = module.conv.weight[:, :, 0, 0]
    assert w["values"][0][0] == "NaN" and w["values"][1][0] == "inf" and w["max"] == pytest.approx(float(finite[torch.isfinite(finite)].abs().max()))
    assert api.get(f"{at}/head.bias").json()["values"][0] == ["-inf"]
    assert api.get(f"{at}/bn.running_mean").json()["values"][0] == ["NaN"]
    m = api.get(f"{at}/conv.weight/map").json()
    assert m["mean"][0] == [None] and m["peak"][1] == [None] and m["mean"][2][0] is not None and m["max"] == w["max"]

    def diff(**body):
        return api.post("/api/models/cnn/diff", json={"base": "original", "against": "original", "changes": [], **body})

    # NaN is the same as NaN: only what is set counts.
    fix = op("conv.weight", [0, 2], [0, 1], "set", 0.5, rest=[[0, 1], [0, 1]])
    assert diff(ops=[]).json() == {"params": {}}
    assert diff(ops=[fix]).json()["params"]["conv.weight"]["count"] == 2
    assert diff(ops=[op("conv.weight", [2, 3], [0, 1], "mul", 1.0, rest=[[0, 1], [0, 1]])]).json() == {"params": {}}
    for how in ("mul", "add"):
        r = diff(ops=[{**fix, "op": how}])
        assert r.status_code == 422 and "no és finit" in r.json()["error"], r.text
    result = evaluate(api, "cnn", changes=[change("head.bias", [0], 1.0)], ops=[fix])
    saved = api.post("/api/models/cnn/versions", json={"evaluation": result["evaluation"], "name": "Fixed"})
    assert saved.status_code == 200, saved.text
    assert api.get("/api/models/cnn").json()["versions"][1]["changes"][0]["before"] == "-inf"

    state = module.state_dict()
    assert patch_key(state, {k: v.clone() for k, v in state.items()}) == ""
    assert patch_key(state, {**state, "head.bias": state["head.bias"].nan_to_num()}) != ""
    ref = matrices.Drafts(tmp_path / "drafts").put(state["conv.weight"].clone())
    whole_ = whole(state, "conv.weight", ref, {})
    assert whole_["count"] == 0
    assert weight_tokens({k: v.repeat(1000) for k, v in state.items() if v.dim() == 1}) > 0
    tools = Tools(Workspace(tmp_path / "models/cnn.pt", tmp_path).adapter, state)
    for name, args in (("stats", {"target": "conv"}), ("stats", {"target": "head.bias"}), ("read", {"param": "conv.weight"})):
        assert "conv.weight" in (out := tools.run(name, args)) or "head.bias" in out, out
    # A finite weight keeps its figures: the scale does not come from what is not finite.
    assert " 0 0" not in compact("x", torch.tensor([float("nan"), 0.25, -0.125]))
    tried = tools.run("try", {"statements": ["conv.weight[0:2, 0, 0, 0] = 0.5"]})
    assert "Weights changed: 2" in tried, tried
