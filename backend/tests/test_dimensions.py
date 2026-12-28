"""Tensors of any number of dimensions and of half precision, with a second small family of models only for the tests."""
import json

import pytest
import torch

from test_app import fake, make, wait  # noqa: F401
from weightspace import adapters, compact, matrices
from weightspace.blocks import outline
from weightspace.context import Context
from weightspace.edits import apply_ops, check_op, covers, parse_statement, size, split, statement
from weightspace.library import Library
from weightspace.maps import differences, plane, summarise
from weightspace.problem import Problem
from weightspace.protocol import Proposal, read_proposal
from weightspace.results import fingerprint
from weightspace.rounds import patch_key
from weightspace.store import Workspace, check_changes, resolve
from weightspace.tools import Tools

FORMAT = "tiny-conv-1"
M = "/api/models/conv"
HALVES = ("head.weight", "head.bias")  # bfloat16 and float16.


class TinyConv:
    """A kernel of 4 dimensions, a vector, a tensor of 3, halves and a double, an internal memory, a counter and a scalar."""

    family = "tiny-conv"
    can = adapters.Can()
    locked = {"norm.running_mean"}

    def __init__(self, blob):
        self.state, self.origin = blob["state"], blob.get("origin")

    def structure(self):
        def layer(id, kind, inputs, outputs):
            found = [{"name": k, "role": k.rsplit(".", 1)[1], "shape": list(t.shape)} for k, t in self.state.items() if k.split(".")[0] == id]
            return {"id": id, "name": id, "type": kind, "inputs": inputs, "outputs": outputs, "activation": "",
                    "size": sum(self.state[p["name"]].numel() for p in found), "params": found}

        layers = [layer("conv", "Conv2d", 2, 3), layer("norm", "Norm", None, None), layer("mix", "Other", None, None),
                  layer("head", "Linear", 3, 2)]
        return {"family": self.family, "inputs": [], "layers": layers, "tree": outline(layers), "flow": "unknown",
                "params": sum(x["size"] for x in layers), "note": ""}

    def view(self):
        return {}

    def evaluate(self, state, split, part=None):
        yield 0.5
        total = sum(float(t.double().sum()) for t in state.values())
        return {"split": split, "metrics": {"error": round(total, 6)},
                "measured_with": {"network": fingerprint("tiny-conv"), "evaluation": fingerprint("sum")}}

    def metrics(self):
        return [{"id": "error", "label": "Error", "unit": "", "better": "min", "min": -1e9, "max": 1e9, "integer": False, "example": 0}]

    def llm_task(self):
        return "Convolution."

    def llm_examples(self, result):
        return f"Error: {result['metrics']['error']}."

    def llm_effect(self, base, result):
        return f"Result: {self.llm_line(base, result)}."

    def llm_line(self, base, result):
        return f"error {result['metrics']['error']}"

    def export(self, state, note, origin):
        return {"format": FORMAT, "state": state, "note": note, "origin": origin}


def state():
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g) / 2
    return {"conv.weight": r(3, 2, 3, 3), "conv.bias": r(3), "norm.running_mean": r(3), "norm.batches": torch.tensor(7),
            "mix.table": r(2, 3, 4).double(), "mix.scale": torch.tensor(1.5), "head.weight": r(2, 3).bfloat16(),
            "head.bias": r(2).half()}


@pytest.fixture
def family(tmp_path, monkeypatch):
    monkeypatch.setitem(adapters.FAMILIES, FORMAT, TinyConv)
    (tmp_path / "models").mkdir()
    torch.save({"format": FORMAT, "state": state()}, tmp_path / "models/conv.pt")


@pytest.fixture
def api(family, make):
    return make()


def op(param, rows, cols, rest=None, how="mul", value=0.5):
    return {"param": param, "rows": rows, "cols": cols, **({"rest": rest} if rest is not None else {}),
            "op": how, "value": value, "author": "manual"}


KERNEL = op("conv.weight", [2, 3], [0, 2], [[0, 1], [0, 3]])


def evaluate(c, **body):
    j = wait(c, c.post(f"{M}/evaluate", json={"base": "original", "changes": [], **body}))
    assert j["status"] == "done", j
    return j["result"]


@pytest.mark.parametrize("text", ["conv.weight[2, :, 0, :] *= 0.5", "conv.weight[:, 1, 1, 1] = [1, 2, 3]", "mix.table[0, :, 1:3] += -0.25",
                                  "head.weight[1, :] *= 2", "head.bias[0] = 0.25", "conv.weight[0, 0, 0, 0] = 2"])
def test_statements_go_and_come_back(text):
    s = state()
    found = parse_statement(text, s)
    assert statement(found, s) == text and check_op(s, {**found, "author": "llm"}) == {**found, "author": "llm"}
    assert ("rest" in found) == (s[found["param"]].dim() > 2)
    after = apply_ops(s, [found])
    assert after[found["param"]].dtype == s[found["param"]].dtype and 0 < int((after[found["param"]] != s[found["param"]]).sum()) <= size(found)
    assert [k for k in s if after[k] is not s[k]] == [found["param"]]


def test_the_ranges_of_every_dimension_count():
    s = state()
    found = parse_statement("conv.weight[1:3, 0, :, 0:2] -= 1", s)
    assert size(found) == 12 and found["rest"] == [[0, 3], [0, 2]]
    assert covers(found, "conv.weight", [1, 0, 2, 1]) and not covers(found, "conv.weight", [1, 0, 2, 2])
    one = parse_statement("conv.weight[0, 1, 2, 0] = 3", s)
    assert split([one]) == ([], [{"param": "conv.weight", "index": [0, 1, 2, 0], "after": 3.0}])
    after = apply_ops(s, [one])
    assert after["conv.weight"][0, 1, 2, 0] == 3


@pytest.mark.parametrize("text, why", [
    ("conv.weight[0, 0] = 1", "4 rangs"), ("conv.weight[0, 0, 0, 5] = 1", "no és dins"), ("conv.weight[0, :, :, 0] = [1, 2]", "una sola posició"),
    ("head.weight[:, :] = [1, 2]", "una fila"), ("mix.scale[0] = 1", "escalar"), ("norm.batches[0] = 1", "escalar"),
    ("norm.running_mean[0] = 1", "memòria interna")])
def test_what_cannot_be_written(text, why):
    with pytest.raises(Problem) as e:
        parse_statement(text, state(), locked=TinyConv.locked)
    assert why in e.value.message


@pytest.mark.parametrize("wrong", [op("conv.weight", [0, 1], [0, 1]), op("conv.weight", [0, 1], [0, 1], [[0, 3]]),
                                   op("conv.weight", [0, 1], [0, 1], [[0, 3], [0, 4]]), op("head.weight", [0, 1], [0, 1], [[0, 1]]),
                                   op("norm.running_mean", [0, 1], None), op("mix.scale", [0, 1], None)])
def test_operations_that_do_not_fit(wrong):
    with pytest.raises(Problem):
        check_op(state(), wrong, locked=TinyConv.locked)


def test_neither_memories_nor_counters_take_changes():
    s = {**state(), "steps": torch.tensor([1, 2])}
    for param, index, locked in (("steps", [0], ()), ("norm.running_mean", [0], TinyConv.locked), ("mix.scale", [], ())):
        with pytest.raises(Problem):
            check_changes(s, [{"param": param, "index": index, "after": 1}], locked)


@pytest.mark.parametrize("name", [*HALVES, "mix.table", "conv.weight"])
def test_every_precision(name):
    s = state()
    index = [0] * s[name].dim()
    new = resolve(s, [], check_changes(s, [{"param": name, "index": index, "after": 0.75}]))
    assert new[name].dtype == s[name].dtype and new[name][tuple(index)] == 0.75 and new["conv.bias"] is s["conv.bias"]
    assert patch_key(s, new) and not patch_key(s, dict(s))
    assert compact.compact(name, s[name]).startswith(f"{name} (")
    assert differences(s[name], new[name])["count"] == 1
    assert summarise(plane(new[name]), 4, 4)["max"] > 0
    ref = matrices.hold(new[name])
    assert torch.equal(matrices.load(ref), new[name]) and matrices.load(ref).dtype == s[name].dtype
    assert Tools(TinyConv({"state": s}), s).run("stats", {"target": name}).startswith(f"{name} (shape")


def test_more_than_two_dimensions_are_written_a_line_for_each_of_the_first():
    head, *lines = compact.compact("conv.weight", state()["conv.weight"]).split("\n")
    assert "(3 x 2 x 3 x 3)" in head and "flattened in order" in head and [len(x.split()) for x in lines] == [18] * 3
    assert "a single number" in compact.compact("mix.scale", torch.tensor(1.5))


def test_the_tokens_of_a_large_network_are_estimated(monkeypatch):
    g = torch.Generator().manual_seed(0)
    s = {"a": torch.randn(300, 1000, generator=g), "b": torch.randn(50_000, generator=g).bfloat16(), "c": torch.tensor(3)}
    guess = compact.weight_tokens(s)
    exact = compact.estimate_tokens("\n".join(compact.compact(k, t) for k, t in s.items()))
    assert abs(guess - exact) < 0.02 * exact
    monkeypatch.setattr(compact, "compact", lambda *a: pytest.fail("It writes them."))
    assert compact.weight_tokens(s) == guess


def test_the_zones_of_a_difference_are_of_one_matrix():
    a = state()["conv.weight"]
    b = a.clone()
    b[2, 1, 0, 0] += 1
    b[0, 0, 2, 2] += 1
    assert differences(a, b) == {"count": 2, "zones": [[0, 0], [0, 0], [0, 1]]}
    assert differences(a, b, at=[2, 2])["zones"] == [[1, 0], [0, 0], [0, 0]]
    assert differences(a, b, 2, 1)["zones"] == [[0], [1]]


def test_windows_and_maps_of_one_matrix(api):
    s = state()
    base = f"{M}/versions/original/params"
    w = api.get(f"{base}/conv.weight?at=2,1").json()
    assert w["shape"] == [3, 2] and w["values"] == s["conv.weight"][:, :, 2, 1].tolist()
    assert api.get(f"{base}/conv.weight").json()["values"] == s["conv.weight"][:, :, 0, 0].tolist()
    assert api.get(f"{base}/mix.table/map?at=3").json()["shape"] == [2, 3]
    for name in (*HALVES, "mix.scale", "norm.batches", "norm.running_mean"):
        assert api.get(f"{base}/{name}").status_code == api.get(f"{base}/{name}/map").status_code == 200, name
    for query in ("conv.weight?at=0", "conv.weight?at=0,3", "conv.weight?at=a", "conv.weight?at=0,0,0", "conv.bias?at=0", "conv.weight/map?at=9,9"):
        assert api.get(f"{base}/{query}").status_code == 422, query
    assert api.get("/api/models/conv").json()["weight_tokens"] > 0


def test_evaluate_save_reopen_delete_and_export(api, make, tmp_path):
    change = {"param": "head.weight", "index": [1, 2], "after": 0.5, "author": "manual"}
    d = api.post(f"{M}/diff", json={"base": "original", "against": "original", "changes": [change], "ops": [KERNEL], "at": {"conv.weight": [0, 1]}}).json()
    assert d["params"]["conv.weight"]["count"] == 6 and d["params"]["conv.weight"]["zones"][2] == [1, 1] and d["params"]["head.weight"]["count"] == 1
    assert set(d["params"]) == {"conv.weight", "head.weight"}
    for at in ({"conv.weight": [0]}, {"nothing": []}, {"conv.bias": [0]}):
        assert api.post(f"{M}/diff", json={"base": "original", "against": "original", "changes": [], "at": at}).status_code == 422, at
    flat = api.post(f"{M}/versions", json={"evaluation": evaluate(api, changes=[change])["evaluation"]}).json()
    assert flat["format"] == 5
    v = api.post(f"{M}/versions", json={"evaluation": evaluate(api, base="v1", ops=[KERNEL])["evaluation"]}).json()
    assert v["format"] == 6 and v["ops"] == [{**KERNEL, "reason": ""}]
    above = api.post(f"{M}/versions", json={"evaluation": evaluate(api, base="v2", changes=[{**change, "after": 1}])["evaluation"]}).json()
    assert above["format"] == 6  # Its trace has them.
    want = state()["conv.weight"][2, :2, 0] * 0.5
    again = make()
    assert [x["id"] for x in again.get(M).json()["versions"]] == ["original", "v1", "v2", "v3"]
    assert again.get(f"{M}/versions/v3/params/conv.weight").json()["values"][2] == want[:, 0].tolist()
    r = again.post("/api/storage/versions/delete", json={"ids": ["conv/v1", "conv/v2"]})
    assert r.status_code == 200 and r.json()["count"] == 2, r.text
    assert make().get(f"{M}/versions/v3/params/conv.weight").json()["values"][2] == want[:, 0].tolist()
    (tmp_path / "x.pt").write_bytes(api.get(f"{M}/versions/original/export").content)
    assert torch.load(tmp_path / "x.pt", weights_only=True)["state"]["head.weight"].dtype == torch.bfloat16


def test_locked_and_scalar_parameters_are_refused_by_the_app(api):
    for o in (op("norm.running_mean", [0, 1], None), op("norm.batches", [0, 1], None), op("mix.scale", [0, 1], None)):
        assert api.post(f"{M}/evaluate", json={"base": "original", "changes": [], "ops": [o]}).status_code == 422
    change = {"param": "norm.running_mean", "index": [0], "after": 1, "author": "manual"}
    assert api.post(f"{M}/evaluate", json={"base": "original", "changes": [change]}).status_code == 422


def ask(api, **kw):
    return api.post(f"{M}/preview", json={"provider": "claude", "model": "m", "base": "original", "goal": "g", **kw})


def test_the_default_request_explains_the_ranges_and_reads_them(api, fake):
    pre = ask(api).json()
    system = pre["request"]["system"]
    text = system if isinstance(system, str) else system[0]["text"]
    assert "one range for each, in the order of its shape, not just two: conv.weight[0, :, 0, 0] *= 0.5\n" in text
    assert "flattened in order" in pre["request"]["messages"][0]["content"]
    fake.reply = {"summary": "s", "edits": [{"statement": "conv.weight[2, 0:2, 0, :] *= 0.5", "reason": "r"}]}
    j = wait(api, api.post(f"/api/previews/{pre['id']}/send"))
    assert j["status"] == "done" and j["result"]["ops"][0]["rest"] == [[0, 1], [0, 3]], j


def test_a_reply_cannot_change_a_memory(api, fake):
    fake.reply = {"summary": "s", "edits": [{"statement": "norm.running_mean[0] = 1", "reason": "r"}]}
    j = wait(api, api.post(f"/api/previews/{ask(api).json()['id']}/send"))
    assert j["status"] == "failed" and "memòria interna" in j["error"], j


def test_whole_tensors_of_more_than_two_dimensions(family, tmp_path, fake, make):
    from test_protocols import put

    w = Workspace(tmp_path / "models/conv.pt", tmp_path / "versions")
    s = w.state("original")
    new = s["conv.weight"] * 2
    ops, changes = read_proposal(s, Proposal(weights={"conv.weight": new.tolist()}), Library(tmp_path / "protocols").load("default").limits, w.drafts)
    [found] = ops
    assert found["op"] == "matrix" and found["rows"] == [0, 3] and found["cols"] == [0, 2] and found["rest"] == [[0, 3], [0, 3]]
    assert found["count"] == new.numel() and len(found["top"]["index"]) == 4 and check_op(s, {**found, "author": "llm"})["ref"] == found["ref"]
    assert statement(found, s) == "conv.weight = a new matrix (54 weights)" and torch.equal(apply_ops(s, ops)["conv.weight"], new)
    with pytest.raises(Problem):
        read_proposal(s, Proposal(weights={"norm.running_mean": [1, 2, 3]}), None, None, locked=TinyConv.locked)
    put(tmp_path, "whole", "---\nname: Whole\nreply: matrices\n---\n# System\n{{reply_format}}\n\n# User\n{{weights}}\n")
    c = make()
    asked = Library(tmp_path / "protocols").load("whole").request(Context(w, "original", "g"))
    depths = asked.schema["properties"]["matrices"]["items"]["properties"]["values"]["anyOf"]
    assert len(depths) == 3 and "nested once for each dimension" in asked.system
    fake.reply = {"summary": "s", "matrices": [{"param": "conv.weight", "values": new.tolist(), "reason": "r"}]}
    j = wait(c, c.post(f"/api/previews/{ask(c, protocol='whole').json()['id']}/send"))
    assert j["status"] == "done", j
    r = evaluate(c, ops=j["result"]["ops"])
    assert c.post(f"{M}/versions", json={"evaluation": r["evaluation"]}).json()["format"] == 6
    ref = j["result"]["ops"][0]["ref"]
    assert c.get(f"{M}/matrices/{ref}?at=1,1").json()["values"] == new[:, :, 1, 1].tolist()
    assert c.get(f"{M}/matrices/{ref}/map?at=1,1").json()["shape"] == [3, 2]
    assert c.get(f"{M}/matrices/{ref}?at=1").status_code == 422


def test_tools_read_and_try(family, tmp_path):
    w = Workspace(tmp_path / "models/conv.pt", tmp_path / "versions")
    tools = Tools(w.adapter, w.state("original"))
    assert "rest" in tools.available()[0]["args"]
    out = tools.run("read", {"param": "conv.weight", "rows": [0, 1], "rest": [[0, 1], [0, 3]]})
    assert out.startswith("rows 0:1, cols 0:2, rest [0:1, 0:3] of conv.weight") and "(1 x 2 x 1 x 3)" in out
    assert tools.run("read", {"param": "conv.weight", "rest": [[0, 1]]}).startswith("Error:")
    assert "1.5" in tools.run("read", {"param": "mix.scale"}) or "150" in tools.run("read", {"param": "mix.scale"})
    assert "by position of the first dimension" in tools.run("stats", {"target": "conv.weight"})
    out = tools.run("try", {"statements": ["conv.weight[2, 0:2, 0, :] *= 3", "head.weight[0, 0] += 1"]})
    assert "Weights changed: 7" in out and "conv.weight[2, " in out, out
    assert tools.run("try", {"statements": ["norm.running_mean[0] = 1"]}).startswith("Error:")


def test_a_long_read_of_a_long_dimension_is_cut():
    s = {"t": torch.ones(1, 1, 2000) * 123}
    out = Tools(TinyConv({"state": s}), s).run("read", {"param": "t"})
    assert "fit in one answer" in out and len(out) <= 8000


def test_models_without_them_are_told_nothing_new(tmp_path):
    s = {"w": torch.ones(2, 2)}
    assert "rest" not in Tools(TinyConv({"state": s}), s).available()[0]["args"]


def test_a_python_protocol_gets_every_shape_and_replies_with_them(api, fake, tmp_path):
    from test_protocols import put

    put(tmp_path, "py", code="""
def request(ctx):
    return Request(messages=str({k: (v.shape, str(v.dtype)) for k, v in ctx.weights.items()}))

def reply(ctx, answer):
    return Proposal(summary="py", statements=["conv.weight[0, 0, 0, 0] = 0.5"], weights={"mix.table": ctx.weights["mix.table"] * 2})
""")
    pre = ask(api, protocol="py").json()
    text = pre["request"]["messages"][0]["content"]
    assert "'conv.weight': ((3, 2, 3, 3), 'float32')" in text and "'head.weight': ((2, 3), 'float32')" in text
    fake.reply = {"anything": 1}
    j = wait(api, api.post(f"/api/previews/{pre['id']}/send"))
    assert j["status"] == "done", j
    [matrix] = j["result"]["ops"]
    assert matrix["param"] == "mix.table" and matrix["rest"] == [[0, 4]] and j["result"]["changes"][0]["index"] == [0, 0, 0, 0]
