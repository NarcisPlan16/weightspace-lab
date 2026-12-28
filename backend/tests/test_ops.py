"""Changes by blocks, from the request to the saved version."""
import json

import httpx
import pytest
import torch

from test_app import evaluate, fake, make, api, wait  # noqa: F401
from test_families import TinyAE, blob, FORMAT
from weightspace import adapters
from weightspace.edits import parse_statement, split
from weightspace.llm import DEFAULTS, LLM
from weightspace.results import summary
from weightspace.store import resolve

M = "/api/models/mlp-2d"


def op(param, rows, cols, kind, value, author="manual"):
    return {"param": param, "rows": rows, "cols": cols, "op": kind, "value": value, "author": author}


def change(param, index, after, author="manual"):
    return {"param": param, "index": index, "after": after, "author": author}


def run(c, ops=(), changes=(), excluded=(), base="original", url=M):
    return wait(c, c.post(f"{url}/evaluate", json={"base": base, "ops": list(ops), "changes": list(changes),
                                                    "excluded": list(excluded)}))


def weights(c, vid, name, url=M):
    return torch.tensor(c.get(f"{url}/versions/{vid}/params/{name}").json()["values"])


def save(c, j, url=M):
    assert j["status"] == "done", j
    r = c.post(f"{url}/versions", json={"evaluation": j["result"]["evaluation"]})
    assert r.status_code == 200, r.text
    return r.json()


def test_resolve_applies_operations_then_discarded_then_changes():
    base = {"w": torch.arange(4, dtype=torch.float32)}
    out = resolve(base, [op("w", [0, 4], None, "mul", 10.0)], [change("w", [0], 7.0)], [change("w", [1], 0.0)])
    assert out["w"].tolist() == [7, 1, 20, 30]
    assert base["w"].tolist() == [0, 1, 2, 3]


def test_a_single_weight_set_becomes_a_change_unless_touched_later():
    state = {"w": torch.zeros(2, 2)}
    ops = [parse_statement(t, state) for t in ("w[0, 0] = 1", "w[1, 1] = 2", "w[1, :] *= 3")]
    kept, changes = split(ops)
    assert changes == [{"param": "w", "index": [0, 0], "after": 1.0}]
    assert kept == ops[1:]


def test_a_version_with_operations_opens_again_and_exports(api, make, tmp_path):
    before = weights(api, "original", "capa1.weight")
    hand = change("capa1.weight", [0, 0], 4.0)
    out = change("capa1.weight", [1, 0], 9.0, "llm")
    v = save(api, run(api, [op("capa1.weight", [0, 2], [0, 2], "mul", 2.0)], [hand], [out]))
    assert v["format"] == 5 and v["ops"][0]["op"] == "mul"
    assert v["excluded"] == [{"param": "capa1.weight", "index": [1, 0]}]
    expected = before.clone()
    expected[:2] *= 2
    expected[0, 0], expected[1, 0] = 4.0, before[1, 0]
    assert torch.equal(weights(api, "v1", "capa1.weight"), expected)
    again = make()
    assert torch.equal(weights(again, "v1", "capa1.weight"), expected)
    assert again.get(M).json()["versions"][1]["evaluation"] == v["evaluation"]
    path = tmp_path / "out.pt"
    path.write_bytes(again.get(f"{M}/versions/v1/export").content)
    assert torch.equal(torch.load(path, weights_only=True)["state"]["capa1.weight"], expected)


def test_a_version_without_operations_has_no_fields_for_them(api, tmp_path):
    save(api, run(api, changes=[change("capa1.bias", [0], 1.0)]))
    saved = json.loads((tmp_path / "versions/mlp-2d/v1.json").read_text("utf-8"))
    assert list(saved) == ["id", "name", "parent", "changes", "created", "model_sha256", "app_version", "provenance", "evaluation", "format"]
    val = saved["evaluation"]["val"]
    assert saved["format"] == 5 and list(val) == ["split", "metrics", "examples", "measured_with", "views"]
    assert list(val["examples"][0]) == ["id", "ok", "output"] and len(val["examples"]) == 200


def test_an_old_version_still_opens(api, make, tmp_path):
    v = save(api, run(api, changes=[change("capa1.bias", [0], 1.0)]))
    f = tmp_path / "versions/mlp-2d/v1.json"
    old = {k: v[k] for k in v if k not in ("app_version", "provenance", "format")}
    old["evaluation"] = {s: {"split": s, "total": 200, "correct": summary(r)["examples"]["ok"], "loss": r["metrics"]["loss"],
                             "pred": [x["output"] for x in r["examples"]], "grid": r["views"][0]["grid"]}
                         for s, r in v["evaluation"].items()}
    f.write_text(json.dumps(old), "utf-8")
    before = f.read_bytes()
    again = make()
    assert weights(again, "v1", "capa1.bias")[0, 0] == 1.0
    assert again.get(M).json()["versions"][1]["evaluation"] == {
        s: {k: x for k, x in r.items() if k != "measured_with"} for s, r in v["evaluation"].items()}
    assert f.read_bytes() == before


def test_operations_alone_can_be_evaluated_and_are_checked(api):
    assert run(api, [op("capa1.bias", [0, 8], None, "set", 0.0)])["status"] == "done"
    for bad in (op("capa1.bias", [0, 9], None, "set", 0.0), op("capa1.bias", [0, 8], None, "add", 1e39)):
        r = api.post(f"{M}/evaluate", json={"base": "original", "ops": [bad], "changes": []})
        assert r.status_code == 422, r.text
    assert api.post(f"{M}/evaluate", json={"base": "original", "changes": []}).status_code == 400


def test_diff_counts_the_final_result_not_the_sum(api):
    body = {"base": "original", "against": "original", "changes": [change("capa2.bias", [0], 5.0)],
            "ops": [op("capa1.weight", [0, 4], [0, 2], "set", 0.0), op("capa1.weight", [2, 6], [0, 1], "set", 1.0),
                    op("capa1.bias", [0, 8], None, "mul", 1.0)]}
    r = api.post(f"{M}/diff", json=body)
    assert r.status_code == 200, r.text
    params = r.json()["params"]
    assert set(params) == {"capa1.weight", "capa2.bias"}  # Multiplying by 1 changes nothing.
    w = params["capa1.weight"]
    assert w["count"] == 10 and sum(map(sum, w["zones"])) == 10
    assert len(w["zones"]) == 8 and len(w["zones"][0]) == 2 and w["zones"][4] == [1, 0]
    assert params["capa2.bias"]["zones"][0] == [1]


def test_diff_between_versions(api):
    save(api, run(api, [op("capa3.bias", [0, 1], None, "set", 3.0)]))
    body = {"base": "v1", "against": "original", "ops": [], "changes": []}
    assert api.post(f"{M}/diff", json=body).json()["params"]["capa3.bias"]["count"] == 1
    body = {"base": "original", "against": "v1", "ops": [op("capa3.bias", [0, 1], None, "set", 3.0)], "changes": []}
    assert api.post(f"{M}/diff", json=body).json()["params"] == {}


def test_another_family_takes_operations(make, tmp_path, monkeypatch):
    monkeypatch.setitem(adapters.FAMILIES, FORMAT, TinyAE)
    (tmp_path / "models").mkdir()
    torch.save(blob(), tmp_path / "models/tiny.pt")
    c, url = make(), "/api/models/tiny"
    save(c, run(c, [op("enc.linear.weight", [0, 2], [0, 4], "set", 0.0)], url=url), url)
    assert not weights(make(), "v1", "enc.linear.weight", url).any()


def answer(*statements):
    return {"summary": "s", "edits": [{"statement": s, "reason": "why"} for s in statements]}


def ask(c, **kw):
    return c.post(f"{M}/preview", json={"provider": "claude", "model": "m", "base": "original", "goal": "g", **kw})


def send(c, **kw):
    return wait(c, c.post(f"/api/previews/{ask(c, **kw).json()['id']}/send"))


def prompt(c, **kw):
    return ask(c, **kw).json()["request"]["messages"][0]["content"]


def test_the_request_carries_compact_weights_and_the_statement_examples(api):
    request = ask(api).json()["request"]
    text = request["messages"][0]["content"]
    assert "capa1.weight (8 x 2), scale 1e-" in text and "capa3.bias (1), scale 1e-" in text
    assert "weight[i, j] connects input j to neuron i" in text
    for example in ("capa2.weight[6:9, :] = 0", "capa2.weight[:, 3] *= 0.5", "capa2.bias[0:3] = [0.5, 2, -1]",
                    "capa1.weight[0, 1] += 0.25"):
        assert example in request["system"]
    assert request["output_config"]["format"]["schema"]["required"] == ["summary", "edits"]
    test = api.get(M).json()["view"]["boundary"]["points"]["test"]["x"]
    assert not any(f"({x:.3f}, {y:.3f}," in text for x, y in test)


def test_a_reply_with_statements_becomes_operations_and_changes(api, fake):
    fake.reply = answer("capa1.weight[0:2, :] *= 0.5", "capa1.bias[1] = 2")
    j = send(api)
    assert j["status"] == "done", j
    [o], [c] = j["result"]["ops"], j["result"]["changes"]
    assert (o["param"], o["rows"], o["cols"], o["op"], o["value"], o["author"], o["reason"]) == (
        "capa1.weight", [0, 2], [0, 2], "mul", 0.5, "llm", "why")
    assert (c["param"], c["index"], c["after"], c["author"]) == ("capa1.bias", [1], 2.0, "llm") and "before" in c


def test_an_invalid_statement_rejects_the_proposal_and_reaches_the_next_round(api, fake):
    fake.reply = answer("capa1.bias[1] = 2", "capa1.weight[99, :] = 0")
    spec = {"criteria": [{"metric": "accuracy", "target": 100}], "limits": {"rounds": 2}}
    r = ask(api, auto=spec)
    started = api.post(f"/api/previews/{r.json()['id']}/start").json()
    for _ in range(3000):
        run_ = api.get(f"/api/runs/{started['id']}").json()
        if run_["status"] != "running":
            break
    assert "Sentència 2" in run_["rounds"][0]["error"]
    assert "Statement 2" in json.loads(fake.requests[-1].content)["messages"][0]["content"]


def test_a_patch_written_another_way_is_repeated(api, fake):
    first = run(api, [op("capa1.weight", [0, 1], [0, 2], "set", 0.0)])
    fake.reply = answer("capa1.weight[0, 0] = 0", "capa1.weight[0, 1] = 0")
    j = send(api, history=[first["result"]["evaluation"]])
    assert j["status"] == "failed" and "ja s'han provat" in j["error"]


def test_the_next_round_states_the_operations_and_keeps_what_was_done_by_hand(api, fake):
    hand = op("capa1.weight", [0, 1], [0, 2], "set", 1.0)
    e = run(api, [op("capa1.weight", [1, 3], [0, 2], "mul", 0.5, "llm"), hand])
    text = prompt(api, evaluation=e["result"]["evaluation"])
    assert "capa1.weight[1:3, :] *= 0.5" in text and "capa1.weight[0, :] = 1 (made by hand)" in text
    fake.reply = answer("capa1.weight[0, 0] = 7")
    j = send(api, evaluation=e["result"]["evaluation"])
    assert j["status"] == "failed" and "fets a mà o descartats" in j["error"]


def test_an_automatic_run_saves_its_operations(api, fake):
    fake.reply = answer("capa1.weight[:, 0] *= 1.5")
    spec = {"criteria": [{"metric": "accuracy", "target": 100}], "limits": {"rounds": 1}}
    r = ask(api, auto=spec)
    started = api.post(f"/api/previews/{r.json()['id']}/start").json()
    for _ in range(3000):
        got = api.get(f"/api/runs/{started['id']}").json()
        if got["status"] != "running":
            break
    [entry] = got["rounds"]
    assert entry["error"] is None and entry["ops"][0]["op"] == "mul" and entry["proposal"]["results"][0]["ops"]
    v = api.post(f"{M}/versions", json={"evaluation": entry["evaluation"]}).json()
    assert v["format"] == 5 and v["evaluation"]["val"] == entry["val"]


def test_a_request_larger_than_the_context_is_rejected_with_both_figures(api):
    r = ask(api, context=100)
    assert r.status_code == 422 and "100" in r.json()["error"] and "tokens" in r.json()["error"]
    assert ask(api, context=100, auto={"criteria": [{"metric": "accuracy", "target": 100}],
                                       "limits": {"rounds": 1}}).status_code == 422


def test_the_models_of_claude_say_their_context(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "clau-de-prova")
    answer_ = lambda r: httpx.Response(200, json={"data": [{"id": "m", "max_input_tokens": 1000000}, {"id": "n", "max_input_tokens": None}]})
    llm = LLM(DEFAULTS, httpx.MockTransport(answer_))
    assert [m["context"] for m in llm.status(llm.get("claude"))["models"]] == [1000000, None]
