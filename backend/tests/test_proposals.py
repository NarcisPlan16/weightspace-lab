"""The proposal log: the literal reply and every measurement made of it."""
import json

import pytest

from test_app import wait
from test_arch_api import RECIPE, arch, reference, train
from test_arch_api import ask as ask_arch
from test_arch_run import auto as auto_arch
from test_rounds import M, api, ask, auto, evaluate, fake, finish, go, manual, outcome, patch  # noqa: F401


def folder(tmp_path):
    return {f.stem: json.loads(f.read_text("utf-8")) for f in (tmp_path / "proposals").glob("*.json")}


def measure(c, proposal, *changes):
    return wait(c, c.post(f"{M}/evaluate", json={"base": "original", "changes": list(changes), "proposal": proposal}))


def keys(x):
    if isinstance(x, dict):
        return set(x).union(*map(keys, x.values()))
    return set().union(*map(keys, x)) if isinstance(x, list) else set()


def test_automatic_keeps_reply_and_result(api, fake, tmp_path):
    fake.replies = [patch(0.1)]
    run = finish(api, go(api, auto(api, limits={"rounds": 1})))
    r = folder(tmp_path)[run["rounds"][0]["proposal"]["id"]]
    assert r["reply"] == json.dumps(patch(0.1)) and r["error"] is None
    assert r["mode"] == "weights" and r["base"] == "original" and r["model_sha256"] == api.get(M).json()["sha256"]
    [result] = r["results"]
    again = evaluate(api, *[{k: c[k] for k in ("param", "index", "after", "author")} for c in result["changes"]])
    assert again["val"]["correct"] == result["correct"] and again["val"]["loss"] == result["loss"] and result["total"] == 200
    assert set(result["changes"][0]) == {"param", "index", "before", "after", "author"}


def test_an_invalid_reply_is_kept_too(api, fake, tmp_path):
    fake.replies = ["no és json"]
    run = finish(api, go(api, auto(api, limits={"rounds": 1})))
    assert outcome(api, ask(api))["status"] == "failed"
    saved = list(folder(tmp_path).values())
    assert len(saved) == 2 and run["rounds"][0]["proposal"]["error"] == run["rounds"][0]["error"]
    assert all(r["reply"] == "no és json" and "format demanat" in r["error"] and r["results"] == [] for r in saved)


def test_an_invalid_change_is_kept_too(api, fake, tmp_path):
    fake.replies = [patch(101)]
    j = outcome(api, ask(api))
    [r] = folder(tmp_path).values()
    assert j["status"] == "failed" and r["error"] == j["error"] and r["summary"] == "s"


def test_a_truncated_reply_is_kept(api, fake, tmp_path):
    fake.stop = "max_tokens"
    finish(api, go(api, auto(api, limits={"rounds": 1})))
    outcome(api, ask(api))
    saved = list(folder(tmp_path).values())
    assert len(saved) == 2
    assert all(r["reply"] == json.dumps(patch(0.0)) and "max_tokens" in r["error"] for r in saved)


def test_round_by_round_adds_the_measurement(api, fake, tmp_path):
    fake.replies = [patch(0.1)]
    p = outcome(api, ask(api))["result"]
    assert folder(tmp_path)[p["id"]]["results"] == []
    hand = manual(0.4, "capa1.bias", (1,), "manual")
    for changes in ([manual(0.1)], [manual(0.1), hand], [hand, manual(0.1)]):
        assert measure(api, p["id"], *changes)["status"] == "done"
    a, b = folder(tmp_path)[p["id"]]["results"]
    assert [c["author"] for c in a["changes"]] == ["llm"] and sorted(c["author"] for c in b["changes"]) == ["llm", "manual"]


def test_architecture_keeps_layers_and_recipe(api, fake, tmp_path):
    ref = reference(api)
    fake.replies = [arch((4, "tanh"))]
    run = finish(api, go(api, auto_arch(api, ref, limits={"rounds": 1})))
    auto_id = run["rounds"][0]["proposal"]["id"]
    r = folder(tmp_path)[auto_id]
    [result] = r["results"]
    assert r["mode"] == "architecture" and r["base"] == "original" and r["reply"] == json.dumps(arch((4, "tanh")))
    assert set(result) == {"layers", "params", "low", "high", "correct", "total", "loss", "recipe"}
    assert result["layers"] == [{"units": 4, "activation": "tanh"}] and result["params"] == 17 and result["recipe"]["seeds"] == 2
    fake.replies = [arch((5, "tanh"))]
    fake.sent.clear()
    p = wait(api, api.post(f"/api/previews/{ask_arch(api, ref).json()['id']}/send"))["result"]
    body = {"layers": p["layers"], "size": {"layers": 8, "units": 256, "params": 4000}, "recipe": RECIPE, "reference": ref["id"]}
    for _ in range(2):
        assert wait(api, api.post(f"{M}/train", json={**body, "proposal": p["id"]}))["status"] == "done"
    assert [x["params"] for x in folder(tmp_path)[p["id"]]["results"]] == [21]
    # Retraining an automatic round does not repeat its measurement.
    assert wait(api, api.post(f"{M}/train", json={**body, "layers": [{"units": 4, "activation": "tanh"}], "proposal": auto_id}))
    assert len(folder(tmp_path)[auto_id]["results"]) == 1
    assert train(api, p["layers"])["status"] == "done"


def test_a_bad_identifier_breaks_nothing(api, fake, tmp_path):
    fake.replies = [patch(0.1)]
    p = outcome(api, ask(api))["result"]
    f = tmp_path / "proposals" / f"{p['id']}.json"
    (tmp_path / "x.json").write_text(f.read_text("utf-8"), "utf-8")
    other = tmp_path / "proposals" / f"{'a' * 32}.json"
    other.write_text(json.dumps({**json.loads(f.read_text("utf-8")), "model_name": "altre"}), "utf-8")
    before = {x: x.read_bytes() for x in (f, other, tmp_path / "x.json")}
    for bad in ("../x", "b" * 32, "a" * 32):
        assert measure(api, bad, manual(0.1))["status"] == "done"
    assert {x: x.read_bytes() for x in before} == before
    assert sorted(x.name for x in (tmp_path / "proposals").iterdir()) == sorted([f.name, other.name])


def test_nothing_from_the_test_set(api, fake, tmp_path):
    fake.replies = [patch(0.1)]
    finish(api, go(api, auto(api, limits={"rounds": 1})))
    p = outcome(api, ask(api))["result"]
    measure(api, p["id"], manual(0.1))
    ref = reference(api)
    fake.replies = [json.dumps(arch((4, "tanh")))]
    finish(api, go(api, auto_arch(api, ref, limits={"rounds": 1})))
    saved = folder(tmp_path)
    assert len(saved) == 3 and all(r["results"] for r in saved.values())
    assert not keys(list(saved.values())) & {"test", "pred", "grid"}


def test_an_old_proposal_can_be_cited(api, tmp_path):
    old = {"model_name": "mlp-2d", "provider": "p", "model": "m", "effort": None, "url": "u", "goal": "g", "summary": "s",
           "sent": "t", "created": "2026-12-20T10:00:00+0100"}
    f = tmp_path / "proposals" / f"{'c' * 32}.json"
    f.parent.mkdir()
    f.write_text(json.dumps(old), "utf-8")
    e = measure(api, "c" * 32, manual(0.1))
    v = api.post(f"{M}/versions", json={"evaluation": e["result"]["evaluation"], "proposals": ["c" * 32]}).json()
    assert v["provenance"] == [old] and json.loads(f.read_text("utf-8")) == old


def test_the_api_does_not_return_the_reply(api, fake, tmp_path):
    fake.replies = [patch(0.1)]
    p = outcome(api, ask(api))["result"]
    run = finish(api, go(api, auto(api, limits={"rounds": 1})))
    assert "reply" not in p and "reply" not in run["rounds"][0]["proposal"]
    # The saved version does carry it.
    e = measure(api, p["id"], manual(0.1))
    v = api.post(f"{M}/versions", json={"evaluation": e["result"]["evaluation"], "proposals": [p["id"]]}).json()
    assert v["provenance"][0]["reply"] == json.dumps(patch(0.1))


def test_running_out_of_time_is_kept_too(api, fake, tmp_path, monkeypatch):
    from weightspace.rounds import Late, Run

    def late(self, out):
        raise Late

    monkeypatch.setattr(Run, "attempt", late)
    run = finish(api, go(api, auto(api, limits={"rounds": 1})))
    [r] = folder(tmp_path).values()
    assert run["reason"] == "time" and r["error"].startswith("S'ha acabat el temps") and r["reply"] and r["results"] == []
