"""Versions that can be deleted without breaking the others, and deleting the log, versions and matrices by hand."""
import json
import os

import pytest
import torch

from test_drafts import held, make_again, nothing_remembered  # noqa: F401
from test_matrices import matrix
from test_ops import change, op, run as evaluate, save, weights
from test_protocols import fake, matrices as proposal, put  # noqa: F401
from test_rounds import M, api, ask, auto, finish, go, outcome  # noqa: F401
from weightspace import matrices, storage


@pytest.fixture(autouse=True)
def nothing_is_new(monkeypatch):
    monkeypatch.setattr(storage, "LEASE", -1)


def version(c, i, base="original", ops=()):
    return save(c, evaluate(c, list(ops), [change("capa1.bias", [i], 2.0 + i)], base=base))["id"]


def stored(c, kind):
    return {x["id"]: x for x in c.get(f"/api/storage/{kind}").json()}


def delete(c, kind, *ids, dry=False):
    r = c.post(f"/api/storage/{kind}/delete", json={"ids": list(ids), "dry": dry})
    assert r.status_code == 200, r.text
    return r.json()


def files(tmp_path):
    return sorted(p.name for p in (tmp_path / "versions/mlp-2d").glob("v*.json"))


def old(tmp_path, *names):
    """As versions were saved before the trace, in the format of then."""
    for n in names:
        f = tmp_path / f"versions/mlp-2d/{n}.json"
        v = json.loads(f.read_text("utf-8"))
        v.pop("trace", None)
        v["format"] = 3 if any(o["op"] == "matrix" for o in v.get("ops", [])) else 2
        f.write_text(json.dumps(v), "utf-8")


@pytest.mark.parametrize("before", [False, True])
def test_a_child_stays_the_same_without_its_parents(api, make_again, tmp_path, before):
    ref = api.app.state.drafts.put(torch.ones(8, 2))
    version(api, 0, ops=[matrix("capa1.weight", torch.ones(8, 2), ref)])
    version(api, 1, "v1", [op("capa1.weight", [0, 2], [0, 2], "mul", 3.0)])
    version(api, 2, "v2")
    if before:
        old(tmp_path, "v2", "v3")
        api = make_again()
    want = {p: weights(api, "v3", p) for p in ("capa1.weight", "capa1.bias")}
    plan = delete(api, "versions", "mlp-2d/v1", "mlp-2d/v2", dry=True)
    assert plan["count"] == 2 and plan["children"] == ["Versió 3"] and plan["kept_bytes"] > 0 and files(tmp_path) == ["v1.json", "v2.json", "v3.json"]
    assert delete(api, "versions", "mlp-2d/v1", "mlp-2d/v2")["failed"] == []
    assert files(tmp_path) == ["v3.json"]
    for c in (api, make_again()):
        matrices._recent.clear()
        assert all(torch.equal(weights(c, "v3", p), w) for p, w in want.items())
        v = c.get(M).json()["versions"][-1]
        assert [s["name"] for s in v["trace"]] == ["Versió 1", "Versió 2"] and v["format"] == (4 if before else 5)
        assert stored(c, "versions")["mlp-2d/v3"]["parent"] == {"name": "Versió 2", "deleted": True}
    assert delete(api, "versions", "mlp-2d/v3")["children"] == []
    assert not list((tmp_path / "versions/mlp-2d/matrices").glob("*.pt"))


def test_a_first_version_has_no_trace(api):
    v = save(api, evaluate(api, [], [change("capa1.bias", [0], 2.0)]))
    assert "trace" not in v and v["format"] == 5


def test_a_deleted_number_is_never_used_again(api, make_again):
    version(api, 0)
    version(api, 1)
    delete(api, "versions", "mlp-2d/v2")
    assert version(api, 1) == "v3"
    delete(api, "versions", "mlp-2d/v1", "mlp-2d/v3")
    assert version(make_again(), 1) == "v4"


def test_the_original_and_what_is_in_use_cannot_be_deleted(api, fake, tmp_path):
    version(api, 0)
    held(api, "p", ["base:mlp-2d/v1"])
    assert stored(api, "versions")["mlp-2d/v1"]["locked"] == "draft"
    assert delete(api, "versions", "mlp-2d/v1", "mlp-2d/original", "mlp-2d/v9", "none/v1", "../x")["count"] == 0
    held(api, "p", [], 2)
    assert delete(api, "versions", "mlp-2d/v1")["count"] == 1 and not files(tmp_path)


def test_a_child_that_would_change_stops_everything(api, make_again, tmp_path, monkeypatch):
    version(api, 0)
    version(api, 1, "v1")
    old(tmp_path, "v2")
    c = make_again()
    c.get(M)
    from weightspace.store import Workspace
    real, calls = Workspace._rebuild, []

    def different(self, steps):
        calls.append(1)
        out = real(self, steps)
        return {k: v + (len(calls) % 2) for k, v in out.items()}

    monkeypatch.setattr(Workspace, "_rebuild", different)
    r = c.post("/api/storage/versions/delete", json={"ids": ["mlp-2d/v1"]})
    assert r.status_code == 409 and "No s'ha esborrat res" in r.json()["error"] and files(tmp_path) == ["v1.json", "v2.json"]


def test_a_file_in_use_leaves_a_list_that_works(api, tmp_path, monkeypatch):
    version(api, 0)
    version(api, 1, "v1")
    real = matrices.Path.unlink

    def used(self, **kw):
        if self.name == "v1.json":
            raise PermissionError
        real(self, **kw)

    monkeypatch.setattr(matrices.Path, "unlink", used)
    assert api.post("/api/storage/versions/delete", json={"ids": ["mlp-2d/v1", "mlp-2d/v2"]}).status_code == 409
    assert [v["id"] for v in api.get(M).json()["versions"]] == ["original", "v1"] and weights(api, "v1", "capa1.bias")[0] == 2


def test_the_matrix_of_a_deleted_version_goes_back_to_the_draft_that_uses_it(api, tmp_path):
    ref = api.app.state.drafts.put(torch.ones(8, 2))
    version(api, 0, ops=[matrix("capa1.weight", torch.ones(8, 2), ref)])
    held(api, "p", [ref])
    delete(api, "versions", "mlp-2d/v1")
    matrices._recent.clear()
    assert matrices.load(ref).eq(1).all() and (tmp_path / f"drafts/matrices/{ref}.pt").exists()


# The log

def asked(c, fake, n=3):
    fake.replies = [{"summary": "s", "edits": [{"statement": "capa3.bias[0] = 2", "reason": ""}]}]
    out = []
    for i in range(n):
        r = outcome(c, ask(c, goal=f"goal {i}"))["result"]
        out.append(r["id"])
        f = c.app.state.drafts.folder.parent.parent / f"proposals/{r['id']}.json"
        os.utime(f, (1000 + i, 1000 + i))
    return out


def test_the_log_tells_who_uses_each_entry(api, fake, tmp_path):
    a, b, c = asked(api, fake)
    e = evaluate(api, [], [change("capa3.bias", [0], 2.0, "llm")])
    api.post(f"{M}/versions", json={"evaluation": e["result"]["evaluation"], "proposals": [a]})
    held(api, "p", [f"log:{b}"])
    (tmp_path / "proposals" / f"{'0' * 32}.json").write_text("{broken")
    found = stored(api, "log")
    assert found[a]["used"] == ["Versió 1"] and found[a]["goal"] == "goal 0" and found[a]["locked"] is None
    assert found[b]["locked"] == "draft" and found[c]["used"] == [] and found["0" * 32]["error"]
    assert delete(api, "log", a, b, "0" * 32, "../../settings", dry=True)["count"] == 2
    assert delete(api, "log", a, b, "0" * 32, "../../settings")["count"] == 2 and set(stored(api, "log")) == {b, c}
    assert api.get(M).json()["versions"][1]["provenance"][0]["goal"] == "goal 0"  # The version has its own copy.


def test_the_log_limit_is_off_until_it_is_asked_for(api, fake, tmp_path):
    a, b, c = asked(api, fake)
    held(api, "p", [f"log:{a}"])
    assert api.get("/api/settings").json()["log_limit_gb"] is None and len(stored(api, "log")) == 3
    from weightspace.storage import Log
    log = Log(tmp_path / "proposals", lambda x: "draft" if x["id"] == a else None, __import__("threading").Lock())
    log.prune(stored(api, "log")[c]["bytes"] * 2.5)
    assert set(stored(api, "log")) == {a, c}
    assert api.put("/api/settings", json={"log_limit_gb": 0.001}).json()["log_limit_gb"] == 0.001


def test_new_entries_wait_for_the_page(api, fake, monkeypatch):
    monkeypatch.setattr(storage, "LEASE", 60)
    fake.replies = [{"summary": "s", "edits": [{"statement": "capa3.bias[0] = 2", "reason": ""}]}]
    i = outcome(api, ask(api))["result"]["id"]
    assert stored(api, "log")[i]["locked"] == "new" and delete(api, "log", i)["count"] == 0


def test_an_old_architecture_proposal_is_listed_and_can_be_deleted(api, tmp_path):
    f = tmp_path / "proposals" / f"{'a' * 32}.json"
    f.parent.mkdir()
    f.write_text(json.dumps({"model_name": "mlp-2d", "provider": "p", "model": "m", "goal": "g", "mode": "architecture", "sent": "t",
                             "reply": "r", "created": "2026-12-20T10:00:00+0100", "results": [{"layers": [], "params": 3}]}), "utf-8")
    x = stored(api, "log")["a" * 32]
    assert x["mode"] == "architecture" and x["model"] == "mlp-2d" and x["goal"] == "g" and not x["error"] and x["locked"] is None
    assert delete(api, "log", "a" * 32)["count"] == 1 and not stored(api, "log") and not f.exists()


# Matrices

def test_matrices_say_where_they_are_from_and_go_one_by_one(api, make_again, fake, tmp_path):
    put(tmp_path)
    fake.replies = [lambda n: proposal(("capa1.weight", [[n, n]] * 8))]
    refs = [outcome(api, ask(api, protocol="mine"))["result"]["ops"][0]["ref"] for _ in range(3)]
    held(api, "p", [refs[0]])
    api.app.state.drafts.leases.clear()
    for c in (api, make_again()):
        x = stored(c, "matrices")
        assert (x[refs[1]]["model"], x[refs[1]]["param"], x[refs[1]]["shape"]) == ("mlp-2d", "capa1.weight", [8, 2])
        assert x[refs[0]]["locked"] == "draft" and x[refs[1]]["locked"] is None
    assert delete(api, "matrices", refs[0], refs[1])["count"] == 1 and set(stored(api, "matrices")) == {refs[0], refs[2]}
    assert not (tmp_path / f"drafts/matrices/{refs[1]}.json").exists()


def test_the_best_of_an_iteration_that_ended_can_go_by_hand(api, fake, tmp_path):
    put(tmp_path)
    fake.replies = [lambda n: proposal(("capa1.weight", [[n, n]] * 8))]
    finish(api, go(api, auto(api, protocol="mine", limits={"rounds": 2})))
    assert api.post("/api/drafts/free").json()["drafts"]["count"] >= 1
    x = stored(api, "matrices")
    assert all(v["last_run"] and not v["locked"] for v in x.values())
    assert delete(api, "matrices", *x)["count"] == len(x) and not stored(api, "matrices")


def test_only_the_application_can_delete(api):
    assert api.post("/api/storage/log/delete", json={"ids": []}, headers={"Origin": "https://example.com"}).status_code == 403
    assert api.get("/api/storage/other").status_code == 422


# Found in the review

def test_what_a_failed_attempt_left_goes_the_next_time(api, tmp_path, monkeypatch):
    refs = [api.app.state.drafts.put(torch.full((8, 2), float(i))) for i in (1, 2)]
    for i, ref in enumerate(refs):
        version(api, i, ops=[matrix("capa1.weight", torch.ones(8, 2), ref)])
    real = matrices.Path.unlink
    monkeypatch.setattr(matrices.time, "sleep", lambda s: None)

    def used(names):
        def unlink(self, **kw):
            if self.name in names:
                raise PermissionError
            real(self, **kw)
        monkeypatch.setattr(matrices.Path, "unlink", unlink)

    here = lambda: {p.stem for p in (tmp_path / "versions/mlp-2d/matrices").glob("*.pt")}
    used({"v1.json", f"{refs[1]}.pt"})
    assert api.post("/api/storage/versions/delete", json={"ids": ["mlp-2d/v1", "mlp-2d/v2"]}).status_code == 409
    assert files(tmp_path) == ["v1.json"] and here() == set(refs)
    used({})
    delete(api, "versions", "mlp-2d/v1")
    assert not here()


def test_nothing_starts_on_a_deleted_version(api, fake):
    version(api, 0)
    for r in (auto(api, base="v1"), ask(api, base="v1")):
        assert r.status_code == 200
        fake.pending = [*getattr(fake, "pending", []), r.json()["id"]]
    delete(api, "versions", "mlp-2d/v1")
    a, b = fake.pending
    assert api.post(f"/api/previews/{a}/start").status_code == 404 and api.post(f"/api/previews/{b}/send").status_code == 404
    assert not fake.sent


def test_a_version_with_a_request_on_its_way_is_locked(api, fake):
    import threading
    version(api, 0)
    go_on, seen = threading.Event(), threading.Event()

    def slow(n):
        seen.set()
        go_on.wait(10)
        return {"summary": "s", "edits": [{"statement": "capa3.bias[0] = 2", "reason": ""}]}

    fake.replies = [slow]
    r = api.post(f"/api/previews/{ask(api, base='v1').json()['id']}/send").json()
    assert seen.wait(10) and stored(api, "versions")["mlp-2d/v1"]["locked"] == "running" and delete(api, "versions", "mlp-2d/v1")["count"] == 0
    go_on.set()
    while (j := api.get(f"/api/jobs/{r['id']}").json())["status"] == "running":
        pass
    assert j["status"] == "done" and stored(api, "versions")["mlp-2d/v1"]["locked"] == "draft"  # Until the page says so.


def test_the_figure_counts_the_trace_that_the_children_get(api, make_again, tmp_path):
    version(api, 0)
    for i in range(1, 5):
        version(api, i, "v1")
    old(tmp_path, "v2", "v3", "v4", "v5")
    api = make_again()
    size = lambda: sum(p.stat().st_size for p in (tmp_path / "versions/mlp-2d").glob("v*.json"))
    before, plan = size(), delete(api, "versions", "mlp-2d/v1", dry=True)
    done = delete(api, "versions", "mlp-2d/v1")
    assert plan["bytes"] == done["bytes"] == before - size()


def test_a_missing_file_stops_the_deletion_of_what_depends_on_it(api, make_again, tmp_path):
    for i in range(4):
        version(api, i, f"v{i}" if i else "original")
    want = weights(api, "v4", "capa1.bias")
    old(tmp_path, "v2", "v3", "v4")
    gone = tmp_path / "versions/mlp-2d/v2.json"
    text = gone.read_text("utf-8")
    gone.unlink()
    c = make_again()
    r = c.post("/api/storage/versions/delete", json={"ids": ["mlp-2d/v3"]})
    assert r.status_code == 409 and "Versió 4" in r.json()["error"]
    gone.write_text(text, "utf-8")
    assert torch.equal(weights(make_again(), "v4", "capa1.bias"), want)


def test_an_odd_file_does_not_hide_the_rest(api, tmp_path):
    version(api, 0)
    for name, text in (("v9", "[]"), ("v8", '{"id": "v8"}'), ("v7", '{"id": "v7", "name": 3, "parent": [], "created": 1, "changes": 2, "ops": 5}')):
        (tmp_path / f"versions/mlp-2d/{name}.json").write_text(text)
    assert "mlp-2d/v1" in stored(api, "versions") and stored(api, "log") == {}


def test_with_damaged_notes_everything_is_locked_for_a_day(api, make_again, fake, tmp_path):
    [i] = asked(api, fake, 1)
    version(api, 0)
    held(api, "p", [f"log:{i}"])
    (tmp_path / "drafts/held.json").write_text("{broken")
    c = make_again()
    assert stored(c, "log")[i]["locked"] == "draft" and stored(c, "versions")["mlp-2d/v1"]["locked"] == "draft"


def test_the_last_number_must_be_readable(api, make_again, monkeypatch):
    version(api, 0)
    version(api, 1)
    delete(api, "versions", "mlp-2d/v2")
    c = make_again()
    j = evaluate(c, [], [change("capa1.bias", [3], 2.0)])
    real = matrices.Path.read_text

    def used(self, *a, **kw):
        if self.name == "last.json":
            raise PermissionError
        return real(self, *a, **kw)

    with monkeypatch.context() as m:
        m.setattr(matrices.Path, "read_text", used)
        assert c.post(f"{M}/versions", json={"evaluation": j["result"]["evaluation"]}).status_code == 409
    assert save(c, j)["id"] == "v3"
