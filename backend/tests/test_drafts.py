"""Where the proposed matrices wait, what is deleted to free space and what never is."""
import json
import os
import time

import pytest
import torch

from test_matrices import matrix
from test_ops import run as evaluate, save, weights
from test_protocols import WHOLE, fake, matrices as proposal, put  # noqa: F401
from test_rounds import M, api, ask, auto, finish, go, outcome  # noqa: F401
from weightspace import matrices
from weightspace.matrices import Drafts
from weightspace.problem import Problem

SIZE = 4 * 1000


@pytest.fixture(autouse=True)
def nothing_remembered():
    """The short memory of what was read would hide what the disk no longer has."""
    matrices._recent.clear()


def filled(tmp_path, n=4, **kw):
    d = Drafts(tmp_path / "d", **kw)
    refs = [d.put(torch.full((1000,), float(i))) for i in range(n)]
    for i, ref in enumerate(refs):
        os.utime(d.folder / f"{ref}.pt", (1000 + i, 1000 + i)) if not d.memory else None
    matrices._recent.clear()
    return d, refs


def here(d):
    return {p.stem for p in d.folder.glob("*.pt")} | set(d.kept)


def test_the_oldest_go_first_and_only_as_many_as_needed(tmp_path):
    d, refs = filled(tmp_path)
    one = d.usage()["bytes"] / 4
    d.limit = one * 2.5
    assert d.prune()["count"] == 2 and here(d) == set(refs[2:])
    assert d.prune() == {"count": 0, "bytes": 0}
    with pytest.raises(Problem):
        matrices.load(refs[0])


def test_using_one_makes_it_recent(tmp_path):
    d, refs = filled(tmp_path)
    matrices.load(refs[0])
    d.prune(limit=d.usage()["bytes"] / 4 * 1.5)
    assert here(d) == {refs[0]}


def test_what_is_held_or_in_use_or_new_is_never_deleted(tmp_path):
    d, refs = filled(tmp_path, busy=lambda: {matrices.digest(torch.full((1000,), 1.0))})
    d.hold("page", [refs[0]])
    assert d.usage()["free_count"] == 2
    d.prune([refs[2]], limit=0)
    assert here(d) == set(refs[:3])
    again = Drafts(tmp_path / "d")  # After a restart, what the page has is still known.
    again.prune(limit=0)
    assert here(again) == {refs[0]}
    again.held["page"]["time"] -= matrices.HELD + 1
    again.prune(limit=0)
    assert not here(again)


def test_a_page_that_lets_go_frees_its_own_and_no_other(tmp_path):
    d, refs = filled(tmp_path)
    d.hold("a", refs[:2])
    d.hold("b", refs[1:3])
    d.hold("a", [])
    d.prune(limit=0)
    assert here(d) == set(refs[1:3])


@pytest.mark.parametrize("text", ["", "[]", '{"a": 1}', '{"a": {"refs": 3, "time": "x"}}'])
def test_damaged_notes_do_not_stop_the_application(tmp_path, text):
    (tmp_path / "d").mkdir()
    (tmp_path / "d/held.json").write_text(text)
    assert Drafts(tmp_path / "d").held == {}


def test_memory_writes_nothing_and_changing_to_disk_loses_nothing(tmp_path):
    d = Drafts(tmp_path / "d")
    d.configure(True, None)
    refs = [d.put(torch.full((1000,), float(i))) for i in range(12)]  # More than the short memory has.
    assert not d.folder.exists() and d.usage()["memory"] == 12 * SIZE
    matrices._recent.clear()
    assert matrices.load(refs[0])[0] == 0
    d.configure(True, 3 * SIZE)
    assert d.usage()["count"] == 3 and refs[0] in d.kept
    d.configure(False, None)
    assert not d.kept and len(list(d.folder.glob("*.pt"))) == 3


def test_a_file_that_cannot_be_deleted_is_left_for_later(tmp_path, monkeypatch):
    d, refs = filled(tmp_path, 2)
    real = matrices.Path.unlink

    def busy(self, **kw):
        if self.stem == refs[0]:
            raise PermissionError
        real(self, **kw)

    monkeypatch.setattr(matrices.Path, "unlink", busy)
    assert d.prune(limit=0)["count"] == 1 and here(d) == {refs[0]}


def test_a_full_disk_is_explained(tmp_path, monkeypatch):
    def full(*a):
        raise RuntimeError("write failed")

    monkeypatch.setattr(matrices.torch, "save", full)
    with pytest.raises(Problem) as e:
        Drafts(tmp_path / "d").put(torch.ones(2))
    assert "espai" in e.value.ca


# Through the application

def test_settings_are_kept_and_checked(api, make_again, tmp_path):
    s = api.get("/api/settings").json()
    assert (s["matrices"], s["limit_gb"], s["drafts"]["count"], s["saved"]) == ("disk", 2, 0, 0) and s["path"].startswith(str(tmp_path))
    assert api.put("/api/settings", json={"matrices": "memory", "limit_gb": None}).json()["limit_gb"] is None
    again = make_again()
    assert again.get("/api/settings").json()["matrices"] == "memory"
    for bad in ({"matrices": "cloud"}, {"limit_gb": 0}, {"limit_gb": -1}, {"limit_gb": "x"}):
        assert api.put("/api/settings", json=bad).status_code == 422
    assert api.put("/api/settings", json={}, headers={"Origin": "https://example.com"}).status_code == 403
    (tmp_path / "settings.json").write_text("{broken")
    assert make_again().get("/api/settings").json()["matrices"] == "disk"


@pytest.fixture
def make_again(tmp_path):
    from fastapi.testclient import TestClient

    from weightspace.app import create_app
    return lambda: TestClient(create_app(tmp_path), headers={"Accept-Language": "ca"})


@pytest.mark.parametrize("where", ["disk", "memory"])
def test_a_saved_version_keeps_its_matrix_when_everything_else_goes(api, make_again, fake, tmp_path, where):
    api.put("/api/settings", json={"matrices": where, "limit_gb": 2})
    put(tmp_path)
    fake.replies = [proposal(("capa1.weight", WHOLE))]
    o = outcome(api, ask(api, protocol="mine"))["result"]["ops"][0]
    files = list((tmp_path / "drafts").rglob("*.pt"))
    assert len(files) == (where == "disk") and not (tmp_path / "versions/mlp-2d/matrices").exists()
    save(api, evaluate(api, [o]))
    assert (tmp_path / f"versions/mlp-2d/matrices/{o['ref']}.pt").exists() and not list((tmp_path / "drafts").rglob("*.pt"))
    s = api.post("/api/drafts/free").json()
    assert s["drafts"]["count"] == 0 and s["saved"] > 0 and s["log"] > 0
    matrices._recent.clear()
    assert weights(make_again(), "v1", "capa1.weight").tolist() == WHOLE


def test_freeing_respects_the_page_and_says_what_went(api, fake, tmp_path):
    put(tmp_path)
    fake.replies = [lambda n: proposal(("capa1.weight", [[n, n]] * 8))]
    refs = [outcome(api, ask(api, protocol="mine"))["result"]["ops"][0]["ref"] for _ in range(3)]
    assert len(set(refs)) == 3
    api.put("/api/drafts/held", json={"holder": "p", "refs": [refs[0]]})
    s = api.post("/api/drafts/free").json()
    assert s["freed"]["count"] == 2 and s["drafts"]["count"] == 1 and s["drafts"]["free_count"] == 0
    matrices._recent.clear()
    r = api.post(f"{M}/evaluate", json={"base": "original", "changes": [], "ops": [matrix("capa1.weight", torch.ones(8, 2), refs[1])]})
    assert r.status_code == 409 and "torna a demanar" in r.json()["error"]


def test_an_iteration_over_the_limit_ends_with_its_best_one(api, fake, tmp_path):
    api.put("/api/settings", json={"matrices": "disk", "limit_gb": 0.001})
    api.app.state.drafts.limit = 1  # Less than one matrix.
    put(tmp_path)
    start = weights(api, "original", "capa1.weight")
    fake.replies = [lambda n: proposal(("capa1.weight", (start * (1 + (n if n > 1 else 0.01) / 10)).tolist()))]
    run = finish(api, go(api, auto(api, protocol="mine", limits={"rounds": 5})))
    assert [r["error"] for r in run["rounds"]] == [None] * 5
    best = next(r for r in run["rounds"] if r["n"] == run["best"]) if run["best"] else None
    matrices._recent.clear()
    api.post("/api/drafts/free")
    left = {p.stem for p in (tmp_path / "drafts").rglob("*.pt")}
    assert len(left) <= 2 and (not best or best["ops"][0]["ref"] in left)


def test_the_time_of_what_is_held_is_renewed(tmp_path):
    d, refs = filled(tmp_path, 1)
    d.hold("p", refs)
    before = d.held["p"]["time"]
    time.sleep(0.02)
    d.hold("p", refs)
    assert json.loads(d.notes.read_text())["p"]["time"] > before
