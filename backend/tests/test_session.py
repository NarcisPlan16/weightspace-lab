"""Rounds in which the LLM queries and tries before proposing, with a fake API."""
import json
import time

import pytest

from test_rounds import FakeLLM, M, api, ask, auto, reply  # noqa: F401  (fixtures)

from weightspace.adapters import MLP2D

TOOLS = {"queries": 3, "trials": 2}


@pytest.fixture
def fake():
    return FakeLLM()


def step(action, tool="", args=None, *statements):
    return {"action": action, "tool": tool, "args": json.dumps(args or {}), "summary": "s",
            "edits": [{"statement": s, "reason": "r"} for s in statements]}


LOOK = step("look", "stats", {"target": "capa1.weight"})
TRY = step("try", "", None, "capa3.bias[0] = 2")
PROPOSE = step("propose", "", None, "capa3.bias[0] = 3")


def wait(c, job):
    while job["status"] == "running":
        time.sleep(0.01)
        job = c.get(f"/api/jobs/{job['id']}").json()
    return job


def send(c, **kw):
    r = ask(c, tools=TOOLS, **kw)
    assert r.status_code == 200, r.text
    return wait(c, c.post(f"/api/previews/{r.json()['id']}/send").json())


def test_queries_trials_and_proposal(api, fake, tmp_path):
    fake.replies = [LOOK, TRY, PROPOSE]
    preview = ask(api, tools=TOOLS).json()["request"]
    assert preview["cache_control"] == {"type": "ephemeral"} and "3 queries and 2 trials" in preview["system"]
    assert not fake.sent, "nothing leaves before it is authorised"
    job = send(api)
    assert job["status"] == "done", job
    assert [len(b["messages"]) for b in fake.sent] == [1, 3, 5]
    assert "percentiles" in fake.sent[1]["messages"][-1]["content"]
    assert "Weights changed: 1" in fake.sent[2]["messages"][-1]["content"]
    assert [s["tool"] for s in job["data"]["steps"]] == ["stats", "try"]
    assert job["result"]["changes"][0]["after"] == 3 and job["result"]["steps"][1]["left"] == {"queries": 2, "trials": 1}
    saved = json.loads(next((tmp_path / "proposals").glob("*.json")).read_text("utf-8"))
    assert len(saved["steps"]) == 2 and saved["steps"][0]["reply"] and saved["tools"]["queries"] == 3


def test_an_empty_budget_forces_a_proposal(api, fake):
    fake.replies = [LOOK]  # It never stops looking.
    job = send(api)
    assert len(fake.sent) == 6  # 3 queries, 2 refusals of the fourth one, and the forced one.
    assert "no trials left" not in json.dumps(job["data"]) and "no queries left" in job["data"]["steps"][-1]["result"]
    assert "Reply with action" in fake.sent[-1]["messages"][-1]["content"]
    assert job["status"] == "failed"  # It never proposed.


def test_bad_replies_and_queries_count(api, fake):
    fake.replies = ["not json", step("look", "nope"), step("look", "stats", None), PROPOSE]
    job = send(api)
    assert job["status"] == "done", job
    assert [s["left"]["queries"] for s in job["data"]["steps"]] == [2, 1, 0]
    assert all(s["result"].startswith("Error") for s in job["data"]["steps"])


def test_the_confirmation_half_never_leaves(api, fake, tmp_path, monkeypatch):
    load = MLP2D.load

    def marked(path):
        a = load(path)
        x, _ = a.data["val"]
        x[a.part_ids("confirm")] = 1.234  # Recognisable.
        return a

    monkeypatch.setattr(MLP2D, "load", classmethod(lambda cls, p: marked(p)))
    every = step("try", "", None, "capa3.weight[:, :] = 0")
    fake.replies = [every, step("look", "activations", {"layer": "capa1", "points": [0, 1]}), PROPOSE, every, PROPOSE]
    assert send(api)["status"] == "done"
    run = auto(api, tools=TOOLS, limits={"rounds": 2}).json()
    view = api.post(f"/api/previews/{run['id']}/start").json()
    while view["status"] == "running":
        time.sleep(0.02)
        view = api.get(f"/api/runs/{view['id']}").json()
    assert len(view["rounds"]) == 2
    sent = json.dumps(fake.sent)
    assert "1.234" not in sent and "out of 100" in sent and "out of 200" not in sent
    assert [view["rounds"][0]["parts"][p]["examples"]["total"] for p in ("confirm", "explore")] == [100, 100]


def test_automatic_run_judges_on_confirmation_and_tells_exploration(api, fake):
    fake.replies = [TRY, PROPOSE]
    run = auto(api, tools=TOOLS, limits={"rounds": 1}).json()
    view = api.post(f"/api/previews/{run['id']}/start").json()
    while view["status"] == "running":
        time.sleep(0.02)
        view = api.get(f"/api/runs/{view['id']}").json()
    entry = view["rounds"][0]
    confirm = entry["parts"]["confirm"]
    assert entry["scores"][0]["value"] == confirm["metrics"]["accuracy"] == pytest.approx(confirm["examples"]["ok"])
    assert view["tools"]["trials"] == 2
    result = entry["proposal"]["results"][0]
    assert result["confirm"]["examples"]["total"] == 100 and entry["proposal"]["steps"][0]["tool"] == "try"


def test_large_networks_send_figures_instead_of_weights(api, fake):
    text = ask(api, tools={**TOOLS, "threshold": 10}).json()["request"]["messages"][0]["content"]
    assert "too many to send them all" in text and "Current weights" not in text and "Most influential" in text


def test_evaluation_and_model_give_the_new_figures(api):
    assert api.get(M).json()["weight_tokens"] > 100
    j = wait(api, api.post(f"{M}/evaluate", json={"base": "original", "changes": [
        {"param": "capa3.bias", "index": [0], "after": 1, "author": "manual"}]}).json())
    assert j["result"]["parts"]["explore"]["examples"]["total"] == 100


def test_cached_input_is_billed_at_its_price(api, fake):
    fake.replies = [LOOK, PROPOSE]
    fake.usage = {"input_tokens": 0, "cache_creation_input_tokens": 1000, "cache_read_input_tokens": 1000, "output_tokens": 0}
    run = auto(api, tools=TOOLS, limits={"rounds": 1}, auto={"price": {"input": 1000, "output": 0}}).json()
    view = api.post(f"/api/previews/{run['id']}/start").json()
    while view["status"] == "running":
        time.sleep(0.02)
        view = api.get(f"/api/runs/{view['id']}").json()
    assert view["tokens"]["input"] == 4000
    assert view["cost"] == pytest.approx(2 * (1000 * 1.25 + 1000 * 0.1) / 1000)  # "m" has the usual read rate.


def test_evaluated_patches_reach_the_llm_as_exploration_only(api, fake):
    """By hand: the current patch and the history were evaluated on all of validation."""
    done = []
    for value in (1, 2):
        job = wait(api, api.post(f"{M}/evaluate", json={"base": "original", "changes": [
            {"param": "capa3.bias", "index": [0], "after": value, "author": "manual"}]}).json())
        done.append(job["result"]["evaluation"])
    r = ask(api, tools=TOOLS, evaluation=done[1], history=done[:1])
    assert r.status_code == 200, r.text
    text = r.json()["request"]["messages"][0]["content"]
    assert "out of 100" in text and "out of 200" not in text and "/200" not in text
