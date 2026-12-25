import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from test_app import sse

from weightspace import rounds
from weightspace.app import create_app
from weightspace.llm import DEFAULTS, LLM, price_of

M = "/api/models/mlp-2d"
BIAS = {"param": "capa3.bias", "index": [0], "reason": "r"}


def patch(value, **kw):
    return {"summary": "s", "changes": [{**BIAS, "value": value, **kw}]}


class FakeLLM:
    """Answers each request with the next reply; the last one repeats."""

    def __init__(self):
        self.replies, self.sent, self.delay = [patch(0.0)], [], 0
        self.usage = {"input_tokens": 1000, "output_tokens": 100}
        self.stop = "end_turn"

    def __call__(self, r: httpx.Request) -> httpx.Response:
        if r.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "claude-opus-5-6"}, {"id": "m"}]})
        self.sent.append(json.loads(r.content))
        time.sleep(self.delay)
        reply = self.replies[min(len(self.sent), len(self.replies)) - 1]
        if callable(reply):  # A different reply on each request.
            reply = reply(len(self.sent))
        if reply == "tallada":
            return sse(json.dumps(patch(0.0)), usage=self.usage, cut=True)
        if isinstance(reply, int):
            return httpx.Response(reply, json={"error": {"message": "ai"}})
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return sse(text, self.stop, self.usage)

    def text(self, i=-1):
        return self.sent[i]["messages"][0]["content"]


@pytest.fixture
def fake():
    return FakeLLM()


@pytest.fixture
def api(tmp_path, fake, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "clau-de-prova")
    c = TestClient(create_app(tmp_path, LLM(DEFAULTS, httpx.MockTransport(fake))))
    c.post("/api/models/example")
    return c


def evaluate(c, *changes):
    j = c.post(f"{M}/evaluate", json={"base": "original", "changes": list(changes)}).json()
    while j["status"] == "running":
        time.sleep(0.01)
        j = c.get(f"/api/jobs/{j['id']}").json()
    return j["result"]


def ask(c, **kw):
    return c.post(f"{M}/preview", json={"provider": "claude", "model": "m", "base": "original", "goal": "g", **kw})


def auto(c, target=100, **kw):
    limits = {"rounds": 10, **kw.pop("limits", {})}
    criteria = [{"metric": "accuracy", "target": target}, *kw.pop("also", [])]
    return ask(c, goal=kw.pop("goal", ""), auto={"criteria": criteria, "limits": limits, **kw.pop("auto", {})}, **kw)


def go(c, r):
    assert r.status_code == 200, r.text
    s = c.post(f"/api/previews/{r.json()['id']}/start")
    assert s.status_code == 200, s.text
    return s.json()


def finish(c, run):
    for _ in range(1000):
        run = c.get(f"/api/runs/{run['id']}").json()
        if run["status"] != "running":
            return run
        time.sleep(0.01)
    raise AssertionError("no acaba")


def manual(value, param="capa3.bias", index=(0,), author="llm"):
    return {"param": param, "index": list(index), "after": value, "author": author}


def values(c):
    """Finds a bias that improves the original and one that makes it worse."""
    base = c.get(M).json()["versions"][0]["evaluation"]["val"]["correct"]
    scored = {v / 20: evaluate(c, manual(v / 20))["val"]["correct"] for v in range(-40, 41)}
    best, worst = max(scored, key=scored.get), min(scored, key=scored.get)
    assert scored[worst] < base < scored[best]
    return best, worst, scored, base


# Manual rounds

def test_the_second_round_explains_the_effect(api):
    good, bad, scored, base = values(api)
    e = evaluate(api, manual(bad), manual(0.3, "capa1.bias", (1,), "manual"))
    first = evaluate(api, manual(good))
    text = ask(api, evaluation=e["evaluation"], history=[first["evaluation"], "caducada"],
               excluded=[manual(0.9, "capa2.bias", (4,))]).json()["request"]["messages"][0]["content"]
    m = api.get(M).json()
    y, xs, old = m["points"]["val"]["y"], m["points"]["val"]["x"], m["versions"][0]["evaluation"]["val"]["pred"]
    broken = [i for i, p in enumerate(e["val"]["pred"]) if p != y[i] and old[i] == y[i]]
    assert broken and f"Broken ({len(broken)})" in text and f"{e['val']['correct']} correct out of 200" in text
    x = xs[broken[0]]
    assert f"({x[0]:.3f}, {x[1]:.3f}, {y[broken[0]]})" in text.split("Broken (")[1]
    assert "capa1.bias[1]" in text and "made by hand" in text and "capa2.bias[4]" in text
    assert f"{scored[good]} correct" in text


def test_no_round_shows_the_test_set(api):
    e = evaluate(api, manual(2.0))
    text = ask(api, evaluation=e["evaluation"]).json()["request"]["messages"][0]["content"]
    test = api.get(M).json()["points"]["test"]["x"]
    assert not any(f"({a:.3f}, {b:.3f}," in text for a, b in test)


def test_expired_evaluation_or_another_base(api):
    assert ask(api, evaluation="x").status_code == 409
    e = evaluate(api, manual(0.1))
    v = api.post(f"{M}/versions", json={"evaluation": e["evaluation"]}).json()
    e = evaluate(api, manual(0.2))
    assert ask(api, base=v["id"], evaluation=e["evaluation"]).status_code == 409


def test_weights_are_sent_without_noise(api):
    text = ask(api).json()["request"]["messages"][0]["content"]
    assert "00000" not in text and "99999" not in text


def test_the_request_speaks_of_a_patch(api):
    e = evaluate(api, manual(0.1))
    r = json.dumps(ask(api, evaluation=e["evaluation"]).json()["request"], ensure_ascii=False).lower()
    assert "patch" in r and "millora" not in r


# Automatic iteration

def test_reaches_the_target_and_stops(api, fake):
    good, bad, scored, base = values(api)
    fake.replies = [patch(bad), patch(good), patch(bad)]
    r = auto(api, target=scored[good] / 2, goal="Indicació meva")
    run = finish(api, go(api, r))
    assert run["reason"] == "target" and len(run["rounds"]) == 2 and run["best"] == 2
    assert fake.sent[0] == r.json()["request"]
    assert "Indicació meva" in fake.text(1) and "Broken" in fake.text(1)
    last = run["rounds"][-1]
    assert last["scores"] == [{"id": "accuracy", "value": scored[good] / 2, "ok": True}] and last["proposal"]["sent"] == fake.text(1)
    v = api.post(f"{M}/versions", json={"evaluation": last["evaluation"],
                                        "proposals": [x["proposal"]["id"] for x in run["rounds"]]}).json()
    assert len(v["provenance"]) == 2 and "test" in v["evaluation"]


def test_starts_from_the_best_and_explains_the_last_attempt(api, fake):
    good, bad, scored, _ = values(api)
    fake.replies = [patch(good), patch(bad)]
    run = finish(api, go(api, auto(api, limits={"rounds": 3})))
    assert run["reason"] == "rounds" and run["best"] == 1 and len(run["rounds"]) == 3
    best, last = fake.text(2).split("Last attempt")
    assert f"{scored[good]} correct" in best and f"{scored[bad]} correct" in last


def test_without_improvement_stops_only_if_asked(api, fake):
    _, bad, _, _ = values(api)
    fake.replies = [lambda n: patch(bad + n / 1000)]
    run = finish(api, go(api, auto(api, limits={"rounds": 60})))
    assert run["reason"] == "rounds" and len(run["rounds"]) == 60 and run["best"] is None
    run = finish(api, go(api, auto(api, limits={"stalled": 3})))
    assert run["reason"] == "stalled" and len(run["rounds"]) == 3


def test_a_limit_on_rounds_time_or_cost_is_required(api, fake):
    r = auto(api, limits={"rounds": None, "stalled": 5})
    assert r.status_code == 422 and "límit" in r.json()["error"]
    fake.delay, fake.replies = 0.05, [lambda n: patch(n / 1000)]
    assert finish(api, go(api, auto(api, limits={"rounds": None, "seconds": 0.5})))["reason"] == "time"


def test_the_best_round_does_not_expire_in_a_long_run(api, fake):
    good, bad, *_ = values(api)
    fake.replies = [patch(good), lambda n: patch(bad + n / 1000)]
    run = finish(api, go(api, auto(api, limits={"rounds": 120})))
    assert run["best"] == 1 and len(run["rounds"]) == 120
    r = api.post(f"{M}/versions", json={"evaluation": run["rounds"][0]["evaluation"]})
    assert r.status_code == 200, r.text


# Changes already tried

def outcome(c, r):
    j = c.post(f"/api/previews/{r.json()['id']}/send").json()
    while j["status"] == "running":
        time.sleep(0.01)
        j = c.get(f"/api/jobs/{j['id']}").json()
    return j


def test_the_history_states_the_changes(api):
    e = evaluate(api, manual(0.25))
    assert "changes: capa3.bias[0] = 0.25" in ask(api, history=[e["evaluation"]]).json()["request"]["messages"][0]["content"]


def test_a_repeated_patch_is_invalid(api, fake):
    fake.replies = [patch(0.1), patch(0.10001), patch(0.2)]
    run = finish(api, go(api, auto(api, limits={"rounds": 3})))
    assert [bool(r["error"]) for r in run["rounds"]] == [False, True, False]
    assert "ja s'han provat" in run["rounds"][1]["error"] and "have already been tried" in fake.text(2)


def test_changing_nothing_is_invalid(api, fake):
    old = api.get(f"{M}/versions/original/params/capa3.bias").json()["values"][0][0]
    # The LLM sees the weights with 4 decimals: returning them like that changes nothing either.
    fake.replies = [patch(round(old, 4))]
    run = finish(api, go(api, auto(api, limits={"rounds": 1})))
    assert "no canvia cap pes" in run["rounds"][0]["error"]


def test_round_by_round_rejects_too(api, fake):
    e = evaluate(api, manual(0.1))
    fake.replies = [patch(0.1)]
    j = outcome(api, ask(api, evaluation=e["evaluation"]))
    assert j["status"] == "failed" and "ja s'han provat" in j["error"] and "No s'ha afegit res" in j["error"]


def test_automatic_knows_the_earlier_rounds(api, fake):
    e = evaluate(api, manual(0.1))
    fake.replies = [patch(0.1)]
    run = finish(api, go(api, auto(api, history=[e["evaluation"]], limits={"rounds": 1})))
    assert "ja s'han provat" in run["rounds"][0]["error"] and "changes: capa3.bias[0] = 0.1" in fake.text(0)


def test_repeated_with_hand_made_changes(api, fake):
    mine = {"param": "capa1.bias", "index": [1], "value": 0.3, "reason": "r"}
    e = evaluate(api, manual(0.4, author="manual"), manual(0.3, "capa1.bias", (1,)))
    fake.replies = [{"summary": "s", "changes": [mine, {**BIAS, "value": 0.9}]}]
    run = finish(api, go(api, auto(api, evaluation=e["evaluation"], limits={"rounds": 1})))
    assert "ja s'han provat" in run["rounds"][0]["error"]
    assert "ja s'han provat" in outcome(api, ask(api, evaluation=e["evaluation"]))["error"]


def test_the_history_cuts_long_lists(api):
    e = evaluate(api, *[manual(0.1, "capa2.weight", (i // 8, i % 8)) for i in range(15)])
    text = ask(api, history=[e["evaluation"]]).json()["request"]["messages"][0]["content"]
    line = next(x for x in text.splitlines() if "changes: " in x)
    assert line.count("capa2.weight") == 12 and line.endswith("and 3 more")


# Criteria

def by_id(run):
    return {c["id"]: c for c in run["criteria"]}


def test_measures_each_criterion(api, fake):
    good, bad, *_ = values(api)
    fake.replies = [patch(bad)]
    also = [{"metric": "recall0", "target": 100}, {"metric": "recall1", "target": 100}, {"metric": "loss", "target": 0.001},
            {"metric": "broken", "target": 0}]
    run = finish(api, go(api, auto(api, also=also, limits={"rounds": 1})))
    m = api.get(M).json()
    y, old = m["points"]["val"]["y"], m["versions"][0]["evaluation"]["val"]["pred"]
    e = run["rounds"][0]
    pred, got = e["val"]["pred"], {s["id"]: s["value"] for s in e["scores"]}
    for k in (0, 1):
        side = [p == k for p, t in zip(pred, y) if t == k]
        assert got[f"recall{k}"] == pytest.approx(100 * sum(side) / len(side))
    assert got["broken"] == sum(p != t and o == t for p, o, t in zip(pred, old, y)) > 0
    assert got["loss"] == e["val"]["loss"] > 0
    text = fake.text(0)
    assert "Broken points ≤ 0 points" in text and "Loss (cross-entropy) ≤ 0.001" in text and "not met" in text


def test_does_not_stop_until_all_are_met(api, fake):
    good, bad, scored, base = values(api)
    n = evaluate(api, manual(good))["val"]
    fake.replies = [patch(good)]
    ok = finish(api, go(api, auto(api, target=scored[good] / 2, also=[{"metric": "loss", "target": n["loss"]}], limits={"rounds": 2})))
    assert ok["reason"] == "target" and all(c["ok"] for c in ok["criteria"])
    no = finish(api, go(api, auto(api, target=scored[good] / 2, also=[{"metric": "loss", "target": 0.0001}], limits={"rounds": 2})))
    assert no["reason"] == "rounds" and by_id(no)["accuracy"]["ok"] and not by_id(no)["loss"]["ok"]


def test_conditions_come_before_the_main_metric(api, fake):
    good, bad, scored, base = values(api)
    # The good patch breaks some point: with the condition of breaking none, it cannot beat the starting point.
    fake.replies = [patch(good)]
    run = finish(api, go(api, auto(api, also=[{"metric": "broken", "target": 0}], limits={"rounds": 1})))
    spoils = {s["id"]: s["value"] for s in run["rounds"][0]["scores"]}["broken"]
    assert spoils > 0 and run["best"] is None
    run = finish(api, go(api, auto(api, also=[{"metric": "broken", "target": spoils}], limits={"rounds": 1})))
    assert run["best"] == 1


def test_main_metric_to_minimize(api, fake):
    good, bad, *_ = values(api)
    fake.replies = [patch(good), patch(bad)]
    run = finish(api, go(api, auto(api, auto={"criteria": [{"metric": "loss", "target": 0}]}, limits={"rounds": 2})))
    a, b = (r["val"]["loss"] for r in run["rounds"])
    assert run["criteria"][0]["value"] == min(a, b, api.get(M).json()["versions"][0]["evaluation"]["val"]["loss"])


# Reply size

@pytest.mark.parametrize("provider,default", [("claude", 64000), ("ollama", None)])
def test_max_tokens(api, provider, default):
    body = lambda **kw: ask(api, provider=provider, **kw).json()["request"]
    assert body().get("max_tokens") == default and body(max_tokens=9000)["max_tokens"] == 9000
    first = auto(api, provider=provider, max_tokens=9000).json()["request"]
    assert first["max_tokens"] == 9000


def test_changes_per_proposal(api, fake):
    many = {"summary": "s", "changes": [{"param": "capa2.weight", "index": [i, j], "value": 0.1, "reason": "r"}
                                        for i in range(8) for j in range(8)] + patch(0.0)["changes"]}
    fake.replies = [many]
    pre = ask(api, max_changes=65).json()
    assert "At most 65 changes" in pre["request"]["system"]
    j = api.post(f"/api/previews/{pre['id']}/send").json()
    while j["status"] == "running":
        time.sleep(0.01)
        j = api.get(f"/api/jobs/{j['id']}").json()
    assert j["status"] == "done" and len(j["result"]["changes"]) == 65
    run = finish(api, go(api, auto(api, limits={"rounds": 1})))
    assert "el màxim és 64" in run["rounds"][0]["error"]
    run = finish(api, go(api, auto(api, max_changes=65, limits={"rounds": 1})))
    assert run["rounds"][0]["error"] is None


def test_invalid_proposals(api, fake):
    good, _, scored, _ = values(api)
    fake.replies = ["no és json", patch(good)]
    run = finish(api, go(api, auto(api, target=scored[good] / 2)))
    assert run["reason"] == "target" and run["rounds"][0]["error"] and "was not valid" in fake.text(1)
    assert run["tokens"] == {"input": 2000, "output": 200}
    fake.sent.clear()
    fake.replies = ["no és json"]
    assert finish(api, go(api, auto(api)))["reason"] == "invalid" and len(fake.sent) == 2
    assert finish(api, go(api, auto(api, limits={"invalid": None, "rounds": 7})))["reason"] == "rounds"


def test_an_api_error_keeps_the_rounds(api, fake):
    good, *_ = values(api)
    fake.replies = [patch(good), 429]
    run = finish(api, go(api, auto(api)))
    assert run["reason"] == "error" and run["best"] == 1 and "límit de peticions" in run["message"]


def test_tolerated_api_errors(api, fake, monkeypatch):
    monkeypatch.setattr(rounds, "PAUSE", 0.01)
    fake.replies = [429, 529, patch(0.1), 500, patch(0.2)]
    run = finish(api, go(api, auto(api, limits={"rounds": 2, "errors": 3})))
    assert run["reason"] == "rounds" and len(run["rounds"]) == 2 and len(fake.sent) == 5
    fake.sent.clear()
    fake.replies = [500]
    assert finish(api, go(api, auto(api, limits={"errors": 3})))["reason"] == "error" and len(fake.sent) == 3


def test_a_rejected_key_always_stops(api, fake):
    fake.replies = [401]
    run = finish(api, go(api, auto(api, limits={"errors": None})))
    assert run["reason"] == "error" and len(fake.sent) == 1


def test_a_truncated_reply_counts_toward_the_cost_limit(api, fake, monkeypatch):
    monkeypatch.setattr(rounds, "PAUSE", 0.01)
    fake.replies = ["tallada"]
    run = finish(api, go(api, auto(api, max_tokens=10000, limits={"usd": 0.5, "errors": None},
                                   auto={"price": {"input": 4, "output": 20}})))
    # 10,000 tokens at $20/M are at most $0.20 per attempt.
    assert run["reason"] == "cost" and len(fake.sent) <= 3


def test_maximum_wait(api, fake):
    fake.delay = 0.3
    run = finish(api, go(api, auto(api, limits={"wait": 0.1})))
    assert run["reason"] == "error" and "a temps" in run["message"] and not run["rounds"]


def test_stop_during_the_pause(api, fake):
    fake.replies = [500]
    run = go(api, auto(api, limits={"errors": None}))
    time.sleep(0.3)
    assert "Es torna a provar" in api.get(f"/api/runs/{run['id']}").json()["warning"]
    assert api.post(f"/api/runs/{run['id']}/stop").json()["reason"] == "stopped" and len(fake.sent) == 1


def test_respects_hand_made_and_unticked_changes(api, fake):
    e = evaluate(api, manual(0.4, "capa1.bias", (1,), "manual"))
    fake.replies = [{"summary": "s", "changes": [
        {**BIAS, "value": 0.2}, {"param": "capa1.bias", "index": [1], "value": 9, "reason": "r"},
        {"param": "capa2.bias", "index": [4], "value": 9, "reason": "r"}]}]
    run = finish(api, go(api, auto(api, evaluation=e["evaluation"], limits={"rounds": 1},
                                   excluded=[manual(1.0, "capa2.bias", (4,))])))
    got = {(c["param"], c["index"][0]): (c["after"], c["author"]) for c in run["rounds"][0]["changes"]}
    assert got == {("capa3.bias", 0): (0.2, "llm"), ("capa1.bias", 1): (0.4, "manual")}


def test_time_limit(api, fake):
    fake.delay = 0.4
    t = time.time()
    run = finish(api, go(api, auto(api, limits={"rounds": 50, "seconds": 1})))
    assert run["reason"] == "time" and time.time() - t < 2 and 1 <= len(run["rounds"]) <= 3


def test_cost_limit(api, fake):
    _, bad, _, _ = values(api)
    fake.replies = [patch(bad), patch(bad + 0.01), patch(bad + 0.02), patch(bad + 0.03)]
    fake.usage = {"input_tokens": 5000, "output_tokens": 10000}
    price = {"input": 4, "output": 20}
    r = auto(api, limits={"rounds": 10, "usd": 0.5}, auto={"price": price})
    run = finish(api, go(api, r))
    assert run["reason"] == "cost" and run["cost"] <= 0.5 and len(run["rounds"]) == 2
    assert run["cost"] == pytest.approx(2 * (5000 * 4 + 10000 * 20) / 1e6)
    # The reply is capped so that not even the worst round exceeds the limit.
    assert fake.sent[1]["max_tokens"] < fake.sent[0]["max_tokens"]
    assert r.json()["request"] == fake.sent[0]


def test_cost_without_price_or_margin(api, fake):
    assert auto(api, limits={"usd": 1}).status_code == 422
    low = auto(api, limits={"usd": 0.01}, auto={"price": {"input": 4, "output": 20}})
    assert low.status_code == 422 and not fake.sent


def test_cost_without_reported_usage(api, fake):
    fake.usage = None
    run = finish(api, go(api, auto(api, limits={"usd": 5}, auto={"price": {"input": 4, "output": 20}})))
    assert run["reason"] == "cost" and len(run["rounds"]) == 1 and run["cost"] is None


def test_stop_and_single_run(api, fake):
    fake.delay = 0.3
    run = go(api, auto(api))
    other = auto(api)
    assert other.status_code == 409
    assert api.post(f"/api/runs/{run['id']}/stop").json()["reason"] == "stopped"
    time.sleep(0.5)
    assert len(fake.sent) == 1 and api.get(f"{M}/run").json()["id"] == run["id"]


def test_does_not_start_without_authorization(api, fake):
    one, many = ask(api).json()["id"], auto(api).json()["id"]
    assert api.post(f"/api/previews/{one}/start").status_code == 409
    assert api.post(f"/api/previews/{many}/send").status_code == 409
    assert not fake.sent
    go(api, auto(api, limits={"rounds": 1}))


@pytest.mark.parametrize("kw", [{"target": 101}, {"target": 50}, {"limits": {"rounds": 0}}, {"limits": {"errors": 0}},
                                {"auto": {"criteria": [{"metric": "res", "target": 1}]}}, {"auto": {"criteria": []}},
                                {"also": [{"metric": "accuracy", "target": 99}]}, {"also": [{"metric": "broken", "target": 1.5}]}])
def test_invalid_targets(api, kw):
    assert auto(api, **kw).status_code == 422


def test_prices():
    assert price_of("claude-opus-5-6") == {"input": 4, "output": 20}
    assert price_of("claude-haiku-5-5-20261101") == {"input": 0.1, "output": 0.5}
    assert price_of("claude-opus-5-60") is None and price_of("llama") is None
