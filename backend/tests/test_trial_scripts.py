"""The scripts of the trial with a real LLM, run here on a small network and a fake API."""
import json
import random
import sys
from pathlib import Path

import httpx
import pytest
import torch

from test_rounds import FakeLLM

from weightspace import rounds
from weightspace.adapters import load_model
from weightspace.llm import DEFAULTS, LLM
from weightspace.store import drain

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import broken_models  # noqa: E402
import llm_trial  # noqa: E402

SIZES = [2, 16, 16, 16, 1]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    out = tmp_path_factory.mktemp("trial")
    broken_models.build(out, sizes=SIZES, rows=4)
    return out


def answers(out):
    return json.loads((out / "answers.json").read_text("utf-8"))


def correct(net, state, split, part=None):
    kw = {"part": part} if part else {}
    return drain(net.evaluate(state, split, **kw))["correct"]


def test_each_fault_costs_points_and_the_file_does_not_say_which(made):
    found = answers(made)
    assert sorted(m["fault"] for m in found["models"].values()) == ["bias", "scale", "sign"]
    notes = set()
    for name, m in found["models"].items():
        net = load_model(made / "models" / f"{name}.pt")
        notes.add(net.note)
        assert net.sizes == SIZES and net.origin is None
        for split in ("val", "test"):
            assert found["healthy"][split] - correct(net, net.state, split) >= 20
        assert m["zone"]["param"] in net.state
    assert len(notes) == 1, "the note is the same for all of them"


def test_the_zone_is_what_was_changed(made):
    healthy = load_model(made / "healthy.pt").state
    for name, m in answers(made)["models"].items():
        state = load_model(made / "models" / f"{name}.pt").state
        changed = {k: (state[k] != healthy[k]) for k in state}
        assert [k for k, d in changed.items() if d.any()] == [m["zone"]["param"]]
        mask = llm_trial.zone_mask(state, m["zone"])
        assert torch.equal(mask, changed[m["zone"]["param"]])


def test_zone_hits_count_what_fell_inside(made):
    name, m = next(iter(answers(made)["models"].items()))
    base = load_model(made / "models" / f"{name}.pt").state
    healthy = load_model(made / "healthy.pt").state
    assert llm_trial.zone_hits(base, healthy, m["zone"]) == {"changed": int(llm_trial.zone_mask(base, m["zone"]).sum()),
                                                             "precision": 1.0, "recall": 1.0}
    assert llm_trial.zone_hits(base, base, m["zone"]) == {"changed": 0, "precision": None, "recall": 0.0}


def test_the_random_control_has_the_same_size_and_layer(made):
    name = next(iter(answers(made)["models"]))
    base = load_model(made / "models" / f"{name}.pt").state
    new = {k: v.clone() for k, v in base.items()}
    new["capa2.weight"][0, :5] += 1.5
    control = llm_trial.random_control(base, new, seed=3)
    assert (control["capa2.weight"] != base["capa2.weight"]).sum() == 5
    assert torch.allclose((control["capa2.weight"] - base["capa2.weight"]).sum(), torch.tensor(7.5), atol=1e-4)
    assert all(torch.equal(control[k], base[k]) for k in base if k != "capa2.weight")
    assert not torch.equal(control["capa2.weight"], new["capa2.weight"])


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "clau-de-prova")
    f = FakeLLM()
    f.replies = [lambda n: {"action": "propose", "tool": "", "args": "{}", "summary": "s",
                            "edits": [{"statement": "capa4.bias[0] += 0.5", "reason": "r"}]}]
    return f


def client(fake):
    return LLM(DEFAULTS, httpx.MockTransport(fake))


def test_both_arms_are_run_measured_and_not_repeated(made, fake, tmp_path):
    rows = llm_trial.run(made, tmp_path, client(fake), model="claude-sonnet-5-6", attempts=2, max_usd=50,
                         only=["broken-1"])
    assert [(r["arm"], r["attempt"]) for r in rows] == [("full", 1), ("tools", 1), ("full", 2), ("tools", 2)]
    for r in rows:
        assert r["error"] is None and r["cost"] > 0 and r["tokens"]["input"] == 1000
        assert set(r["correct"]) == {"test", "confirm"} == set(r["control"])
        assert r["zone"]["changed"] == 1 and "recovered" in r
    full, tools = fake.sent[0], fake.sent[1]
    assert "Current weights, as integers" in full["messages"][0]["content"] and "cache_control" not in full
    assert "queries and" in tools["system"]
    sent = len(fake.sent)
    assert llm_trial.run(made, tmp_path, client(fake), model="claude-sonnet-5-6", attempts=2, max_usd=50,
                         only=["broken-1"]) == rows
    assert len(fake.sent) == sent, "what is done is not paid for again"
    assert "full" in llm_trial.table(rows) and list((tmp_path / "proposals").glob("*.json"))


def test_the_total_cost_is_capped(made, fake, tmp_path):
    fake.usage = {"input_tokens": 1_000_000, "output_tokens": 0}  # 2 dollars a request.
    rows = llm_trial.run(made, tmp_path, client(fake), model="claude-sonnet-5-6", attempts=3, max_usd=2.5)  # Too little is left for a fair second run.
    assert len(fake.sent) == 1 and len(rows) == 1


def test_what_an_interrupted_reply_may_have_cost_counts(made, fake, tmp_path):
    fake.replies = ["tallada"]
    with pytest.raises(SystemExit):
        llm_trial.run(made, tmp_path, client(fake), model="claude-sonnet-5-6", attempts=1, max_usd=50, only=["broken-1"])
    assert llm_trial.spent(tmp_path) > 0.5  # 64,000 output tokens at 10 dollars per million.


def test_a_round_that_the_api_cut_short_is_run_again(made, fake, tmp_path, monkeypatch):
    monkeypatch.setattr(rounds, "PAUSE", 0)
    propose = fake.replies[0]
    look = {"action": "look", "tool": "stats", "args": '{"target": "capa1.weight"}', "summary": "", "edits": []}
    fake.replies = [propose, look, 429, 429, propose]
    go = lambda: llm_trial.run(made, tmp_path, client(fake), model="claude-sonnet-5-6", attempts=1, max_usd=50,
                               only=["broken-1"])
    with pytest.raises(SystemExit):
        go()
    paid = llm_trial.spent(tmp_path)
    rows = go()
    assert [(r["arm"], r["error"]) for r in rows] == [("full", None), ("tools", None)]
    assert llm_trial.spent(tmp_path) > paid > rows[0]["cost"], "what the cut round cost still counts"


def test_the_estimate_sends_nothing(made, fake, tmp_path):
    rows = llm_trial.estimate(made, client(fake), model="claude-sonnet-5-6")
    assert not fake.sent
    assert {(r["name"], r["arm"]) for r in rows} == {(f"broken-{i}", a) for i in (1, 2, 3) for a in ("full", "tools")}
    assert all(r["chars"] > 0 and r["input_usd"] > 0 for r in rows)


def test_a_fault_too_small_to_hurt_grows(made):
    state = load_model(made / "healthy.pt").state
    sizes = [z["rows"][1] - z["rows"][0] for _, z, _ in broken_models.candidates("scale", state, 4, random.Random(1))]
    assert sizes == sorted(sizes) and set(sizes) == {4, 8, 12, 16}


def test_haiku_is_capped_at_its_price_for_long_prompts(made, fake):
    """Above 100,000 tokens it costs five times more, and the app's table only has the low price."""
    low = llm_trial.estimate(made, client(fake), model="claude-haiku-5-5")[0]
    assert low["input_usd"] == pytest.approx(low["chars"] / 2 * 0.5 / 1e6)
    assert llm_trial.price("claude-haiku-5-5") == {"input": 0.5, "output": 2.5}
    assert llm_trial.price("claude-sonnet-5-6") == {"input": 2, "output": 10}


def test_another_model_or_effort_is_another_trial(made, fake, tmp_path):
    go = lambda model, effort=None: llm_trial.run(made, tmp_path, client(fake), model=model, attempts=1, max_usd=50,
                                                  only=["broken-1"], effort=effort)
    go("claude-haiku-5-5", "low")
    go("claude-haiku-5-5")
    rows = go("claude-sonnet-5-6")
    assert len(fake.sent) == 6 and len(rows) == 6
    assert "| claude-haiku-5-5 low |" in llm_trial.table(rows) and "| claude-sonnet-5-6 |" in llm_trial.table(rows)
