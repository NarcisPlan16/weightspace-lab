import hashlib
import json
from pathlib import Path
import re

import httpx
import pytest

from test_app import sse
from test_architecture import T
from weightspace.activations import NAMED
from weightspace.adapters import train_example
from weightspace.arch_rounds import arch_brief
from weightspace.architecture import Size
from weightspace.context import Context
from weightspace.library import Library
from weightspace.llm import DEFAULTS, LLM, Reply, architecture_task
from weightspace.template import SCHEMA
from weightspace.store import Problem, Workspace, drain
from weightspace.training import Recipe

QUICK = Recipe(seeds=2, steps=60)


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    d = tmp_path_factory.mktemp("w")
    train_example(d / "m.pt")
    return Workspace(d / "m.pt", d / "v")


@pytest.fixture(scope="module")
def ref(w):
    return drain(w.adapter.train(w.adapter.layers, QUICK))


@pytest.fixture(scope="module")
def other(w):
    return drain(w.adapter.train(T(3), QUICK))


@pytest.mark.parametrize("p", DEFAULTS)
def test_the_weights_request_is_unchanged(p, w):
    asked = Library(Path("nowhere")).load("default").request(Context(w, "original", "g", max_statements=64))
    body = LLM(DEFAULTS).body(p, "m", asked.text, task=asked.task(False))
    system = body.get("system") or body["messages"][0]["content"]
    # The text that was sent before protocols. If the default one changes on purpose, this digest changes too.
    assert hashlib.sha256(system.encode()).hexdigest() == "bcc4ceb16c5f31774b7218016164e49b9940d0c41e6e527ba63dbb45a1cf86b7"
    assert json.dumps(SCHEMA) in json.dumps(body)


@pytest.mark.parametrize("p", DEFAULTS)
def test_the_architecture_request_states_the_limits(p):
    body = LLM(DEFAULTS).body(p, "m", "hola", task=architecture_task(Size(layers=3, units=17, params=None), 2))
    text = json.dumps(body, ensure_ascii=False)
    assert "3 hidden layers" in text and "17 units" in text and "1,000,000 parameters" in text and "2 edits" in text
    assert all(n in text for n in NAMED) and "softplus" in text and "min" in text and '"units"' in text
    assert "param" not in json.dumps(architecture_task(Size(), None).schema) and "edits" not in architecture_task(Size(), None).system


def test_improve_explains_the_architecture_and_errors(w, ref):
    text = arch_brief(w, "improve", ref, "Objectiu meu")
    assert "2-8-8-1 (tanh, tanh)" in text and "105 parameters" in text and "Objectiu meu" in text
    median = ref["runs"][ref["median"]]
    assert f"{median['train_loss']:.4g}" in text and f"{median['loss']:.4g}" in text
    x, y = w.adapter.data["val"]
    wrong = [i for i, p in enumerate(ref["val"]["pred"]) if p != int(y[i])]
    assert wrong and f"({x[wrong[0]][0]:.3f}, {x[wrong[0]][1]:.3f}, {int(y[wrong[0]])})" in text


def test_new_without_base_hides_the_current_one(w, ref):
    text = arch_brief(w, "new", ref, "g", base_known=False)
    assert "2-8-8-1" not in text and "tanh" not in text and "105" not in re.findall(r"(\d+) parameters", text)
    assert f"{ref['low']}" in text and "to beat" in text


def test_new_with_base_shows_it_as_reference(w, ref):
    text = arch_brief(w, "new", ref, "g", base_known=True)
    assert "2-8-8-1 (tanh, tanh)" in text and "move as far from it" in text


def test_rounds_explain_what_was_tried(w, ref, other):
    text = arch_brief(w, "new", ref, "g", best=other, last=other, history=[other], error=Problem("too big", "massa gran"), judge=lambda t: "criteri X")
    assert "2-3-1 (tanh)" in text and "Last attempt" in text and "too big" in text and "criteri X" in text
    assert "Fixed" in text and "Broken" in text


@pytest.mark.parametrize("objective,known", [("improve", True), ("new", True), ("new", False)])
def test_no_weights_test_or_training_points(w, ref, other, objective, known):
    text = arch_brief(w, objective, ref, "g", base_known=known, best=other, last=other, history=[other])
    for s in ("test", "train"):
        assert not any(f"({a:.3f}, {b:.3f}," in text for a, b in w.adapter.data[s][0].tolist())
    assert "weight" not in text and "bias" not in text


def reply(value):
    return Reply(value if isinstance(value, str) else json.dumps(value), None, None)


def test_reads_an_architecture():
    out = reply({"summary": "s", "layers": [{"units": 4, "activation": "gelu", "reason": "r" * 900}]}).architecture()
    assert out["summary"] == "s" and out["layers"][0]["units"] == 4 and len(out["layers"][0]["reason"]) == 300
    assert reply({"summary": "s", "layers": []}).architecture()["layers"] == []


@pytest.mark.parametrize("bad", ["no", [], {"layers": 3}, {"summary": "s"}, {"layers": ["x"]}])
def test_invalid_replies(bad):
    with pytest.raises(Problem):
        reply(bad).architecture()


def test_a_truncated_architecture_does_not_mention_weight_changes(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "clau-de-prova")
    llm = LLM(DEFAULTS, httpx.MockTransport(lambda r: sse("{", "max_tokens")))
    p = DEFAULTS[0]
    error = llm.ask(p, llm.body(p, "m", "hola", task=architecture_task(Size(), None))).error
    with pytest.raises(Problem) as e:
        Reply("", None, error).architecture()
    assert "max_tokens" in e.value.message and "més tokens màxims" in e.value.message
    assert "millora" not in e.value.message and "canvis per proposta" not in e.value.message
