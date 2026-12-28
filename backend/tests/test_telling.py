"""What an LLM is told of a network opened from a file of weights: large ones by blocks, patches metric by metric, the words of
the tools, the `describe` of an evaluation.py and the data of a protocol in Python."""
import json

import httpx
import pytest
import torch
from fastapi.testclient import TestClient

from test_end_to_end import CODE, PYTHON_CARD, build, trained  # noqa: F401
from test_golden_requests import Provider, look, propose, step
from waiting import settle
from weightspace.app import create_app
from weightspace.bench import Bench
from weightspace.blocks import outline
from weightspace.llm import DEFAULTS, LLM
from weightspace.measuring import Measurer
from weightspace.telling import LINES, layer_lines

M = "/api/models/ae"


def layer(id, outputs=4):
    return {"id": id, "name": id.rsplit(".", 1)[-1], "type": "linear", "inputs": 4, "outputs": outputs, "activation": "tanh", "source": "", "size": 20,
            "params": [{"name": f"{id}.weight", "role": "weight", "shape": [outputs, 4]}]}


def found(layers):
    return {"layers": layers, "tree": outline(layers, "series")}


def test_many_layers_are_told_by_blocks():
    lines = layer_lines(found([layer(f"blocks.{i}.{name}") for i in range(60) for name in ("a", "b")]))
    assert len(lines) < 10 and any("×60 alike" in x for x in lines) and any("blocks.0.a" in x for x in lines)
    lines = layer_lines(found([layer(f"l{i}", i + 1) for i in range(100)]))  # None alike.
    assert len(lines) == LINES + 1 and "ask with stats" in lines[-1]
    assert len(layer_lines(found([layer(f"l{i}") for i in range(10)]))) == 10  # Few are all listed.


@pytest.fixture
def fake():
    return Provider()


@pytest.fixture
def api(tmp_path, fake, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "clau-de-prova")
    return lambda: TestClient(create_app(tmp_path, LLM(DEFAULTS, httpx.MockTransport(fake))), headers={"Accept-Language": "en"})


def post(c, url, body=None):
    r = c.post(url, json=body)
    assert r.status_code == 200, r.text
    return r.json()


def done(c, started):
    j = settle(c, "job", started["id"])
    assert j["status"] == "done", j["error"]
    return j["result"]


def opened(api):
    c = api()
    done(c, post(c, f"{M}/versions/original/measure", {"splits": ["val"]}))
    return c


def send(c, fake, **more):
    fake.sent.clear()
    body = {"provider": "claude", "model": "m", "base": "original", "goal": "Lower mse", **more}
    j = done(c, post(c, f"/api/previews/{post(c, f'{M}/preview', body)['id']}/send"))
    return fake.sent, j


def text(sent):
    return "\n".join(m["content"] for m in sent[-1]["messages"])


def evaluate(c, value):
    change = {"param": "2.bias", "index": [0], "after": value, "author": "manual"}
    return done(c, post(c, f"{M}/evaluate", {"base": "original", "changes": [change]}))["evaluation"]


def test_a_patch_is_told_metric_by_metric_and_the_half_is_measured_once(tmp_path, trained, api, fake, monkeypatch):
    build(tmp_path, trained)
    c = opened(api)
    patch = evaluate(c, 1.5)
    parts, evaluate_bench = [], Bench.evaluate
    monkeypatch.setattr(Bench, "evaluate", lambda self, state, split, part=None: parts.append(part) or evaluate_bench(self, state, split, part))
    fake.replies = [propose("2.bias[1] += 0.01")]
    told = text(send(c, fake, evaluation=patch, history=[patch])[0])
    assert "(lower is better: worse by" in told and "Error up the most:\n- example" in told and "(worse by" in told
    assert parts == ["explore", "explore"]  # Of the starting weights and of the patch.
    send(c, fake, evaluation=patch)
    assert len(parts) == 2


def test_without_a_loss_there_is_no_influence_and_examples_are_not_points(tmp_path, trained, api, fake):
    build(tmp_path, trained, code=True)
    c = opened(api)
    fake.replies = [look("activations", layer="0", examples=[0]), look("top_neurons", layer="0", by="error_influence"),
                    step("propose", statements=["2.bias[1] += 0.01"])]
    sent, job = send(c, fake, tools={"queries": 3, "trials": 1})
    activations, influence = (s["result"] for s in job["steps"])
    assert "\nexample 0 " in activations and influence == "Error: `by` is \"norm\"."
    system = sent[0]["system"] if isinstance(sent[0]["system"], str) else sent[0]["system"][0]["text"]
    assert "error_influence" not in system and "single points" not in system


DUMP = """
import json

def request(ctx):
    return Request(messages=json.dumps({"task": ctx.task, "metrics": ctx.metric_info, "blocks": ctx.blocks, "examples": ctx.examples}))
"""


def test_a_python_protocol_gets_the_task_and_the_examples(tmp_path, trained, api, fake):
    build(tmp_path, trained)
    folder = tmp_path / "protocols/dump"
    folder.mkdir(parents=True)
    (folder / "protocol.md").write_text("---\nname: dump\n---\n# User\nunused\n", "utf-8")
    (folder / "protocol.py").write_text(DUMP, "utf-8")
    fake.replies = [propose("2.bias[1] += 0.01")]
    data = json.loads(text(send(opened(api), fake, protocol="dump")[0]))
    assert data["task"]["name"] == "AE" and data["metrics"][0] == {"id": "mse", "label": data["metrics"][0]["label"], "unit": "",
                                                                  "better": "min", "min": 0, "max": None}
    assert data["blocks"] is None and len(data["examples"]) == 30  # The exploration half.
    assert set(data["examples"][0]) == {"id", "x", "error"} and len(data["examples"][0]["x"]) == 6


def test_the_best_round_of_a_metric_where_lower_is_better(tmp_path, trained, api, fake):
    build(tmp_path, trained)
    c = opened(api)
    fake.replies = [propose("2.bias[0] += 0.5"), propose("2.bias[0] += 3"), propose("2.bias[0] += 0.01")]
    auto = {"criteria": [{"metric": "mse", "target": 0}], "limits": {"rounds": 3, "stalled": None}}
    started = post(c, f"/api/previews/{post(c, f'{M}/preview', {'provider': 'claude', 'model': 'm', 'base': 'original', 'goal': '', 'auto': auto})['id']}/start")
    run = settle(c, "run", started["id"])
    values = [r["scores"][0]["value"] for r in run["rounds"]]
    assert run["best"] == 1 + values.index(min(values)) and "≤ 0" in str(fake.sent[0])


def test_what_describe_says_is_limited(tmp_path):
    (tmp_path / "evaluation.py").write_text('METRICS = [Metric("a")]\ndef evaluate(net, data, ctx): return {"a": 1}\n'
                                            'def describe(data, result, ctx): return "x" * 30000\n', "utf-8")
    told = Measurer({}, tmp_path, None).narrate(None, {"metrics": {"a": 1}}, None)
    assert len(told) <= 20_000 and told.endswith("(cut)")
