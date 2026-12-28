"""What the LLM and a protocol in Python receive, to the character, compared with the files in `golden/`.

The application is only reached through HTTP, and a fake provider records what it is sent. A file is only written with
`UPDATE_GOLDEN=1`, and only on purpose: a difference means that what the LLM receives has changed."""
import difflib
import json
import math
import os
import re
import shutil
from pathlib import Path

import httpx
import pytest
import torch
from fastapi.testclient import TestClient

from test_app import sse
from waiting import settle

from weightspace.adapters import EXAMPLE, MLP2D
from weightspace.app import create_app
from weightspace.llm import DEFAULTS, LLM

GOLDEN = Path(__file__).parent / "golden"
SAMPLES = Path(__file__).parent / "samples" / "v0.3.0"


# Comparison. Nothing is left out: no request carries an id or a date.

def readable(x):
    """A text of several lines is written as the list of them, so that files and differences can be read."""
    if isinstance(x, str) and "\n" in x:
        return {"⏎": x.split("\n")}
    if isinstance(x, dict):
        return {k: readable(v) for k, v in x.items()}
    return [readable(v) for v in x] if isinstance(x, list) else x


DECIMAL = re.compile(r"-?\d+\.\d+(?:e[-+]?\d+)?|-?\d+e[-+]?\d+")


def same(expected, found):
    """To the character, except for the last figures of a decimal: each kind of processor rounds them in its own way."""
    if DECIMAL.sub("#", expected) != DECIMAL.sub("#", found):
        return False
    return all(math.isclose(float(a), float(b), rel_tol=1e-4, abs_tol=1e-6) for a, b in zip(DECIMAL.findall(expected), DECIMAL.findall(found)))


def check(name, value):
    path, found = GOLDEN / f"{name}.json", json.dumps(readable(value), ensure_ascii=False, indent=1) + "\n"
    if os.environ.get("UPDATE_GOLDEN") == "1":
        GOLDEN.mkdir(exist_ok=True)
        path.write_text(found, "utf-8", newline="\n")
        return
    assert path.exists(), f"{path} is missing: write it with UPDATE_GOLDEN=1"
    expected = path.read_text("utf-8")
    if not same(expected, found):
        diff = difflib.unified_diff(expected.splitlines(), found.splitlines(), f"golden/{name}.json", "now", lineterm="", n=3)
        pytest.fail(f"{name} has changed:\n" + "\n".join(diff), pytrace=False)


def conversation(sent):
    """The first request whole, and of each later step only its new messages if everything before is the same."""
    out = [sent[0]]
    for before, now in zip(sent, sent[1:]):
        n = len(before["messages"])
        same = {**now, "messages": now["messages"][:n]} == before
        out.append({"new_messages": now["messages"][n:]} if same else now)
    return out


# The provider and the application.

class Provider:
    """Answers each request with the next reply; the last one repeats."""

    def __init__(self):
        self.replies, self.sent = [propose("capa3.bias[0] += -0.5")], []

    def __call__(self, r: httpx.Request) -> httpx.Response:
        self.sent.append(json.loads(r.content))
        reply = self.replies[min(len(self.sent), len(self.replies)) - 1]
        text = reply if isinstance(reply, str) else json.dumps(reply)
        if r.url.path.endswith("/messages"):
            return sse(text)
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


def edits(statements):
    return [{"statement": s, "reason": "r"} for s in statements]


def propose(*statements):
    return {"summary": "s", "edits": edits(statements)}


def step(action, tool="", args=None, statements=()):
    """A reply of a round with queries and trials."""
    return {"action": action, "tool": tool, "args": args if isinstance(args, str) else json.dumps(args or {}),
            "summary": "s", "edits": edits(statements)}


def look(tool, **args):
    return step("look", tool, args)


def trial(*statements):
    return step("try", statements=statements)


@pytest.fixture
def fake():
    return Provider()


@pytest.fixture
def api(tmp_path, fake, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "clau-de-prova")
    c = TestClient(create_app(tmp_path, LLM(DEFAULTS, httpx.MockTransport(fake))), headers={"Accept-Language": "en"})
    c.post("/api/models/example")
    return c


def post(c, url, body=None):
    r = c.post(url, json=body)
    assert r.status_code == 200, r.text
    return r.json()


def job(c, started):
    j = settle(c, "job", started["id"])
    assert j["status"] == "done", j["error"]
    return j["result"]


def evaluate(c, changes=(), ops=(), excluded=(), base="original", model="mlp-2d"):
    body = {"base": base, "changes": list(changes), "ops": list(ops), "excluded": list(excluded)}
    return job(c, post(c, f"/api/models/{model}/evaluate", body))["evaluation"]


def prepare(c, model="mlp-2d", **kw):
    return post(c, f"/api/models/{model}/preview", {"provider": "claude", "model": "m", "base": "original", "goal": "Fewer errors", **kw})


def send(c, fake, **kw):
    """A round by hand. Returns what was sent in it."""
    fake.sent.clear()
    job(c, post(c, f"/api/previews/{prepare(c, **kw)['id']}/send"))
    return list(fake.sent)


def run(c, fake, replies, criteria, invalid, rounds=None, **kw):
    """An automatic run that goes through all the replies. `invalid` says which rounds have to be rejected."""
    fake.replies, rounds = replies, rounds or len(invalid)
    fake.sent.clear()
    auto = {"criteria": [{"metric": m, "target": t} for m, t in criteria], "limits": {"rounds": rounds, "invalid": 20}}
    started = post(c, f"/api/previews/{prepare(c, goal='Keep class 0', auto=auto, **kw)['id']}/start")
    done = settle(c, "run", started["id"])
    assert done["reason"] == "rounds" and [bool(r["error"]) for r in done["rounds"]] == invalid, done
    return list(fake.sent)


def change(param, index, after, author="llm", reason=""):
    return {"param": param, "index": index, "after": after, "author": author, "reason": reason}


def op(param, rows, cols, kind, value, author="llm"):
    return {"param": param, "rows": rows, "cols": cols, "op": kind, "value": value, "author": author}


HAND = change("capa1.bias", [1], 0.3, "manual")
DISCARDED = change("capa2.bias", [4], 0.9, reason="discarded")


def patch(c):
    """Operations by blocks, changes of the LLM and one by hand, and a discarded weight."""
    changes = [change("capa3.bias", [0], -0.5, reason="shift"), change("capa3.weight", [0, 1], -0.75), HAND]
    ops = [op("capa1.weight", [0, 2], [0, 2], "mul", 1.1), op("capa2.weight", [3, 4], [0, 3], "set", [0.5, -0.25, 1]),
           op("capa2.bias", [0, 8], None, "add", 0.05)]
    return evaluate(c, changes, ops, [DISCARDED])


def earlier(c):
    return [evaluate(c, [change("capa3.bias", [0], -3)]), evaluate(c, ops=[op("capa3.weight", [0, 1], [0, 8], "mul", 0.5)]),
            evaluate(c, [change("capa3.bias", [0], 1.0), HAND])]


# 1. The default protocol.

CRITERIA = [("accuracy", 100), ("broken", 5), ("recall1", 100)]
GOOD, BETTER, WORSE = ["capa3.bias[0] += -0.5"], ["capa3.bias[0] += -0.5", "capa3.weight[0, 1] *= -1"], ["capa3.bias[0] += -3"]


@pytest.mark.parametrize("provider", ["claude", "ollama"])
def test_first_round(api, fake, provider):
    check(f"first_round_{provider}", send(api, fake, provider=provider))


@pytest.mark.parametrize("lang", ["en", "ca"])
def test_with_an_evaluated_patch(api, fake, lang):
    api.headers["Accept-Language"] = lang
    fake.replies = [propose("capa3.bias[0] += -1")]
    check(f"patch_{lang}", send(api, fake, evaluation=patch(api), excluded=[DISCARDED]))


def test_with_history(api, fake):
    history = earlier(api)
    check("history", send(api, fake, history=history))
    check("history_and_patch", send(api, fake, history=history, evaluation=patch(api), excluded=[DISCARDED]))


def test_after_each_invalid_reply(api, fake):
    replies = ["not a proposal", propose("capa9.weight[0, 0] = 1"), propose("capa3.bias[0] = 500"),
               propose("capa1.weight[0:3, 0:2] = [1, 2]"), propose("capa3.bias[0] += 0"), propose(), propose(*GOOD)]
    check("after_invalid", run(api, fake, replies, [("accuracy", 100)], [True] * 6 + [False]))


@pytest.mark.parametrize("lang", ["en", "ca"])
def test_automatic_run(api, fake, lang):
    api.headers["Accept-Language"] = lang
    replies = [propose(*GOOD), propose(*WORSE), "not a proposal", propose(*GOOD), propose(*BETTER),
               propose("capa3.bias[0] = 500"), propose("capa2.weight[:, 0] *= 0.5")]
    check(f"run_{lang}", run(api, fake, replies, CRITERIA, [False, False, True, True, False, True, False], rounds=7))


def test_automatic_run_from_a_patch(api, fake):
    sent = run(api, fake, [propose(*WORSE), propose("capa3.bias[0] += -1")], CRITERIA, [False, False], rounds=2,
               evaluation=patch(api), excluded=[DISCARDED], history=earlier(api))
    check("run_from_patch", sent)


# 2. With queries and trials.

BUDGET = {"queries": 60, "trials": 20}

# Every tool, and every error that speaks of layers or parameters.
CALLS = [
    look("read", param="capa1.weight"), look("read", param="capa3.bias"), look("read", param="capa2.weight", rows=[1, 4], cols=[2, 5]),
    look("read", param="capa1.bias", rows=[2, 6]),
    look("stats", target="capa1.weight"), look("stats", target="capa2.bias"), look("stats", target="capa1"), look("stats", target="capa3"),
    look("top_neurons", layer="capa1", by="error_influence"), look("top_neurons", layer="capa2", by="error_influence", n=3),
    look("top_neurons", layer="capa1", by="norm"), look("top_neurons", layer="capa3", by="norm", n=1),
    look("activations", layer="capa1", points=[0, 1, 99]), look("activations", layer="capa2", points=[7]),
    look("activations", layer="capa3", points=[5, 6]),
    trial("capa3.bias[0] += -0.5", "capa1.weight[0:2, :] *= 1.2"), trial("capa1.bias[1] = 5", "capa2.bias[4] = 5"),
    trial("capa3.bias[0] += -30"), trial("capa2.weight[:, 3] = [1, 2, 3, 4, 5, 6, 7, 8]"),
    look("nothing"), look("read"), look("read", param="capa1.weight", extra=1), look("read", param="capa9.weight"),
    look("read", param="capa1.bias", cols=[0, 1]), look("read", param="capa1.weight", rows=[0, 99]),
    look("stats"), look("stats", target="capa9"),
    look("top_neurons", layer="capa9", by="norm"), look("top_neurons", layer="capa1", by="size"),
    look("top_neurons", layer="capa1", by="norm", n=21), look("top_neurons", layer="capa3", by="error_influence"),
    look("activations", layer="capa9", points=[0]), look("activations", layer="capa1", points=[100]),
    trial(), trial("capa9.weight[0, 0] = 1"), trial("capa1.weight[0] = 1"), trial("capa1.weight[0, 9] = 1"),
    trial("capa1.weight[0:2, 0:2] = [1, 2, 3, 4]"), trial("capa1.weight[0, :] = [1, 2, 3]"), trial("capa3.bias[0] *= 1e9"),
    trial("capa3.bias[0] += 0", "capa3.bias = 1"),
    step("look", "stats", "[1]"), step("look", "stats", "{"), step("wait"), "not json",
]


def test_every_tool_answer(api, fake):
    fake.replies = [*CALLS, step("propose", statements=["capa3.bias[0] += -1"])]
    sent = send(api, fake, tools={"queries": 80, "trials": 40}, evaluation=patch(api), excluded=[DISCARDED])
    assert len(sent) == len(CALLS) + 1
    check("tools", conversation(sent))


def test_the_budget_runs_out(api, fake):
    fake.replies = [trial(*GOOD), trial(*WORSE), look("stats", target="capa1"), step("propose", statements=GOOD)]
    check("tools_budget", conversation(send(api, fake, tools={"queries": 2, "trials": 1})))


@pytest.mark.parametrize("lang", ["en", "ca"])
def test_opening_with_tools(api, fake, lang):
    api.headers["Accept-Language"] = lang
    fake.replies = [step("propose", statements=["capa3.bias[0] += -1"])]
    check(f"tools_opening_{lang}", send(api, fake, tools=BUDGET))
    if lang == "en":
        check("tools_opening_patch", send(api, fake, tools=BUDGET, history=earlier(api), evaluation=patch(api), excluded=[DISCARDED]))


def test_automatic_run_with_tools(api, fake):
    replies = [trial(*GOOD), step("propose", statements=GOOD), step("propose", statements=WORSE),
               step("propose", statements=["capa9.weight[0, 0] = 1"]),
               step("propose", statements=BETTER), step("propose", statements=["capa2.weight[:, 0] *= 0.5"])]
    sent = run(api, fake, replies, CRITERIA, [False, False, True, False, False], tools={"queries": 3, "trials": 2})
    check("tools_run", sent)


# 3. A network whose weights are too many to send.

def large(tmp_path):
    """Five equal layers, so that four of them are a block, and neurons enough to summarise their activations."""
    base = MLP2D.load(EXAMPLE)
    sizes, gen = [2, 70, 70, 70, 70, 70, 1], torch.Generator().manual_seed(0)
    state = {}
    for i, (a, b) in enumerate(zip(sizes, sizes[1:]), 1):
        state[f"capa{i}.weight"] = torch.randn(b, a, generator=gen) * (1.5 / a ** 0.5)
        state[f"capa{i}.bias"] = torch.randn(b, generator=gen) * 0.5
    layers = [{"units": n, "activation": "tanh"} for n in sizes[1:-1]]
    torch.save(base.with_network(layers, state, "", None), tmp_path / "models" / "big.pt")


def test_a_large_network(api, fake, tmp_path):
    large(tmp_path)
    calls = [look("stats", target="capa2..capa5"), look("stats", target="capa4"), look("top_neurons", layer="capa4", by="error_influence"),
             look("top_neurons", layer="capa2", by="norm", n=20), look("activations", layer="capa3", points=[0, 42]),
             look("activations", layer="capa6", points=[1]), look("read", param="capa2.weight"),
             look("read", param="capa2.weight", rows=[0, 29]), look("read", param="capa2.weight", rows=[68, 70], cols=[0, 10]),
             trial("capa2.weight[:, :] *= 0.5", "capa3.bias[0:40] += 0.2")]
    fake.replies = [*calls, step("propose", statements=["capa6.bias[0] += 1"])]
    check("large", conversation(send(api, fake, model="big", tools=BUDGET)))


# 4. What a protocol in Python gets.

DUMP = '''
import json

FIELDS = ["task", "weights", "stats", "influential", "examples", "best", "last", "discarded", "history", "error", "criteria",
          "goal", "tools", "language", "max_statements"]

def request(ctx):
    data = {k: v for k, v in ctx.__dict__.items() if k != "weights"}
    data["weights"] = {k: v.tolist() for k, v in ctx.weights.items()}
    data["fields"] = {name: ctx.field(name) for name in FIELDS}
    data["fields with options"] = [ctx.field("weights", digits=5, only="capa3.weight,capa1.bias"), ctx.field("history", rounds=1),
                                   ctx.field("influential", n=3)]
    return Request(messages=json.dumps(data))
'''


@pytest.fixture
def dump(tmp_path):
    folder = tmp_path / "protocols" / "dump"
    folder.mkdir(parents=True)
    (folder / "protocol.md").write_text("---\nname: dump\nreply: statements\n---\n# User\nunused\n", "utf-8")
    (folder / "protocol.py").write_text(DUMP, "utf-8")
    return "dump"


def data(request):
    return json.loads(request["messages"][0]["content"])


@pytest.mark.parametrize("lang", ["en", "ca"])
def test_data_of_a_first_round(api, fake, dump, lang):
    api.headers["Accept-Language"] = lang
    check(f"data_first_{lang}", data(send(api, fake, protocol=dump)[0]))


def test_data_of_later_rounds(api, fake, dump):
    replies = [propose(*GOOD), propose(*WORSE), "not a proposal", propose(*BETTER)]
    sent = run(api, fake, replies, CRITERIA, [False, False, True, False], protocol=dump)
    check("data_run_first", data(sent[0]))
    check("data_run_later", data(sent[3]))  # With the best, the previous one, the history and an error.
    fake.replies = [propose(*GOOD)]
    check("data_patch", data(send(api, fake, protocol=dump, history=earlier(api), evaluation=patch(api), excluded=[DISCARDED])[0]))


def test_data_with_tools(api, fake, dump):
    fake.replies = [step("propose", statements=GOOD)]
    check("data_tools", data(send(api, fake, protocol=dump, tools=BUDGET, history=earlier(api), evaluation=patch(api))[0]))


# 5. From a version saved by 0.3.0, whose stored evaluation feeds the text.

def test_a_saved_version_as_base(tmp_path, fake, dump, monkeypatch):
    for folder in ("models", "versions", "protocols"):
        shutil.copytree(SAMPLES / folder, tmp_path / folder, dirs_exist_ok=True)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "clau-de-prova")
    c = TestClient(create_app(tmp_path, LLM(DEFAULTS, httpx.MockTransport(fake))), headers={"Accept-Language": "en"})
    versions = {v["id"]: v for v in c.get("/api/models/mlp-2d").json()["versions"]}
    fake.replies = [propose("capa3.bias[0] += -0.5")]
    check("saved_first", send(c, fake, base="v2"))
    check("saved_data", data(send(c, fake, base="v2", protocol=dump)[0]))
    e = evaluate(c, [change("capa3.bias", [0], -2)], base="v2")
    check("saved_patch", send(c, fake, base="v2", evaluation=e, history=[e]))
    fake.replies = [step("propose", statements=["capa3.bias[0] += -0.5"])]
    check("saved_tools", send(c, fake, base="v2", tools=BUDGET))
    # The whole matrix of v2 as a patch on its parent: it is told value by value.
    matrix = evaluate(c, ops=versions["v2"]["ops"], base="v1")
    fake.replies = [propose("capa3.bias[0] += -0.5")]
    check("saved_matrix_patch", send(c, fake, base="v1", evaluation=matrix))
