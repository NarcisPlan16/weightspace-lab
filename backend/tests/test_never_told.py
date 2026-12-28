"""Marked values are planted in the confirmation half of validation and in the test split (inputs, targets, groups, other arrays
and figures), and none may appear in any request to an LLM: by hand and automatic, with and without tools, with the default
protocol and one in Python, measured by the built-in evaluation, by an evaluation.py (whose `describe` prints, returns all it
sees or fails) and by a server."""
import json

import httpx
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from torch import nn

from test_golden_requests import Provider, look, propose, step, trial
from waiting import settle
from weightspace import remote
from weightspace.app import create_app
from weightspace.bench import Bench
from weightspace.datasets import Dataset
from weightspace.llm import DEFAULTS, LLM
from weightspace.results import check_metrics

M = "/api/models/ae"
# Of the confirmation half and of the test, one of each kind: inputs, targets (fault labels), another array, groups, figures.
FORBIDDEN = ["7.777", "8.888", "43217", "54329", "65431", "76543", "31337", "42424", "90909", "80808", "SECRET"]
SEEN = "24681"  # The same other array, on the exploration half: it shows that what may be seen does get through.
PATCH, BREAKS = "2.bias[0] += 0.5", "2.bias[0] = 50"

CARD = """name = "AE"
task = "reconstruction"
evaluation = "rec"

[network]
kind = "layers"

[[network.layers]]
type = "linear"
params = "0"
activation = "tanh"

[[network.layers]]
type = "linear"
params = "2"
"""
BUILTIN = 'format = 1\nname = "Rec"\ntask = "reconstruction"\ndata = "data.npz"\n[options]\nthreshold = 0.5\nlabels = true\n'
CODE = """METRICS = [Metric("mse", "MSE", better="min", min=0), Metric("probe", "Probe", better="min")]


def evaluate(net, data, ctx):
    out = net(data.x)
    if float(out.max()) > 40:
        raise ValueError(f"SECRET-RAISED {data.x.tolist()}")
    error = (out - data.x).double().square().mean(1).tolist()
    probe = 90909.5 if ctx.part == "confirm" else 80808.5 if ctx.split == "test" else 1.25
    examples = [{"id": i, "ok": e < 0.5, "error": e, "output": int(t), "group": str(g)}
                for i, e, t, g in zip(data.ids, error, data["tag"].tolist(), data.group)]
    return Result({"mse": sum(error) / len(error), "probe": probe}, examples)
"""
DESCRIBE = """

def describe(data, result, ctx):
    print("PRINTED", data.x.tolist())
    return (f"DESCRIBED x={data.x.tolist()} y={data.y.tolist()} group={data.group} tag={data['tag'].tolist()} "
            f"ids={data.ids} {ctx.split} {ctx.part} {result}")
"""
FAILS = """

def describe(data, result, ctx):
    raise ValueError(f"SECRET-RAISED {data.x.tolist()}")
"""
DUMP = """
import json

FIELDS = ["task", "weights", "stats", "influential", "examples", "best", "last", "discarded", "history", "error", "criteria",
          "goal", "tools", "language", "max_statements"]


def request(ctx):
    data = {k: v for k, v in ctx.__dict__.items() if k != "weights"}
    data["more"] = [ctx.task, ctx.metric_info, ctx.blocks]
    data["fields"] = {name: ctx.field(name) for name in FIELDS}
    data["more_fields"] = [ctx.field("weights", digits=9, only="2.bias"), ctx.field("history", rounds=1000)]
    return Request(messages=json.dumps(data))


def reply(ctx, answer):
    said = json.loads(answer.text)
    if said.get("action", "propose") == "propose":
        return Proposal(statements=[e["statement"] for e in said["edits"]])
    out = []
    if not ctx.messages[:-1] or "queried" not in ctx.messages[-2]["content"]:  # Once, every tool on every exploration example.
        asked = [("activations", {"layer": "0", "examples": list(range(at, min(at + 8, 20)))}) for at in (0, 8, 16)]
        asked += [("top_neurons", {"layer": "0", "by": "error_influence"}), ("stats", {"target": "2"}), ("read", {"param": "2.weight"})]
        out = [ctx.query(*x) for x in asked]
    if said["action"] == "look":
        out.append(ctx.query(said["tool"], json.loads(said["args"])))
    else:
        out.append(ctx.trial([e["statement"] for e in said["edits"]]))
    data = {k: v for k, v in ctx.__dict__.items() if k not in ("weights", "messages")}  # What it knows, sent whole.
    return Ask(json.dumps({"queried": out, "data": data, "fields": [ctx.field(n) for n in FIELDS]}))
"""
# The network of the card in Python, printing what it is given. `build` is called again when the files change.
NET = """import torch
from torch import nn


class Net(nn.Sequential):
    def forward(self, x):
        print("PRINTED", x.tolist())
        return super().forward(x)


def build():
    return Net(nn.Linear(6, 3), nn.Tanh(), nn.Linear(3, 6))
"""


def arrays():
    """Groups of five, told apart into the two halves as the application will."""
    torch.manual_seed(0)
    mix = torch.randn(3, 6) / 2
    out = {}
    for split, groups, first in (("val", 8, 100), ("test", 5, 424240)):
        n = groups * 5
        out[f"x_{split}"] = (torch.randn(n, 3) @ mix + torch.randn(n, 6) * 0.05).numpy().astype(np.float32)
        out[f"group_{split}"] = np.repeat(np.arange(groups) + first, 5)
        out[f"y_{split}"] = np.arange(n) % 2
        out[f"tag_{split}"] = np.full(n, int(SEEN))
    confirm = Dataset(out)._parts["confirm"]
    for name, value in (("x", 7.7771), ("y", 43217), ("tag", 65431)):
        out[f"{name}_val"][confirm] = value
    out["group_val"][confirm] += 313370
    for name, value in (("x", 8.8881), ("y", 54329), ("tag", 76543)):
        out[f"{name}_test"][:] = value
    return out


def server(monkeypatch, confirm):
    """A server whose results on all of validation have the examples of both halves."""
    def info(self):
        metrics = check_metrics([{"id": "mse", "better": "min"}, {"id": "probe", "better": "min"}])
        return {"layers": [], "shape": None, "output": None, "halves": True, "metrics": metrics, "loss": False, "notes": [],
                "sizes": {"val": 40, "test": 25}, "version": "1"}

    def evaluate(self, state, split, part=None):
        yield 0.0
        moved = float(state["2.bias"][0])
        if moved > 40:
            raise remote.Problem("SECRET-RAISED", "SECRET-RAISED", 502)
        hidden = split == "test" or part == "confirm"
        ids = [i for i in range(40 if split == "val" else 25)
               if split == "test" or part is None or (i in confirm) == (part == "confirm")]
        examples = [{"id": i, "ok": True, "error": 80808.5 if split == "test" else 90909.5 if i in confirm else 0.25 + moved,
                     "group": "31337" if i in confirm or split == "test" else "a" if i % 2 else "b"} for i in ids]
        return {"metrics": {"mse": 0.5 + moved, "probe": 90909.5 if hidden else 1.25}, "examples": examples}

    monkeypatch.setattr(remote.Remote, "info", info)
    monkeypatch.setattr(remote.Remote, "evaluate", evaluate)


def build(root, data, kind):
    folder, evaluation = root / "models/ae", root / "evaluations/rec"
    folder.mkdir(parents=True)
    evaluation.mkdir(parents=True)
    torch.manual_seed(1)
    net = nn.Sequential(nn.Linear(6, 3), nn.Tanh(), nn.Linear(3, 6))
    torch.save(net.state_dict(), folder / "ae.pt")
    if kind == "network":
        (folder / "net.py").write_text(NET, "utf-8")
    (folder / "model.toml").write_text(CARD if kind != "network" else
                                       CARD.split("[network]")[0] + '[network]\nkind = "python"\nentry = "net.py:build"\n', "utf-8")
    if kind == "endpoint":
        (evaluation / "evaluation.toml").write_text('format = 1\nname = "Rec"\n[endpoint]\nurl = "http://127.0.0.1:1"\n', "utf-8")
    else:
        np.savez(evaluation / "data.npz", **data)
        (evaluation / "evaluation.toml").write_text(BUILTIN, "utf-8")
    if kind in ("describe", "fails"):
        (evaluation / "evaluation.py").write_text(CODE + (DESCRIBE if kind == "describe" else FAILS), "utf-8")
    (root / "protocols/dump").mkdir(parents=True)
    (root / "protocols/dump/protocol.md").write_text("---\nname: dump\nreply: statements\ntools: optional\n---\n# User\nunused\n", "utf-8")
    (root / "protocols/dump/protocol.py").write_text(DUMP, "utf-8")


def hidden_figures(root):
    """The errors that the built-in evaluation gives on the examples that must not be seen, as they could be written."""
    spec = {"task": "reconstruction", "data": "data.npz", "options": {"threshold": 0.5, "labels": True}}
    network = {"kind": "layers", "shape": [], "entry": "", "python": "", "layers": [
        {"type": "linear", "params": "0", "activation": "tanh", "source": ""}, {"type": "linear", "params": "2", "activation": "", "source": ""}]}
    state = torch.load(root / "models/ae/ae.pt", weights_only=True)
    bench = Bench(network, state, {}, None, {"spec": spec, "folder": str(root / "evaluations/rec")})
    out = set()
    for moved in (0, 0.5):
        patched = {**state, "2.bias": state["2.bias"].clone()}
        patched["2.bias"][0] += moved
        for split, part in (("val", "confirm"), ("test", None)):
            steps = bench.evaluate(patched, split, part)
            while True:
                try:
                    next(steps)
                except StopIteration as stop:
                    result = stop.value
                    break
            values = [result["metrics"]["mse"], result["metrics"]["mae"], *(x["error"] for x in result["examples"])]
            out |= {f"{v:.4g}" for v in values}
    return out


def post(c, url, body=None):
    r = c.post(url, json=body)
    assert r.status_code == 200, r.text
    return r.json()


def done(c, started):
    j = settle(c, "job", started["id"])
    assert j["status"] == "done", j["error"]
    return j["result"]


def evaluate(c, statements_value):
    change = {"param": "2.bias", "index": [0], "after": statements_value, "author": "manual"}
    return done(c, post(c, f"{M}/evaluate", {"base": "original", "changes": [change]}))["evaluation"]


def converse(c, fake, protocol, tools, bias):
    """A round by hand, another one with an evaluated patch and its history, and an automatic iteration with a reply that
    makes the measurement fail."""
    base = {"provider": "claude", "model": "m", "base": "original", "goal": "Lower mse", "protocol": protocol, "tools": tools}
    queries = [look("activations", layer="0", examples=list(range(8))), look("top_neurons", layer="0", by="error_influence"),
               look("top_neurons", layer="0", by="norm"), look("stats", target="0"), look("read", param="2.bias"),
               look("activations", layer="9", examples=[0]), trial(PATCH), trial(BREAKS)]
    end = (lambda s: step("propose", statements=[s])) if tools else propose

    def send(replies, **more):
        fake.replies, fake.sent[:] = replies, []
        done(c, post(c, f"/api/previews/{post(c, f'{M}/preview', {**base, **more})['id']}/send"))
        return list(fake.sent)

    sent = send([*(queries if tools else []), end(PATCH)])
    patch = evaluate(c, bias + 0.5)
    sent += send([end("2.bias[1] += 0.25")], evaluation=patch, history=[evaluate(c, bias - 0.3), patch])
    fake.replies, fake.sent[:] = [end(BREAKS), end(PATCH), *(queries if tools else []), end("2.bias[1] += 0.5")], []
    auto = {"criteria": [{"metric": "mse", "target": 0}], "limits": {"rounds": 4, "stalled": None}}
    started = post(c, f"/api/previews/{post(c, f'{M}/preview', {**base, 'auto': auto})['id']}/start")
    run = settle(c, "run", started["id"])
    assert run["reason"] == "rounds", run
    return sent + fake.sent


@pytest.mark.parametrize("kind", ["builtin", "describe", "fails", "endpoint", "network"])
def test_no_hidden_value_reaches_the_llm(tmp_path, monkeypatch, kind):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "clau-de-prova")
    data = arrays()
    build(tmp_path, data, kind)
    if kind == "endpoint":
        server(monkeypatch, set(Dataset(data)._parts["confirm"]))
    fake = Provider()
    def app():
        return TestClient(create_app(tmp_path, LLM(DEFAULTS, httpx.MockTransport(fake))), headers={"Accept-Language": "en"})

    c = app()
    done(c, post(c, f"{M}/versions/original/measure", {"splits": ["val", "test"]}))
    bias = float(torch.load(tmp_path / "models/ae/ae.pt", weights_only=True)["2.bias"][0])
    forbidden = [*FORBIDDEN, *(hidden_figures(tmp_path) if kind == "builtin" else ())]
    everything = ""
    for protocol in ("default", "dump"):
        for tools in (None, {"queries": 20, "trials": 5}):
            text = json.dumps(converse(c, fake, protocol, tools, bias), ensure_ascii=False)
            found = [(x, text[max(0, text.find(x) - 200):text.find(x) + 40]) for x in forbidden if x in text]
            assert not found, (protocol, bool(tools), found[:2])
            everything += text
    # Started again, with what was kept of the runs; and then with the evaluation edited.
    for edit in (False, True):
        if edit:
            path = tmp_path / "evaluations/rec/evaluation.toml"
            written = path.read_text("utf-8")
            path.write_text(written.replace("0.5", "0.6") if "0.5" in written else written + "\n# edited\n", "utf-8")
        c = app()
        if edit:  # A version has to be measured again with it.
            done(c, post(c, f"{M}/versions/original/measure", {"splits": ["val", "test"]}))
        text = json.dumps(converse(c, fake, "dump", {"queries": 20, "trials": 5}, bias), ensure_ascii=False)
        assert not [x for x in forbidden if x in text], edit
    if kind == "describe":
        assert "DESCRIBED" in everything and SEEN in everything
    elif kind == "fails":
        assert "failed: this is the standard one" in everything
        assert any("SECRET-RAISED" in str(n) for n in c.get(M).json()["notes"])  # The user is told all of it.
    elif kind in ("builtin", "network"):
        assert "Some exploration examples" in everything and "error_influence" in everything


def test_a_data_file_broken_in_the_middle_of_a_conversation_is_not_quoted(tmp_path, monkeypatch):
    """The built-in evaluation loads its data again when it changes, and what is wrong with a file quotes its rows."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "clau-de-prova")
    data = arrays()
    build(tmp_path, data, "builtin")
    folder = tmp_path / "evaluations/rec"

    def write(broken=False):
        rows = ["x0,x1,x2,x3,x4,x5,split"]
        for split in ("val", "test"):
            for i, x in enumerate(data[f"x_{split}"].tolist()):
                rows.append(",".join([*(["SECRET-77"] if broken and split == "test" and not i else [str(x[0])]), *map(str, x[1:]), split]))
        (folder / "data.csv").write_text("\n".join(rows) + "\n", "utf-8")

    write()
    (folder / "evaluation.toml").write_text('format = 1\nname = "Rec"\ntask = "reconstruction"\ndata = "data.csv"\n', "utf-8")
    fake = Provider()

    def answer(request):
        if not fake.sent:
            write(broken=True)
        return fake(request)

    c = TestClient(create_app(tmp_path, LLM(DEFAULTS, httpx.MockTransport(answer))), headers={"Accept-Language": "en"})
    done(c, post(c, f"{M}/versions/original/measure", {"splits": ["val", "test"]}))
    for query in (look("activations", layer="0", examples=[0]), look("top_neurons", layer="0", by="error_influence"), trial(PATCH)):
        write()
        fake.replies, fake.sent[:] = [query, step("propose", statements=[PATCH])], []
        body = {"provider": "claude", "model": "m", "base": "original", "goal": "Lower mse", "tools": {"queries": 5, "trials": 5}}
        done(c, post(c, f"/api/previews/{post(c, f'{M}/preview', body)['id']}/send"))
        assert "Error: " in json.dumps(fake.sent) and "SECRET" not in json.dumps(fake.sent)
