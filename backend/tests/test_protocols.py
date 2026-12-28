"""Protocols: templates, Python and the library, from the file to the evaluated proposal."""
import base64
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import pytest
import torch

from test_ops import weights
from test_rounds import FakeLLM, M, api, ask, auto, finish, go, outcome, reply  # noqa: F401
from weightspace import worker
from weightspace.adapters import EXAMPLE
from weightspace.context import Context
from weightspace.library import Library
from weightspace.llm import DEFAULTS, LLM
from weightspace.problem import Problem
from weightspace.store import Workspace
from weightspace.template import SCHEMA, Template

HEAD = "---\nname: {name}\nreply: {reads}\n---\n"
ASK = "# System\nEdit. {{reply_format}}\n\n# User\n{{task}}\n\n{{weights digits=4}}\n\n{{best}}\n\n{{history rounds=1}}\n\n{{goal}}\n"
WHOLE = [[1.5, -2.0]] * 8


@pytest.fixture
def fake():
    return FakeLLM()


def put(tmp_path, id="mine", text=None, code=None, reads="matrices"):
    folder = tmp_path / "protocols" / id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "protocol.md").write_text(text or HEAD.format(name=id, reads=reads) + ASK, "utf-8")
    if code:
        (folder / "protocol.py").write_text(code, "utf-8")
    return id


def matrices(*items, **kw):
    return {"summary": "s", "matrices": [{"param": p, "values": v, "reason": "r"} for p, v in items], **kw}


def b64(raw):
    return base64.b64encode(raw if isinstance(raw, bytes) else raw.encode()).decode()


def zipped(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
    return b64(out.getvalue())


# Templates

@pytest.mark.parametrize("text,line,said", [
    ("# User\n{{wieghts}}", 2, "«weights»"), ("# User\n\n{{weights size=3}}", 3, "digits"), ("# User\n{{weights digits=x}}", 2, "enter"),
    ("---\nnam: x\n---\n# User\nhi", 2, "«name»"), ("---\nreply: poem\n---\n# User\nhi", 2, "matrices"), ("hi\n# User\nhi", 1, "abans"),
    ("---\nname: x\n# User\nhi", 1, "---"), ("# System\nhi", 2, "User"), ("# User\n{{ a b }}", 2, "{{nom}}"),
    ("# User\nhi\n# System\nx", 3, "abans"), ("---\nmax_list: 0\n---\n# User\nhi", 2, "none"),
])
def test_an_error_says_the_line(text, line, said):
    with pytest.raises(Problem) as e:
        Template("x", text)
    assert f"línia {line}:" in e.value.ca and said in e.value.ca


def test_a_file_saved_on_windows_reads_the_same(api, tmp_path):
    put(tmp_path, "a")
    put(tmp_path, "b", "\ufeff" + (HEAD.format(name="a", reads="matrices") + ASK).replace("\n", "\r\n"))
    a, b = (api.post(f"{M}/protocols/{x}/preview", json={"base": "original", "goal": "g"}).json() for x in "ab")
    assert a == b and "\r" not in a["text"] and a["tokens"] > 0


def test_empty_fields_leave_no_gap_and_values_are_not_filled_again(api, tmp_path):
    put(tmp_path)
    text = api.post(f"{M}/protocols/mine/preview", json={"base": "original", "goal": "{{weights}}"}).json()["text"]
    assert "\n\n\n" not in text and text.endswith("User's goal: {{weights}}") and "SYSTEM\nEdit. Reply only" in text


def test_the_limits_of_statements_belong_to_the_protocol(api, fake, tmp_path):
    put(tmp_path, "free", "---\nmax_value: none\nmax_statements: 2\n---\n# User\nAt most {{max_statements}}. {{goal}}")
    fake.replies = [reply("capa3.bias[0] = 5000")]
    r = ask(api, protocol="free")
    assert "system" not in r.json()["request"] and r.json()["request"]["messages"][0]["content"] == "At most 2. User's goal: g"
    assert outcome(api, r)["result"]["changes"][0]["after"] == 5000
    assert "fora de" in outcome(api, ask(api))["error"]
    fake.replies = [reply(*["capa3.bias[0] = 1"] * 3)]
    fake.sent.clear()
    assert "3 sentències" in outcome(api, ask(api, protocol="free"))["error"]


# Matrices

def test_a_whole_matrix_goes_from_the_reply_to_the_version(api, fake, tmp_path):
    put(tmp_path)
    fake.replies = [matrices(("capa1.weight", WHOLE), ("capa3.bias", [[2]]))]
    r = ask(api, protocol="mine")
    assert set(r.json()["request"]["output_config"]["format"]["schema"]["required"]) == {"summary", "matrices"}
    j = outcome(api, r)
    a, b = j["result"]["ops"]
    assert (a["op"], a["param"], a["count"], a["reason"], a["author"]) == ("matrix", "capa1.weight", 16, "r", "llm") and b["cols"] is None
    assert j["result"]["protocol"]["files"]["protocol.md"].startswith("---") and j["result"]["system"].startswith("Edit.")
    e = outcome_of(api, api.post(f"{M}/evaluate", json={"base": "original", "changes": [], "ops": [a, b], "proposal": j["result"]["id"]}))
    v = api.post(f"{M}/versions", json={"evaluation": e["result"]["evaluation"], "proposals": [j["result"]["id"]]}).json()
    assert v["format"] == 5 and v["provenance"][0]["protocol"]["name"] == "mine"
    assert weights(api, "v1", "capa1.weight").tolist() == WHOLE


def outcome_of(c, r):
    j = r.json()
    while j["status"] == "running":
        time.sleep(0.01)
        j = c.get(f"/api/jobs/{j['id']}").json()
    return j


@pytest.mark.parametrize("bad,said", [
    (matrices(("capa1.weight", WHOLE[:7])), "[7, 2]"), (matrices(("capa1.weight", [[1], [1, 2]])), "llargada"),
    (matrices(("capa9.weight", WHOLE)), "capa9"), (matrices(("capa1.weight", [["a", "b"]] * 8)), "números"),
    ('{"summary": "", "matrices": [{"param": "capa1.weight", "values": [[NaN, 1]]}]}', "format demanat"),
    (matrices(("capa1.weight", [[1e39, 1]] * 8)), "finit"), (matrices(), "cap canvi"), ("[]", "format demanat"),
    (matrices(("capa3.bias", [[1]]), ("capa3.bias", [[2]])), "format demanat"),
])
def test_a_wrong_matrix_says_why(api, fake, tmp_path, bad, said):
    put(tmp_path)
    fake.replies = [bad]
    j = outcome(api, ask(api, protocol="mine"))
    assert j["status"] == "failed" and said in j["error"]


def test_the_same_weights_change_nothing(api, fake, tmp_path):
    put(tmp_path)
    fake.replies = [matrices(("capa1.weight", weights(api, "original", "capa1.weight").tolist()))]
    assert "no canvia cap pes" in outcome(api, ask(api, protocol="mine"))["error"]


def test_an_automatic_run_tells_the_best_matrix_whole(api, fake, tmp_path):
    put(tmp_path)
    start = weights(api, "original", "capa1.weight")
    fake.replies = [lambda n: matrices(("capa1.weight", (start * (1 + n / 100)).tolist()))]
    run = finish(api, go(api, auto(api, protocol="mine", limits={"rounds": 3})))
    assert [r["error"] for r in run["rounds"]] == [None] * 3 and run["rounds"][0]["ops"][0]["op"] == "matrix"
    best = [i for i in (1, 2) if "Evaluated patch" in fake.text(i)]
    assert all("With the patch, as integers" in fake.text(i) for i in best)
    assert "a new matrix (16 weights)" in fake.text(-1)


def test_matrices_can_be_proposed_after_queries(api, fake, tmp_path):
    put(tmp_path)
    step = lambda action, **kw: {"action": action, "tool": "", "args": "{}", "summary": "s", "edits": [], "matrices": [], **kw}
    fake.replies = [step("try", edits=[{"statement": "capa3.bias[0] = 2", "reason": ""}]),
                    step("propose", **{"matrices": matrices(("capa3.bias", [[3]]))["matrices"]})]
    j = outcome(api, ask(api, protocol="mine", tools={"queries": 2, "trials": 1}))
    assert j["status"] == "done", j
    assert j["result"]["steps"][0]["tool"] == "try" and j["result"]["ops"][0]["param"] == "capa3.bias"


# Python

CSV = '''
import csv, io

def request(ctx):
    print("this must not break anything")
    w = ctx.weights["capa1.weight"]
    rows = "\\n".join(",".join(f"{x:.4f}" for x in r) for r in w)
    return Request(system="CSV please", messages=f"{ctx.field('task')}\\n{rows}\\n{ctx.goal} {len(ctx.examples)} {ctx.examples[0]['class']}")

def reply(ctx, answer):
    return Proposal("read", weights={"capa1.weight": [[float(x) for x in r] for r in csv.reader(io.StringIO(answer.text))]})
'''


def test_python_controls_the_request_and_the_reading(api, fake, tmp_path):
    put(tmp_path, code=CSV)
    assert api.get("/api/protocols").json()[1] | {"path": ""} == {
        "id": "mine", "name": "mine", "description": "", "reply": "python", "tools": "no", "code": True, "builtin": False, "path": "",
        "ext": ".zip", "max_statements": None, "error": None}
    fake.replies = ["\n".join("1.5,-2.0" for _ in range(8))]
    r = ask(api, protocol="mine", tools={"queries": 2, "trials": 1})  # It has no conversation: the tools are not used.
    request = r.json()["request"]
    assert request["system"] == "CSV please" and "output_config" not in request and "g 200 " in request["messages"][0]["content"]
    j = outcome(api, r)
    assert j["status"] == "done", j
    assert j["result"]["summary"] == "read" and j["result"]["ops"][0]["count"] == 16 and set(j["result"]["protocol"]["files"]) == {"protocol.md", "protocol.py"}


TALK = '''
def reply(ctx, answer):
    if not ctx.last and len(ctx.messages) == 1:
        return Ask(ctx.query("stats", {"target": "capa1.weight"}) + ctx.trial(["capa3.bias[0] = 2"]))
    return Proposal(statements=["capa3.bias[0] = 3"])
'''


def test_python_can_hold_a_conversation_within_the_budget(api, fake, tmp_path):
    text = "---\ntools: always\n---\n" + ASK
    put(tmp_path, text=text, code=TALK)
    assert ask(api, protocol="mine").status_code == 422
    fake.replies = ["anything"]
    j = outcome(api, ask(api, protocol="mine", tools={"queries": 2, "trials": 1}))
    assert j["status"] == "done", j
    [step] = j["result"]["steps"]
    assert step["tool"] == "stats, try" and step["left"] == {"queries": 1, "trials": 0} and "Weights changed: 1" in fake.sent[1]["messages"][-1]["content"]
    put(tmp_path, text=text, code="def reply(ctx, answer):\n    return Ask('more')")
    fake.sent.clear()
    j = outcome(api, ask(api, protocol="mine", tools={"queries": 2, "trials": 1}))
    assert "no queden consultes" in j["error"] and len(fake.sent) == 4  # It never ends by itself: the budget ends it.


def test_confirmation_and_test_data_never_reach_python(api, fake, tmp_path):
    code = "import json\ndef request(ctx):\n    return Request(messages=json.dumps([len(ctx.examples), sorted(ctx.__dict__)]))"
    put(tmp_path, code=code)
    n, names = json.loads(ask(api, protocol="mine", tools={"queries": 1, "trials": 1}).json()["request"]["messages"][0]["content"])
    assert n == 100 and not {"test", "confirm", "w", "data"} & set(names)


@pytest.mark.parametrize("code,said", [
    ("def request(ctx):\n    x = 1\n    return y", "línia 3: NameError"), ("def request(ctx):\n  return 3", "no int"),
    ("def request(ctx):\n    print('a clue')\n    1/0", "a clue"), ("def request(ctx:", "línia 1"), ("x = 1", "ha de definir"),
    ("import os\ndef request(ctx):\n    os._exit(0)", "sense respondre"), ("def request(ctx):\n    return Request(messages=[])", "Request"),
    ("def request(ctx):\n    return Request(messages=ctx.field('nope'))", "nope"),
    ("def request(ctx):\n    return Request(messages=ctx.query('stats', {}))", "reply"),
])
def test_an_error_in_python_is_explained(api, tmp_path, code, said):
    put(tmp_path, code=code)
    r = api.post(f"{M}/protocols/mine/preview", json={"base": "original", "goal": "g"})
    assert r.status_code == 422 and said in r.json()["error"], r.text
    assert api.get("/api/protocols").status_code == 200


def test_a_loop_without_end_is_stopped(api, tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "SECONDS", 1)
    put(tmp_path, code="def request(ctx):\n    while True: print('x' * 1000)")
    r = api.post(f"{M}/protocols/mine/preview", json={"base": "original", "goal": "g"})
    assert r.status_code == 422 and "S'ha aturat" in r.json()["error"]


def test_the_keys_are_not_given_to_python(api, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "clau-secreta")
    put(tmp_path, code="import os\ndef request(ctx):\n    return Request(messages=str(dict(os.environ)))")
    assert "clau-secreta" not in api.post(f"{M}/protocols/mine/preview", json={"base": "original", "goal": "g"}).json()["text"]


def test_editing_a_file_does_not_change_a_request_already_prepared(api, fake, tmp_path):
    put(tmp_path, code=CSV)
    r = ask(api, protocol="mine")
    put(tmp_path, code="def reply(ctx, answer):\n    1/0")
    fake.replies = ["\n".join("1.5,-2.0" for _ in range(8))]
    assert outcome(api, r)["status"] == "done"


# Reading test

def test_the_reading_test_sends_and_writes_nothing(api, fake, tmp_path):
    put(tmp_path)
    r = api.post(f"{M}/protocols/mine/read", json={"base": "original", "text": json.dumps(matrices(("capa1.weight", WHOLE)))})
    assert r.json() == {"summary": "s", "weights": 16, "params": [{"param": "capa1.weight", "count": 16}]}
    r = api.post(f"{M}/protocols/default/read", json={"base": "original", "text": json.dumps(reply("capa1.bias[0:3] = 0"))})
    assert r.json()["weights"] == 3
    assert api.post(f"{M}/protocols/default/read", json={"base": "original", "text": "x"}).status_code == 502
    assert not fake.sent and not (tmp_path / "proposals").exists() and not (tmp_path / "versions/mlp-2d/matrices").exists()


@pytest.mark.parametrize("p", DEFAULTS)
def test_the_weights_request_is_unchanged(p, tmp_path):
    asked = Library(Path("nowhere")).load("default").request(Context(Workspace(EXAMPLE, tmp_path), "original", "g", max_statements=64))
    body = LLM(DEFAULTS).body(p, "m", asked.text, task=asked.task(False))
    system = body.get("system") or body["messages"][0]["content"]
    # The text that was sent before protocols. If the default one changes on purpose, this digest changes too.
    assert hashlib.sha256(system.encode()).hexdigest() == "bcc4ceb16c5f31774b7218016164e49b9940d0c41e6e527ba63dbb45a1cf86b7"
    assert json.dumps(SCHEMA) in json.dumps(body)


# Library

def test_duplicate_download_and_upload_again(api, tmp_path):
    p = api.post("/api/protocols/default/duplicate", json={}).json()
    assert p["name"] == "Per defecte 2" and p["id"] == "per-defecte-2" and p["path"] and not p["builtin"]
    assert api.post("/api/protocols/default/duplicate", json={}).json()["name"] == "Per defecte 3"
    a, b = (ask(api, protocol=x).json()["request"] for x in ("default", p["id"]))
    assert a == b
    r = api.get(f"/api/protocols/{p['id']}/download")
    assert 'filename="per-defecte-2.md"' in r.headers["content-disposition"]
    up = {"filename": "x.md", "content": b64(r.content.replace(b"You are the weight editor", b"You are my editor"))}
    seen = api.post("/api/protocols/inspect", json=up).json()
    assert seen == {"name": "Per defecte 2", "files": ["protocol.md"], "code": None, "exists": p["id"], "loses_code": False, "copy_name": "Per defecte 4"}
    assert api.post("/api/protocols", json=up).status_code == 409
    copy = api.post("/api/protocols", json={**up, "mode": "copy", "name": seen["copy_name"]}).json()
    assert copy["name"] == "Per defecte 4" and copy["id"] != p["id"]
    assert api.post("/api/protocols", json={**up, "mode": "replace", "target": p["id"]}).json()["id"] == p["id"]
    assert "my editor" in (tmp_path / "protocols" / p["id"] / "protocol.md").read_text("utf-8")


def test_code_needs_permission_and_goes_when_replaced_without_it(api, tmp_path):
    md = HEAD.format(name="Pesos en CSV", reads="matrices") + ASK
    up = {"filename": "p.zip", "content": zipped({"p/protocol.md": md, "p/protocol.py": CSV, "__MACOSX/p/._protocol.md": "x"})}
    assert api.post("/api/protocols/inspect", json=up).json()["code"] == CSV
    assert api.post("/api/protocols", json=up).status_code == 409 and not (tmp_path / "protocols").exists()
    p = api.post("/api/protocols", json={**up, "allow_code": True}).json()
    assert p["id"] == "pesos-en-csv" and p["code"]
    with zipfile.ZipFile(io.BytesIO(api.get(f"/api/protocols/{p['id']}/download").content)) as z:
        assert sorted(z.namelist()) == ["protocol.md", "protocol.py"]
    p = api.post("/api/protocols", json={"filename": "p.md", "content": b64(md), "mode": "replace", "target": p["id"]}).json()
    assert not p["code"] and not (tmp_path / "protocols/pesos-en-csv/protocol.py").exists()


@pytest.mark.parametrize("files", [{"../protocol.md": ASK}, {"/protocol.md": ASK}, {"protocol.md": ASK, "other.txt": ""}, {"protocol.py": CSV},
                                   {"protocol.md": ASK + "x" * 1_000_001}, {"a/protocol.md": ASK, "b/protocol.md": ASK}, {}])
def test_a_zip_with_anything_else_is_rejected_whole(api, tmp_path, files):
    r = api.post("/api/protocols", json={"filename": "p.zip", "content": zipped(files), "allow_code": True})
    assert r.status_code == 422 and not (tmp_path / "protocols").exists()


@pytest.mark.parametrize("filename,content", [("p.exe", b64("x")), ("p.md", "%%"), ("p.md", b64(b"\xff\xfe")), ("p.zip", b64("x"))])
def test_other_files_are_rejected(api, filename, content):
    assert api.post("/api/protocols/inspect", json={"filename": filename, "content": content}).status_code == 422


def test_a_broken_or_missing_protocol_does_not_hide_the_rest(api, tmp_path):
    put(tmp_path, "bad", "# User\n{{nope}}")
    put(tmp_path, "good")
    (tmp_path / "protocols/empty").mkdir()
    found = {p["id"]: p["error"] for p in api.get("/api/protocols").json()}
    assert list(found) == ["default", "bad", "empty", "good"] and "línia 2" in found["bad"] and found["empty"] and not found["good"]
    assert ask(api, protocol="bad").status_code == 422
    for lost in ("gone", "..", "../protocols/good", ""):
        assert ask(api, protocol=lost).status_code == 404
    assert api.post("/api/protocols/default/duplicate", json={}, headers={"Accept-Language": "en"}).json()["name"] == "Default 2"


def test_another_page_cannot_change_anything(api):
    for origin, code in (("https://example.com", 403), ("null", 403), ("http://localhost:5173", 200)):
        assert api.post("/api/protocols/default/duplicate", json={}, headers={"Origin": origin}).status_code == code
    assert api.get("/api/protocols", headers={"Origin": "https://example.com"}).status_code == 200


def test_another_family_uses_protocols(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from test_families import FORMAT, TinyAE, blob
    from weightspace import adapters
    from weightspace.app import create_app
    monkeypatch.setitem(adapters.FAMILIES, FORMAT, TinyAE)
    (tmp_path / "models").mkdir()
    torch.save(blob(), tmp_path / "models/tiny.pt")
    put(tmp_path, "py", code="def request(ctx):\n    return Request(messages=f'{list(ctx.weights)} {ctx.examples}')")
    c = TestClient(create_app(tmp_path))
    assert "[]" in c.post("/api/models/tiny/protocols/py/preview", json={"base": "original", "goal": ""}).json()["text"]


def test_replacing_goes_by_name_and_never_by_folder(api, tmp_path):
    md = lambda name: HEAD.format(name=name, reads="matrices") + ASK
    up = lambda name: {"filename": "x.md", "content": b64(md(name) + "new")}
    text = lambda id: (tmp_path / "protocols" / id / "protocol.md").read_text("utf-8")
    put(tmp_path, "alpha", md("Beta"))
    put(tmp_path, "beta", md("Alpha"))
    assert api.post("/api/protocols/inspect", json=up("Alpha")).json()["exists"] == "beta"
    assert api.post("/api/protocols", json={**up("Alpha"), "mode": "replace", "target": "alpha"}).status_code == 409
    assert api.post("/api/protocols", json={**up("Alpha"), "mode": "replace", "target": "beta"}).status_code == 200
    assert text("alpha") == md("Beta") and text("beta").endswith("new")
    put(tmp_path, "CSV", md("Weights table"))  # On Windows, “csv” would be this same folder.
    p = api.post("/api/protocols", json=up("csv")).json()
    assert p["id"] == "csv-2" and text("CSV") == md("Weights table")


def test_replacing_keeps_the_name_and_says_that_code_is_lost(api, tmp_path):
    put(tmp_path, "pesos-csv", HEAD.format(name="Pesos CSV", reads="matrices") + ASK, CSV)
    up = {"filename": "pesos csv.md", "content": b64(ASK)}
    seen = api.post("/api/protocols/inspect", json=up).json()
    assert seen["exists"] == "pesos-csv" and seen["loses_code"]
    assert api.post("/api/protocols", json={**up, "mode": "replace", "target": "pesos-csv"}).json()["name"] == "Pesos CSV"


def test_a_failure_while_saving_leaves_what_there_was(api, tmp_path, monkeypatch):
    from weightspace import library
    put(tmp_path, code=CSV)
    folder, real = tmp_path / "protocols/mine", library.os.replace
    before = {f.name: f.read_bytes() for f in folder.iterdir()}

    def fails(a, b):
        if str(b).endswith("protocol.py") and str(a).endswith(".new"):
            raise PermissionError
        real(a, b)

    monkeypatch.setattr(library.os, "replace", fails)
    files = {"protocol.md": HEAD.format(name="mine", reads="matrices") + ASK + "new", "protocol.py": CSV + "# new"}
    r = api.post("/api/protocols", json={"filename": "p.zip", "content": zipped(files), "mode": "replace", "target": "mine", "allow_code": True})
    assert r.status_code == 409 and {f.name: f.read_bytes() for f in folder.iterdir()} == before


def test_a_damaged_zip_is_explained(api):
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("protocol.md", "".join(chr(33 + i * 7 % 90) for i in range(5000)))
    raw = bytearray(raw.getvalue())
    raw[60:90] = b"\xff" * 30
    assert api.post("/api/protocols/inspect", json={"filename": "p.zip", "content": b64(bytes(raw))}).status_code == 422


@pytest.mark.parametrize("body", ["while True: ctx.field('goal')", "import subprocess; subprocess.Popen(['sleep', '20']); return Request(messages='x')",
                                  "import subprocess; subprocess.Popen(['sleep', '20'], start_new_session=True); return Request(messages='x')"])
def test_nothing_a_protocol_does_keeps_the_application_waiting(api, tmp_path, monkeypatch, body):
    monkeypatch.setattr(worker, "SECONDS", 2)
    put(tmp_path, code=f"def request(ctx):\n    {body}")
    start = time.monotonic()
    r = api.post(f"{M}/protocols/mine/preview", json={"base": "original", "goal": "g"})
    assert time.monotonic() - start < 8 and r.status_code == (422 if "while" in body else 200)


def test_cancelling_stops_a_protocol_that_keeps_asking(api, fake, tmp_path):
    put(tmp_path, text="---\ntools: always\n---\n" + ASK, code="def reply(ctx, answer):\n    while True: ctx.query('stats', {'target': 'capa1'})")
    j = api.post(f"/api/previews/{ask(api, protocol='mine', tools={'queries': 1, 'trials': 0}).json()['id']}/send").json()
    time.sleep(1)
    api.post(f"/api/jobs/{j['id']}/cancel")
    end = time.monotonic() + 5
    while (now := api.get(f"/api/jobs/{j['id']}").json())["status"] == "running" and time.monotonic() < end:
        time.sleep(0.05)
    assert now["status"] == "cancelled"


def test_the_time_of_a_run_includes_the_protocol(api, fake, tmp_path):
    put(tmp_path, code="import time\ndef reply(ctx, answer):\n    time.sleep(30)")
    run = finish(api, go(api, auto(api, protocol="mine", limits={"rounds": 3, "seconds": 2})))
    assert run["reason"] == "time" and run["elapsed"] < 6 and not run["rounds"]
    [f] = (tmp_path / "proposals").glob("*.json")
    assert json.loads(f.read_text("utf-8"))["reply"]


def test_half_a_character_breaks_nothing(api, fake, tmp_path):
    code = """
import json
def request(ctx): return Request(system="a\\ud83d", messages="b\\ud83d")
def reply(ctx, answer): return Proposal(json.loads(answer.text)["summary"], ["capa3.bias[0] = 3"])
"""
    put(tmp_path, code=code)
    fake.replies = ['{"summary": "ok \\ud83d"}']
    j = outcome(api, ask(api, protocol="mine"))
    assert j["status"] == "done" and j["result"]["summary"] == "ok ?"


def test_the_criteria_are_told_in_english(api, tmp_path):
    put(tmp_path, text="# User\n{{criteria}}")
    assert "Validation accuracy" in auto(api, protocol="mine").json()["request"]["messages"][0]["content"]


def test_an_indented_example_keeps_its_shape(api, tmp_path):
    put(tmp_path, text="# User\n\n  a\n    b\n \n    c\n  d\n")
    assert api.post(f"{M}/protocols/mine/preview", json={"base": "original", "goal": ""}).json()["text"] == "USER\n  a\n    b\n\n    c\n  d"


def test_a_schema_that_is_not_json_is_explained_before_sending(api, tmp_path):
    put(tmp_path, code="def request(ctx):\n    return Request(messages='x', schema={'a': float('nan')})")
    assert api.post(f"{M}/protocols/mine/preview", json={"base": "original", "goal": ""}).status_code == 422
    assert ask(api, protocol="mine").status_code == 422


def test_an_old_version_without_every_metric_still_works_with_python(api, tmp_path):
    api.get(M)
    put(tmp_path, code="def request(ctx):\n    return Request(messages=str(sorted(ctx.metrics)))")
    from weightspace import context
    real = context.Context._ref.func
    context.Context._ref.func = lambda self: (r := real(self)) | {"metrics": {k: v for k, v in r["metrics"].items() if k != "loss"}}
    try:
        text = api.post(f"{M}/protocols/mine/preview", json={"base": "original", "goal": ""}).json()["text"]
    finally:
        context.Context._ref.func = real
    assert "accuracy" in text and "loss" not in text


def test_what_was_done_by_hand_wins_over_a_matrix(api, fake, tmp_path):
    put(tmp_path)
    fake.replies = [matrices(("capa1.weight", WHOLE))]
    hand = {"param": "capa1.weight", "index": [0, 0], "after": 7, "author": "manual"}
    off = {"param": "capa1.weight", "index": [1, 0], "after": 9, "author": "llm"}
    e = outcome_of(api, api.post(f"{M}/evaluate", json={"base": "original", "changes": [hand]}))["result"]["evaluation"]
    run = finish(api, go(api, auto(api, protocol="mine", evaluation=e, excluded=[off], limits={"rounds": 1})))
    api.post(f"{M}/versions", json={"evaluation": run["rounds"][0]["evaluation"]})
    w = weights(api, "v1", "capa1.weight")
    assert w[0, 0] == 7 and w[1, 0] == weights(api, "original", "capa1.weight")[1, 0] and w[2].tolist() == WHOLE[2]
