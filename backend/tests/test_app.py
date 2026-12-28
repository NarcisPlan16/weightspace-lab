import json
import time

import httpx
import pytest
import torch
from fastapi.testclient import TestClient

from waiting import settle
from weightspace.adapters import EXAMPLE
from weightspace.app import create_app
from weightspace.llm import DEFAULTS, LLM, is_local

CHANGE = {"param": "capa1.weight", "index": [0, 1], "after": 1.5, "author": "manual"}


def sse(text, stop="end_turn", usage=None, cut=False):
    """A streamed Claude reply, with a thinking block and the text split in two."""
    half = len(text) // 2
    events = [
        {"type": "message_start", "message": {"usage": {**(usage or {}), "output_tokens": 1} if usage else {}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "..."}},
        {"type": "ping"},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": text[:half]}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": text[half:]}},
        {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": usage["output_tokens"]} if usage else {}},
        {"type": "message_stop"}]
    body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in (events[:-3] if cut else events))
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())


class FakeLLM:
    def __init__(self):
        self.requests, self.reply, self.stop, self.status = [], None, "end_turn", 200

    def __call__(self, r: httpx.Request) -> httpx.Response:
        self.requests.append(r)
        if r.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "m", "display_name": "Model M"}]})
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "ai"}})
        text = json.dumps(self.reply) if not isinstance(self.reply, str) else self.reply
        if r.url.path.endswith("/messages"):
            return sse(text, self.stop)
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


@pytest.fixture
def fake():
    return FakeLLM()


@pytest.fixture
def make(tmp_path, fake, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "clau-de-prova")
    return lambda: TestClient(create_app(tmp_path, LLM(DEFAULTS, httpx.MockTransport(fake))))


@pytest.fixture
def api(make):
    c = make()
    assert c.get("/api/models").json() == []
    assert c.post("/api/models/example").json() == {"name": "mlp-2d"}
    return c


def wait(c, r):
    assert r.status_code == 200, r.text
    return settle(c, "job", r.json()["id"])


def evaluate(c, base="original", changes=(CHANGE,)):
    return wait(c, c.post("/api/models/mlp-2d/evaluate", json={"base": base, "changes": list(changes)}))


def propose(c, provider="claude"):
    p = c.post("/api/models/mlp-2d/preview", json={"provider": provider, "model": "m", "base": "original", "goal": "Millora"})
    assert p.status_code == 200, p.text
    return p.json(), wait(c, c.post(f"/api/previews/{p.json()['id']}/send"))


def test_the_original_has_room_and_is_untouched(api, tmp_path):
    m = api.get("/api/models/mlp-2d").json()
    val = m["versions"][0]["evaluation"]["val"]
    assert 0.6 < val["metrics"]["accuracy"] / 100 < 0.97
    before = (tmp_path / "models/mlp-2d.pt").read_bytes()
    e = evaluate(api)
    api.post("/api/models/mlp-2d/versions", json={"evaluation": e["result"]["evaluation"]})
    assert (tmp_path / "models/mlp-2d.pt").read_bytes() == before


def test_save_chain_and_reproduce(api, make, tmp_path):
    e = evaluate(api)
    v1 = api.post("/api/models/mlp-2d/versions", json={"evaluation": e["result"]["evaluation"], "name": "Prova"}).json()
    assert v1["id"] == "v1" and v1["evaluation"]["val"] == e["result"]["val"]
    assert v1["changes"][0]["before"] != 1.5 and "test" in v1["evaluation"]
    e2 = evaluate(api, "v1", [{**CHANGE, "param": "capa3.bias", "index": [0], "after": -0.5}])
    assert api.post("/api/models/mlp-2d/versions", json={"evaluation": e2["result"]["evaluation"]}).json()["parent"] == "v1"
    again = make()
    assert [v["id"] for v in again.get("/api/models/mlp-2d").json()["versions"]] == ["original", "v1", "v2"]
    f = tmp_path / "x.pt"
    f.write_bytes(again.get("/api/models/mlp-2d/versions/v2/export").content)
    s = torch.load(f, weights_only=True)["state"]
    assert s["capa1.weight"][0, 1] == 1.5 and s["capa3.bias"][0] == -0.5


def test_an_exported_model_opens_again(api, tmp_path):
    for changes in ([CHANGE], [{**CHANGE, "param": "capa3.bias", "index": [0], "after": -0.5}]):
        base = api.get("/api/models/mlp-2d").json()["versions"][-1]["id"]
        e = evaluate(api, base, changes)
        v = api.post("/api/models/mlp-2d/versions", json={"evaluation": e["result"]["evaluation"]}).json()
    assert v["id"] == "v2"
    (tmp_path / "models/copia.pt").write_bytes(api.get("/api/models/mlp-2d/versions/v2/export").content)
    old, new = api.get("/api/models/mlp-2d").json(), api.get("/api/models/copia").json()
    assert new["structure"]["layers"] == old["structure"]["layers"] and new["view"] == old["view"]
    assert new["versions"][0]["evaluation"] == v["evaluation"]
    assert new["structure"]["note"] == "Exportat de «mlp-2d», Versió 2."
    x = torch.load(tmp_path / "models/copia.pt", weights_only=True)["exported"]
    assert x["model"] == "mlp-2d" and x["model_sha256"] == old["sha256"] and x["version"] == "v2"
    assert x["version_name"] == "Versió 2" and x["created"]


def test_an_evaluation_is_saved_only_once(api):
    eid = evaluate(api)["result"]["evaluation"]
    assert api.post("/api/models/mlp-2d/versions", json={"evaluation": eid}).status_code == 200
    assert api.post("/api/models/mlp-2d/versions", json={"evaluation": eid}).status_code == 409


@pytest.mark.parametrize("bad", [{"param": "res"}, {"index": [0]}, {"index": [-1, 0]}, {"index": [8, 0]}, {"after": 1e39}])
def test_invalid_changes(api, bad):
    r = api.post("/api/models/mlp-2d/evaluate", json={"base": "original", "changes": [{**CHANGE, **bad}]})
    assert r.status_code == 422 and r.json()["error"]


def test_cancel(api, monkeypatch):
    from weightspace.adapters import MLP2D

    def slow(self, state, split):
        for i in range(500):
            time.sleep(0.01)
            yield i / 500
        return {}

    api.get("/api/models/mlp-2d")
    monkeypatch.setattr(MLP2D, "evaluate", slow)
    j = api.post("/api/models/mlp-2d/evaluate", json={"base": "original", "changes": [CHANGE]}).json()
    assert api.post(f"/api/jobs/{j['id']}/cancel").json()["status"] == "cancelled"
    time.sleep(0.1)
    assert api.get(f"/api/jobs/{j['id']}").json()["status"] == "cancelled"


GOOD = {"summary": "s", "edits": [{"statement": "capa1.bias[2] = 0.7", "reason": "r"}]}


@pytest.mark.parametrize("provider", ["claude", "ollama"])
def test_a_proposal_sends_exactly_what_is_shown(api, fake, provider):
    fake.reply = GOOD
    pre, j = propose(api, provider)
    assert j["status"] == "done" and j["result"]["changes"][0]["after"] == 0.7
    assert json.loads(fake.requests[-1].content) == pre["request"]
    assert pre["local"] is (provider == "ollama")
    r = fake.requests[-1]
    if provider == "claude":
        assert str(r.url) == "https://api.anthropic.com/v1/messages"
        assert r.headers["authorization"] == "Bearer clau-de-prova"
        assert r.headers["anthropic-version"] == "2026-10-21"
        assert "output_config" in pre["request"]
    else:
        assert "authorization" not in r.headers


def test_provenance_survives_a_restart(api, make, fake):
    fake.reply = GOOD
    _, j = propose(api)
    again = make()
    eid = evaluate(again)["result"]["evaluation"]
    v = again.post("/api/models/mlp-2d/versions", json={"evaluation": eid, "proposals": [j["result"]["id"], "../x"]}).json()
    assert [p["model"] for p in v["provenance"]] == ["m"] and v["provenance"][0]["sent"]


def test_the_llm_does_not_see_the_test_set(api):
    m = api.get("/api/models/mlp-2d").json()
    pre = api.post("/api/models/mlp-2d/preview", json={"provider": "claude", "model": "m", "base": "original", "goal": "g"}).json()
    text = json.dumps(pre["request"])
    shown = lambda s: sum(f"({x:.3f}, {y:.3f}," in text for x, y in m["view"]["boundary"]["points"][s]["x"])
    assert shown("val") > 0 and shown("test") == 0


@pytest.mark.parametrize("reply", ["no és json", {"edits": []}, [], {"edits": ["x"]},
                                   {"edits": [{"statement": "capa9.weight[0, 0] = 1"}]},
                                   {"edits": [{"statement": "capa1.bias[0] = None"}]},
                                   {"edits": [{"statement": None}]},
                                   {"edits": GOOD["edits"] * 65}])
def test_invalid_proposal(api, fake, reply):
    fake.reply = reply
    _, j = propose(api)
    assert j["status"] == "failed" and j["error"] and j["result"] is None


def test_claude_truncated_and_errors(api, fake):
    fake.reply, fake.stop = GOOD, "max_tokens"
    assert "max_tokens" in propose(api)[1]["error"]
    fake.status = 401
    assert "ANTHROPIC_API_KEY" in propose(api)[1]["error"]


def test_without_a_key_no_request_is_made(api, fake, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    claude, ollama = api.get("/api/llm").json()
    assert "ANTHROPIC_API_KEY" in claude["error"] and ollama["models"] == [{"id": "m", "name": "Model M", "price": None, "max_tokens": None, "context": None, "efforts": ["low", "medium", "high"]}]
    assert all("anthropic" not in r.url.host for r in fake.requests)


def test_local_and_host(api):
    assert is_local("http://127.0.0.1:1/v1") and not is_local("http://localhost.example.com/v1")
    assert api.get("/api/models", headers={"host": "evil.example"}).status_code == 400


def test_keys_from_secrets(tmp_path, fake, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    f = tmp_path / ".secrets"
    c = TestClient(create_app(tmp_path, LLM(DEFAULTS, httpx.MockTransport(fake), f)))
    assert ".secrets" in c.get("/api/llm").json()[0]["error"]
    f.write_text("# comment\n\nANTHROPIC_API_KEY=\n", "utf-8")
    assert c.get("/api/llm").json()[0]["error"]
    # With a BOM, as Notepad may save it, and without restarting.
    f.write_text('ANTHROPIC_API_KEY = "del=fitxer"\n', "utf-8-sig")
    r = c.get("/api/llm")
    assert r.json()[0]["error"] is None and "del=fitxer" not in r.text
    auth = lambda: next(r.headers["authorization"] for r in reversed(fake.requests) if "anthropic" in r.url.host)
    assert auth() == "Bearer del=fitxer"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "de-l-entorn")
    c.get("/api/llm")
    assert auth() == "Bearer de-l-entorn"


def test_the_example_is_copied_and_never_replaced(tmp_path):
    c, path = TestClient(create_app(tmp_path)), tmp_path / "models/mlp-2d.pt"
    assert c.post("/api/models/example").json() == {"name": "mlp-2d"}
    assert path.read_bytes() == EXAMPLE.read_bytes() and [p.name for p in path.parent.iterdir()] == ["mlp-2d.pt"]
    notes = [c.get("/api/models/mlp-2d", headers={"Accept-Language": x}).json()["structure"]["note"] for x in ("en", "ca")]
    assert notes[0].startswith("Example MLP") and notes[1].startswith("MLP d'exemple")
    path.write_bytes(b"mine")
    c.post("/api/models/example")
    assert path.read_bytes() == b"mine"
