import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from weightspace.app import create_app
from weightspace.llm import DEFAULTS, LLM, price_of

M = "/api/models/mlp-2d"
BIAS = {"param": "capa3.bias", "index": [0], "reason": "r"}


def patch(value, **kw):
    return {"summary": "s", "changes": [{**BIAS, "value": value, **kw}]}


class FakeLLM:
    """Respon cada petició amb la resposta següent; l'última es repeteix."""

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
        if isinstance(reply, int):
            return httpx.Response(reply, json={"error": {"message": "ai"}})
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return httpx.Response(200, json={"stop_reason": self.stop, "usage": self.usage,
                                         "content": [{"type": "text", "text": text}]})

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
    return ask(c, goal=kw.pop("goal", ""), auto={"metric": "accuracy", "target": target, "limits": limits,
                                                 **kw.pop("auto", {})}, **kw)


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
    """Busca un biaix que millori i un que empitjori l'original."""
    base = c.get(M).json()["versions"][0]["evaluation"]["val"]["correct"]
    scored = {v / 20: evaluate(c, manual(v / 20))["val"]["correct"] for v in range(-40, 41)}
    best, worst = max(scored, key=scored.get), min(scored, key=scored.get)
    assert scored[worst] < base < scored[best]
    return best, worst, scored, base


# Rondes manuals

def test_la_segona_ronda_explica_l_efecte(api):
    good, bad, scored, base = values(api)
    e = evaluate(api, manual(bad), manual(0.3, "capa1.bias", (1,), "manual"))
    first = evaluate(api, manual(good))
    text = ask(api, evaluation=e["evaluation"], history=[first["evaluation"], "caducada"],
               excluded=[manual(0.9, "capa2.bias", (4,))]).json()["request"]["messages"][0]["content"]
    m = api.get(M).json()
    y, xs, old = m["points"]["val"]["y"], m["points"]["val"]["x"], m["versions"][0]["evaluation"]["val"]["pred"]
    broken = [i for i, p in enumerate(e["val"]["pred"]) if p != y[i] and old[i] == y[i]]
    assert broken and f"Espatllats ({len(broken)})" in text and f"{e['val']['correct']} encerts de 200" in text
    x = xs[broken[0]]
    assert f"({x[0]:.3f}, {x[1]:.3f}, {y[broken[0]]})" in text.split("Espatllats")[1]
    assert "capa1.bias[1]" in text and "fet a mà" in text and "capa2.bias[4]" in text
    assert f"{scored[good]} encerts" in text


def test_cap_ronda_no_ensenya_la_prova(api):
    e = evaluate(api, manual(2.0))
    text = ask(api, evaluation=e["evaluation"]).json()["request"]["messages"][0]["content"]
    test = api.get(M).json()["points"]["test"]["x"]
    assert not any(f"({a:.3f}, {b:.3f}," in text for a, b in test)


def test_avaluacio_caducada_o_d_una_altra_base(api):
    assert ask(api, evaluation="x").status_code == 409
    e = evaluate(api, manual(0.1))
    v = api.post(f"{M}/versions", json={"evaluation": e["evaluation"]}).json()
    e = evaluate(api, manual(0.2))
    assert ask(api, base=v["id"], evaluation=e["evaluation"]).status_code == 409


def test_els_pesos_s_envien_sense_soroll(api):
    text = ask(api).json()["request"]["messages"][0]["content"]
    assert "00000" not in text and "99999" not in text


# Iteració automàtica

def test_arriba_a_la_fita_i_s_atura(api, fake):
    good, bad, scored, base = values(api)
    fake.replies = [patch(bad), patch(good), patch(bad)]
    r = auto(api, target=scored[good] / 2, goal="Indicació meva")
    run = finish(api, go(api, r))
    assert run["reason"] == "target" and len(run["rounds"]) == 2 and run["best"] == 2
    assert fake.sent[0] == r.json()["request"]
    assert "Indicació meva" in fake.text(1) and "Espatllats" in fake.text(1)
    last = run["rounds"][-1]
    assert last["score"] == scored[good] / 2 and last["proposal"]["sent"] == fake.text(1)
    v = api.post(f"{M}/versions", json={"evaluation": last["evaluation"],
                                        "proposals": [x["proposal"]["id"] for x in run["rounds"]]}).json()
    assert len(v["provenance"]) == 2 and "test" in v["evaluation"]


def test_parteix_del_millor_i_explica_l_ultim_intent(api, fake):
    good, bad, scored, _ = values(api)
    fake.replies = [patch(good), patch(bad)]
    run = finish(api, go(api, auto(api, limits={"rounds": 3})))
    assert run["reason"] == "rounds" and run["best"] == 1 and len(run["rounds"]) == 3
    best, last = fake.text(2).split("Últim intent")
    assert f"{scored[good]} encerts" in best and f"{scored[bad]} encerts" in last


def test_s_atura_sense_millora(api, fake):
    _, bad, _, _ = values(api)
    fake.replies = [patch(bad)]
    run = finish(api, go(api, auto(api)))
    assert run["reason"] == "stalled" and len(run["rounds"]) == 5 and run["best"] is None


def test_propostes_no_valides(api, fake):
    good, _, scored, _ = values(api)
    fake.replies = ["no és json", patch(good)]
    run = finish(api, go(api, auto(api, target=scored[good] / 2)))
    assert run["reason"] == "target" and run["rounds"][0]["error"] and "no era vàlida" in fake.text(1)
    assert run["tokens"] == {"input": 2000, "output": 200}
    fake.sent.clear()
    fake.replies = ["no és json"]
    assert finish(api, go(api, auto(api)))["reason"] == "invalid" and len(fake.sent) == 2


def test_error_de_l_api_conserva_les_rondes(api, fake):
    good, *_ = values(api)
    fake.replies = [patch(good), 429]
    run = finish(api, go(api, auto(api)))
    assert run["reason"] == "error" and run["best"] == 1 and "límit de peticions" in run["message"]


def test_respecta_els_canvis_a_ma_i_els_desmarcats(api, fake):
    e = evaluate(api, manual(0.4, "capa1.bias", (1,), "manual"))
    fake.replies = [{"summary": "s", "changes": [
        {**BIAS, "value": 0.2}, {"param": "capa1.bias", "index": [1], "value": 9, "reason": "r"},
        {"param": "capa2.bias", "index": [4], "value": 9, "reason": "r"}]}]
    run = finish(api, go(api, auto(api, evaluation=e["evaluation"], limits={"rounds": 1},
                                   excluded=[manual(1.0, "capa2.bias", (4,))])))
    got = {(c["param"], c["index"][0]): (c["after"], c["author"]) for c in run["rounds"][0]["changes"]}
    assert got == {("capa3.bias", 0): (0.2, "llm"), ("capa1.bias", 1): (0.4, "manual")}


def test_limit_de_temps(api, fake):
    fake.delay = 0.4
    t = time.time()
    run = finish(api, go(api, auto(api, limits={"rounds": 50, "seconds": 1})))
    assert run["reason"] == "time" and time.time() - t < 2 and 1 <= len(run["rounds"]) <= 3


def test_limit_de_cost(api, fake):
    _, bad, _, _ = values(api)
    fake.replies = [patch(bad), patch(bad + 0.01), patch(bad + 0.02), patch(bad + 0.03)]
    fake.usage = {"input_tokens": 5000, "output_tokens": 10000}
    price = {"input": 4, "output": 20}
    r = auto(api, limits={"rounds": 10, "usd": 0.5}, auto={"price": price})
    run = finish(api, go(api, r))
    assert run["reason"] == "cost" and run["cost"] <= 0.5 and len(run["rounds"]) == 2
    assert run["cost"] == pytest.approx(2 * (5000 * 4 + 10000 * 20) / 1e6)
    # La resposta es retalla perquè ni la pitjor ronda possible superi el límit.
    assert fake.sent[1]["max_tokens"] < fake.sent[0]["max_tokens"]
    assert r.json()["request"] == fake.sent[0]


def test_cost_sense_preu_o_sense_marge(api, fake):
    assert auto(api, limits={"usd": 1}).status_code == 422
    low = auto(api, limits={"usd": 0.01}, auto={"price": {"input": 4, "output": 20}})
    assert low.status_code == 422 and not fake.sent


def test_cost_sense_consum_informat(api, fake):
    fake.usage = None
    run = finish(api, go(api, auto(api, limits={"usd": 5}, auto={"price": {"input": 4, "output": 20}})))
    assert run["reason"] == "cost" and len(run["rounds"]) == 1 and run["cost"] is None


def test_aturar_i_una_sola_execucio(api, fake):
    fake.delay = 0.3
    run = go(api, auto(api))
    other = auto(api)
    assert other.status_code == 409
    assert api.post(f"/api/runs/{run['id']}/stop").json()["reason"] == "stopped"
    time.sleep(0.5)
    assert len(fake.sent) == 1 and api.get(f"{M}/run").json()["id"] == run["id"]


def test_no_s_engega_sense_autoritzacio(api, fake):
    one, many = ask(api).json()["id"], auto(api).json()["id"]
    assert api.post(f"/api/previews/{one}/start").status_code == 409
    assert api.post(f"/api/previews/{many}/send").status_code == 409
    assert not fake.sent
    go(api, auto(api, limits={"rounds": 1}))


@pytest.mark.parametrize("kw", [{"target": 101}, {"target": 50}, {"limits": {"rounds": 0}}, {"limits": {"rounds": 51}},
                                {"auto": {"metric": "res"}}])
def test_fites_no_valides(api, kw):
    assert auto(api, **kw).status_code == 422


def test_preus():
    assert price_of("claude-opus-5-6") == {"input": 4, "output": 20}
    assert price_of("claude-haiku-5-5-20261101") == {"input": 0.1, "output": 0.5}
    assert price_of("claude-opus-5-60") is None and price_of("llama") is None
