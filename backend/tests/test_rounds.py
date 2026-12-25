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
        if callable(reply):  # Una resposta diferent a cada petició.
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


def test_la_peticio_parla_de_millora(api):
    e = evaluate(api, manual(0.1))
    r = json.dumps(ask(api, evaluation=e["evaluation"]).json()["request"], ensure_ascii=False).lower()
    assert "millora" in r and "pegat" not in r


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
    assert last["scores"] == [{"id": "accuracy", "value": scored[good] / 2, "ok": True}] and last["proposal"]["sent"] == fake.text(1)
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


def test_sense_millora_nomes_s_atura_si_es_demana(api, fake):
    _, bad, _, _ = values(api)
    fake.replies = [lambda n: patch(bad + n / 1000)]
    run = finish(api, go(api, auto(api, limits={"rounds": 60})))
    assert run["reason"] == "rounds" and len(run["rounds"]) == 60 and run["best"] is None
    run = finish(api, go(api, auto(api, limits={"stalled": 3})))
    assert run["reason"] == "stalled" and len(run["rounds"]) == 3


def test_cal_un_limit_de_rondes_temps_o_cost(api, fake):
    r = auto(api, limits={"rounds": None, "stalled": 5})
    assert r.status_code == 422 and "límit" in r.json()["error"]
    fake.delay, fake.replies = 0.05, [lambda n: patch(n / 1000)]
    assert finish(api, go(api, auto(api, limits={"rounds": None, "seconds": 0.5})))["reason"] == "time"


def test_la_millor_ronda_no_caduca_en_una_execucio_llarga(api, fake):
    good, bad, *_ = values(api)
    fake.replies = [patch(good), lambda n: patch(bad + n / 1000)]
    run = finish(api, go(api, auto(api, limits={"rounds": 120})))
    assert run["best"] == 1 and len(run["rounds"]) == 120
    r = api.post(f"{M}/versions", json={"evaluation": run["rounds"][0]["evaluation"]})
    assert r.status_code == 200, r.text


# Canvis ja provats

def outcome(c, r):
    j = c.post(f"/api/previews/{r.json()['id']}/send").json()
    while j["status"] == "running":
        time.sleep(0.01)
        j = c.get(f"/api/jobs/{j['id']}").json()
    return j


def test_l_historial_diu_els_canvis(api):
    e = evaluate(api, manual(0.25))
    assert "canvis: capa3.bias[0] = 0.25" in ask(api, history=[e["evaluation"]]).json()["request"]["messages"][0]["content"]


def test_una_millora_repetida_no_es_valida(api, fake):
    fake.replies = [patch(0.1), patch(0.10001), patch(0.2)]
    run = finish(api, go(api, auto(api, limits={"rounds": 3})))
    assert [bool(r["error"]) for r in run["rounds"]] == [False, True, False]
    assert "ja s'han provat" in run["rounds"][1]["error"] and "ja s'han provat" in fake.text(2)


def test_no_canviar_res_no_es_valid(api, fake):
    old = api.get(f"{M}/versions/original/params/capa3.bias").json()["values"][0][0]
    # L'LLM veu els pesos amb 4 decimals: tornar-los així tampoc no canvia res.
    fake.replies = [patch(round(old, 4))]
    run = finish(api, go(api, auto(api, limits={"rounds": 1})))
    assert "no canvia cap pes" in run["rounds"][0]["error"]


def test_ronda_a_ronda_tambe_es_rebutja(api, fake):
    e = evaluate(api, manual(0.1))
    fake.replies = [patch(0.1)]
    j = outcome(api, ask(api, evaluation=e["evaluation"]))
    assert j["status"] == "failed" and "ja s'han provat" in j["error"] and "No s'ha afegit res" in j["error"]


def test_l_automatic_coneix_les_rondes_anteriors(api, fake):
    e = evaluate(api, manual(0.1))
    fake.replies = [patch(0.1)]
    run = finish(api, go(api, auto(api, history=[e["evaluation"]], limits={"rounds": 1})))
    assert "ja s'han provat" in run["rounds"][0]["error"] and "canvis: capa3.bias[0] = 0.1" in fake.text(0)


def test_repetida_amb_canvis_fets_a_ma(api, fake):
    mine = {"param": "capa1.bias", "index": [1], "value": 0.3, "reason": "r"}
    e = evaluate(api, manual(0.4, author="manual"), manual(0.3, "capa1.bias", (1,)))
    fake.replies = [{"summary": "s", "changes": [mine, {**BIAS, "value": 0.9}]}]
    run = finish(api, go(api, auto(api, evaluation=e["evaluation"], limits={"rounds": 1})))
    assert "ja s'han provat" in run["rounds"][0]["error"]
    assert "ja s'han provat" in outcome(api, ask(api, evaluation=e["evaluation"]))["error"]


def test_l_historial_talla_les_llistes_llargues(api):
    e = evaluate(api, *[manual(0.1, "capa2.weight", (i // 8, i % 8)) for i in range(15)])
    text = ask(api, history=[e["evaluation"]]).json()["request"]["messages"][0]["content"]
    line = next(x for x in text.splitlines() if "canvis: " in x)
    assert line.count("capa2.weight") == 12 and line.endswith("i 3 més")


# Criteris

def by_id(run):
    return {c["id"]: c for c in run["criteria"]}


def test_mesura_cada_criteri(api, fake):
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
    assert "Punts espatllats ≤ 0 punts" in text and "Pèrdua (entropia creuada) ≤ 0.001" in text and "no es compleix" in text


def test_no_s_atura_fins_que_es_compleixen_tots(api, fake):
    good, bad, scored, base = values(api)
    n = evaluate(api, manual(good))["val"]
    fake.replies = [patch(good)]
    ok = finish(api, go(api, auto(api, target=scored[good] / 2, also=[{"metric": "loss", "target": n["loss"]}], limits={"rounds": 2})))
    assert ok["reason"] == "target" and all(c["ok"] for c in ok["criteria"])
    no = finish(api, go(api, auto(api, target=scored[good] / 2, also=[{"metric": "loss", "target": 0.0001}], limits={"rounds": 2})))
    assert no["reason"] == "rounds" and by_id(no)["accuracy"]["ok"] and not by_id(no)["loss"]["ok"]


def test_les_condicions_passen_davant_de_la_metrica_principal(api, fake):
    good, bad, scored, base = values(api)
    # La millora bona espatlla algun punt: amb la condició de no espatllar-ne cap, no pot guanyar el punt de partida.
    fake.replies = [patch(good)]
    run = finish(api, go(api, auto(api, also=[{"metric": "broken", "target": 0}], limits={"rounds": 1})))
    spoils = {s["id"]: s["value"] for s in run["rounds"][0]["scores"]}["broken"]
    assert spoils > 0 and run["best"] is None
    run = finish(api, go(api, auto(api, also=[{"metric": "broken", "target": spoils}], limits={"rounds": 1})))
    assert run["best"] == 1


def test_metrica_principal_a_minimitzar(api, fake):
    good, bad, *_ = values(api)
    fake.replies = [patch(good), patch(bad)]
    run = finish(api, go(api, auto(api, auto={"criteria": [{"metric": "loss", "target": 0}]}, limits={"rounds": 2})))
    a, b = (r["val"]["loss"] for r in run["rounds"])
    assert run["criteria"][0]["value"] == min(a, b, api.get(M).json()["versions"][0]["evaluation"]["val"]["loss"])


# Mida de la resposta

@pytest.mark.parametrize("provider,default", [("claude", 64000), ("ollama", None)])
def test_tokens_maxims(api, provider, default):
    body = lambda **kw: ask(api, provider=provider, **kw).json()["request"]
    assert body().get("max_tokens") == default and body(max_tokens=9000)["max_tokens"] == 9000
    first = auto(api, provider=provider, max_tokens=9000).json()["request"]
    assert first["max_tokens"] == 9000


def test_canvis_per_proposta(api, fake):
    many = {"summary": "s", "changes": [{"param": "capa2.weight", "index": [i, j], "value": 0.1, "reason": "r"}
                                        for i in range(8) for j in range(8)] + patch(0.0)["changes"]}
    fake.replies = [many]
    pre = ask(api, max_changes=65).json()
    assert "65 canvis" in pre["request"]["system"]
    j = api.post(f"/api/previews/{pre['id']}/send").json()
    while j["status"] == "running":
        time.sleep(0.01)
        j = api.get(f"/api/jobs/{j['id']}").json()
    assert j["status"] == "done" and len(j["result"]["changes"]) == 65
    run = finish(api, go(api, auto(api, limits={"rounds": 1})))
    assert "el màxim és 64" in run["rounds"][0]["error"]
    run = finish(api, go(api, auto(api, max_changes=65, limits={"rounds": 1})))
    assert run["rounds"][0]["error"] is None


def test_propostes_no_valides(api, fake):
    good, _, scored, _ = values(api)
    fake.replies = ["no és json", patch(good)]
    run = finish(api, go(api, auto(api, target=scored[good] / 2)))
    assert run["reason"] == "target" and run["rounds"][0]["error"] and "no era vàlida" in fake.text(1)
    assert run["tokens"] == {"input": 2000, "output": 200}
    fake.sent.clear()
    fake.replies = ["no és json"]
    assert finish(api, go(api, auto(api)))["reason"] == "invalid" and len(fake.sent) == 2
    assert finish(api, go(api, auto(api, limits={"invalid": None, "rounds": 7})))["reason"] == "rounds"


def test_error_de_l_api_conserva_les_rondes(api, fake):
    good, *_ = values(api)
    fake.replies = [patch(good), 429]
    run = finish(api, go(api, auto(api)))
    assert run["reason"] == "error" and run["best"] == 1 and "límit de peticions" in run["message"]


def test_errors_de_l_api_tolerats(api, fake, monkeypatch):
    monkeypatch.setattr(rounds, "PAUSE", 0.01)
    fake.replies = [429, 529, patch(0.1), 500, patch(0.2)]
    run = finish(api, go(api, auto(api, limits={"rounds": 2, "errors": 3})))
    assert run["reason"] == "rounds" and len(run["rounds"]) == 2 and len(fake.sent) == 5
    fake.sent.clear()
    fake.replies = [500]
    assert finish(api, go(api, auto(api, limits={"errors": 3})))["reason"] == "error" and len(fake.sent) == 3


def test_una_clau_rebutjada_sempre_atura(api, fake):
    fake.replies = [401]
    run = finish(api, go(api, auto(api, limits={"errors": None})))
    assert run["reason"] == "error" and len(fake.sent) == 1


def test_una_resposta_tallada_compta_al_limit_de_cost(api, fake, monkeypatch):
    monkeypatch.setattr(rounds, "PAUSE", 0.01)
    fake.replies = ["tallada"]
    run = finish(api, go(api, auto(api, max_tokens=10000, limits={"usd": 0.5, "errors": None},
                                   auto={"price": {"input": 4, "output": 20}})))
    # 10.000 tokens a 20 $/M són 0,20 $ com a màxim per intent.
    assert run["reason"] == "cost" and len(fake.sent) <= 3


def test_espera_maxima(api, fake):
    fake.delay = 0.3
    run = finish(api, go(api, auto(api, limits={"wait": 0.1})))
    assert run["reason"] == "error" and "a temps" in run["message"] and not run["rounds"]


def test_atura_durant_la_pausa(api, fake):
    fake.replies = [500]
    run = go(api, auto(api, limits={"errors": None}))
    time.sleep(0.3)
    assert "Es torna a provar" in api.get(f"/api/runs/{run['id']}").json()["warning"]
    assert api.post(f"/api/runs/{run['id']}/stop").json()["reason"] == "stopped" and len(fake.sent) == 1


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


@pytest.mark.parametrize("kw", [{"target": 101}, {"target": 50}, {"limits": {"rounds": 0}}, {"limits": {"errors": 0}},
                                {"auto": {"criteria": [{"metric": "res", "target": 1}]}}, {"auto": {"criteria": []}},
                                {"also": [{"metric": "accuracy", "target": 99}]}, {"also": [{"metric": "broken", "target": 1.5}]}])
def test_fites_no_valides(api, kw):
    assert auto(api, **kw).status_code == 422


def test_preus():
    assert price_of("claude-opus-5-6") == {"input": 4, "output": 20}
    assert price_of("claude-haiku-5-5-20261101") == {"input": 0.1, "output": 0.5}
    assert price_of("claude-opus-5-60") is None and price_of("llama") is None
