import json
import time

import httpx
import pytest
import torch
from fastapi.testclient import TestClient

from test_app import CHANGE, sse, wait
from test_architecture import T
from weightspace.app import create_app
from weightspace.llm import DEFAULTS, LLM

M = "/api/models/mlp-2d"
SIZE = {"layers": 8, "units": 256, "params": 4000}
FREE = {"layers": None, "units": None, "params": None}
RECIPE = {"seeds": 2, "steps": 60}


def arch(*layers, summary="s"):
    return {"summary": summary, "layers": [{"units": u, "activation": a, "reason": "r"} for u, a in layers]}


class FakeLLM:
    """Respon cada petició amb la resposta següent; l'última es repeteix."""

    def __init__(self):
        self.replies, self.sent, self.delay = [arch((4, "tanh"))], [], 0

    def __call__(self, r):
        if r.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        self.sent.append(json.loads(r.content))
        time.sleep(self.delay)
        reply = self.replies[min(len(self.sent), len(self.replies)) - 1]
        return sse(reply if isinstance(reply, str) else json.dumps(reply), usage={"input_tokens": 1000, "output_tokens": 100})

    def text(self, i=-1):
        return self.sent[i]["messages"][0]["content"]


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
    c.post("/api/models/example")
    return c


def train(c, layers, reference=None, size=SIZE, recipe=RECIPE):
    return wait(c, c.post(f"{M}/train", json={"layers": layers, "size": size, "recipe": recipe, "reference": reference}))


def reference(c, layers=None, **kw):
    j = train(c, layers or c.get(M).json()["layers"], size=FREE, **kw)
    assert j["status"] == "done", j["error"]
    return j["result"]


def ask(c, ref, **kw):
    a = {"objective": "improve", "size": SIZE, "recipe": RECIPE, "max_edits": 2, "reference": ref["id"], **kw.pop("arch", {})}
    return c.post(f"{M}/preview", json={"provider": "claude", "model": "m", "base": "original", "goal": "", "mode": "architecture",
                                        "arch": a, **kw})


def propose(c, ref, **kw):
    r = ask(c, ref, **kw)
    assert r.status_code == 200, r.text
    return wait(c, c.post(f"/api/previews/{r.json()['id']}/send"))


def save(c, t, ref, name="compacta", **kw):
    return c.post(f"{M}/architectures", json={"trained": t["id"], "reference": ref["id"], "version": "original", "name": name, **kw})


def test_el_model_diu_la_seva_arquitectura(api):
    m = api.get(M).json()
    assert m["layers"] == T(8, 8) and m["origin"] is None
    assert [x["id"] for x in m["arch_metrics"]] == [*(x["id"] for x in m["metrics"]), "params", "params_cut", "ops_cut", "drop"]


def test_flux_sencer(api, make, fake, tmp_path):
    before = (tmp_path / "models/mlp-2d.pt").read_bytes()
    ref = reference(api)
    assert ref["verdict"] is None and "state" not in ref and len(ref["runs"]) == 2
    fake.replies = [arch((8, "tanh"))]
    pre = ask(api, ref, goal="Més petita")
    j = wait(api, api.post(f"/api/previews/{pre.json()['id']}/send"))
    assert j["status"] == "done", j["error"]
    p = j["result"]
    assert fake.sent[0] == pre.json()["request"] and "Més petita" in fake.text()
    assert p["edits"] == 1 and p["params"] == 33 and p["layers"][0]["reason"] == "r" and p["model"] == "m"
    t = train(api, p["layers"], ref["id"])["result"]
    assert t["params"] == 33 and t["verdict"]["kind"] in ("better", "worse", "tie")
    assert save(api, t, ref, proposals=[p["id"], "../x"]).json() == {"name": "compacta"}
    assert (tmp_path / "models/mlp-2d.pt").read_bytes() == before

    again = make()
    assert again.get("/api/models").json() == ["compacta", "mlp-2d"]
    m = again.get("/api/models/compacta").json()
    o = m["origin"]
    assert [x["units"] for x in m["layers"]] == [8] and m["versions"][0]["evaluation"]["val"] == t["val"]
    assert o["model"] == "mlp-2d" and o["version"] == "original" and o["objective"] == "improve" and o["recipe"]["seeds"] == 2
    assert o["proposals"][0]["sent"] == fake.text() and len(o["runs"]) == len(o["reference"]["runs"]) == 2
    assert o["layers"][0]["reason"] == "r"
    assert o["test"]["correct"] == m["versions"][0]["evaluation"]["test"]["correct"] and o["reference"]["test"]["total"] == 200
    e = wait(again, again.post("/api/models/compacta/evaluate", json={"base": "original", "changes": [CHANGE]}))
    assert again.post("/api/models/compacta/versions", json={"evaluation": e["result"]["evaluation"]}).json()["id"] == "v1"


def with_origin(c, fake):
    """Desa un model nou, «compacta», amb una activació escrita com a fórmula."""
    ref = reference(c)
    fake.replies = [arch((8, "x * sigmoid(1.5 * x)"), (8, "tanh"))]
    t = train(c, propose(c, ref)["result"]["layers"], ref["id"])["result"]
    assert save(c, t, ref).status_code == 200
    return c.get("/api/models/compacta").json()


def exported(c, tmp_path, vid):
    path = tmp_path / "models" / f"copia-{vid}.pt"
    path.write_bytes(c.get(f"/api/models/compacta/versions/{vid}/export").content)
    return torch.load(path, weights_only=True), c.get(f"/api/models/{path.stem}").json()


def test_exportar_conserva_activacions_i_origen(api, fake, tmp_path):
    old = with_origin(api, fake)
    _, new = exported(api, tmp_path, "original")
    assert new["layers"] == old["layers"] and old["layers"][0]["activation"] == "x * sigmoid(1.5 * x)"
    assert new["origin"] == old["origin"] and new["origin"]
    assert new["versions"][0]["evaluation"] == old["versions"][0]["evaluation"]


def test_una_versio_canviada_no_hereta_l_origen(api, fake, tmp_path):
    with_origin(api, fake)
    e = wait(api, api.post("/api/models/compacta/evaluate", json={"base": "original", "changes": [CHANGE]}))
    assert api.post("/api/models/compacta/versions", json={"evaluation": e["result"]["evaluation"]}).status_code == 200
    blob, new = exported(api, tmp_path, "v1")
    assert blob["origin"] is None and new["origin"] is None and blob["exported"]["version"] == "v1"


def test_la_referencia_es_reaprofita(api):
    a, b = reference(api), reference(api)
    assert a["id"] == b["id"]
    assert reference(api, recipe={**RECIPE, "seeds": 1})["id"] != a["id"]


def test_una_referencia_d_una_altra_recepta(api):
    ref = reference(api)
    r = api.post(f"{M}/train", json={"layers": T(4), "size": SIZE, "recipe": {"seeds": 3, "steps": 60}, "reference": ref["id"]})
    assert r.status_code == 409
    assert ask(api, ref, arch={"recipe": {"seeds": 3, "steps": 60}}).status_code == 409
    assert ask(api, {"id": "x"}).status_code == 409


@pytest.mark.parametrize("reply,arch_kw,why", [
    (arch((4, "gelu")), {}, "3 canvis"), (arch((8, "tanh"), (8, "tanh")), {}, "ja s'ha provat"),
    (arch((8, "tanh")), {"tried": [T(8)]}, "ja s'ha provat"), (arch((300, "tanh"), (8, "tanh")), {}, "256"),
    (arch((8, "tanh"), (8, "import os")), {}, "Capa 2"), ("no és json", {}, "format")])
def test_propostes_no_valides(api, fake, reply, arch_kw, why):
    fake.replies = [reply]
    j = propose(api, reference(api), arch=arch_kw)
    assert j["status"] == "failed" and why in j["error"] and j["result"] is None


def test_nova_no_te_limit_de_canvis(api, fake):
    fake.replies = [arch((16, "gelu"), (4, "x * sigmoid(x)"), (3, "sin(x)"))]
    ref = reference(api)
    j = propose(api, ref, arch={"objective": "new", "base": None})
    assert j["status"] == "done" and "2-8-8-1" not in fake.text() and "Fes com a màxim" not in fake.sent[0]["system"]
    propose(api, ref, arch={"objective": "new", "base": {"label": "mlp-2d", "layers": T(8, 8)}})
    assert "2-8-8-1" in fake.text()


def test_la_ronda_seguent_parteix_de_l_anterior(api, fake):
    ref = reference(api)
    t = train(api, T(8), ref["id"])["result"]
    other = train(api, T(5), ref["id"])["result"]
    fake.replies = [arch((4, "gelu"))]
    j = propose(api, ref, arch={"start": t["id"], "history": [other["id"], "caducat"]})
    assert j["result"]["edits"] == 2 and "2-8-1 (tanh)" in fake.text() and "2-5-1 (tanh)" in fake.text()


def test_un_model_gran_es_pot_canviar_d_arquitectura_pero_no_de_pesos(api):
    ref = reference(api)
    t = train(api, T(1500), ref["id"], size=FREE)["result"]
    save(api, t, ref, "gran")
    r = api.post("/api/models/gran/preview", json={"provider": "claude", "model": "m", "base": "original", "goal": "g"})
    assert r.status_code == 422 and "massa pesos" in r.json()["error"]
    j = wait(api, api.post("/api/models/gran/train", json={"layers": T(4), "size": SIZE, "recipe": RECIPE}))
    a = {"objective": "new", "size": SIZE, "recipe": RECIPE, "max_edits": 2, "reference": j["result"]["id"]}
    r = api.post("/api/models/gran/preview", json={"provider": "claude", "model": "m", "base": "original", "mode": "architecture", "arch": a})
    assert r.status_code == 200, r.text


def test_desar_noms(api):
    ref = reference(api)
    t = train(api, T(4), ref["id"])["result"]
    for bad in ("", "  ", "../x", "a/b", "a\\b", "CON", "con.txt", "x.", "a" * 61, "a?b", "a\n"):
        assert save(api, t, ref, bad).status_code == 422, bad
    assert save(api, t, ref, "MLP-2D").status_code == 409
    assert save(api, t, ref, "Més petita 2.0").status_code == 200
    assert api.get("/api/models/Més petita 2.0").json()["layers"] == T(4)


def test_no_reaprofita_versions_d_un_model_esborrat(api, tmp_path):
    ref = reference(api)
    t = train(api, T(4), ref["id"])["result"]
    (tmp_path / "versions/vella").mkdir()
    (tmp_path / "versions/vella/v1.json").write_text("{}")
    assert save(api, t, ref, "vella").status_code == 409


def test_reinici_abans_de_desar(api, make):
    ref = reference(api)
    t = train(api, T(4), ref["id"])["result"]
    r = save(make(), t, ref)
    assert r.status_code == 409 and "Torna a entrenar" in r.json()["error"]


def test_cancellar_un_entrenament(api):
    j = api.post(f"{M}/train", json={"layers": T(200, 200), "size": FREE, "recipe": {"steps": 100000, "patience": None}}).json()
    time.sleep(0.2)
    t = time.time()
    assert api.post(f"/api/jobs/{j['id']}/cancel").json()["status"] == "cancelled"
    import threading
    while any(x.name.startswith("feina") for x in threading.enumerate()):
        assert time.time() - t < 1
        time.sleep(0.01)


def test_entrenar_una_arquitectura_no_valida(api):
    r = api.post(f"{M}/train", json={"layers": T(9999), "size": SIZE, "recipe": RECIPE})
    assert r.status_code == 422 and "9.999" in r.json()["error"]
    j = train(api, [{"units": 4, "activation": "log(x)"}])
    assert j["status"] == "failed" and "no finits" in j["error"]
