import threading
import time

import pytest

from test_arch_api import FREE, M, RECIPE, SIZE, api, arch, ask, fake, make, reference, save, train  # noqa: F401
from test_architecture import T
from weightspace.arch_rounds import simplest, tied
from weightspace.architecture import operations, params


def auto(c, ref, criteria=(("accuracy", 100),), limits=None, arch_kw=None, **kw):
    return ask(c, ref, arch=arch_kw or {}, auto={"criteria": [{"metric": m, "target": t} for m, t in criteria],
                                                 "limits": {"rounds": 3, **(limits or {})}, **kw.pop("auto", {})}, **kw)


def go(c, r):
    assert r.status_code == 200, r.text
    s = c.post(f"/api/previews/{r.json()['id']}/start")
    assert s.status_code == 200, s.text
    return s.json()


def finish(c, run):
    for _ in range(3000):
        run = c.get(f"/api/runs/{run['id']}").json()
        if run["status"] != "running":
            return run
        time.sleep(0.01)
    raise AssertionError("no acaba")


def idle(prefix="iteració"):
    t = time.time()
    while any(x.name.startswith(prefix) for x in threading.enumerate()):
        assert time.time() - t < 1
        time.sleep(0.01)


def test_s_atura_quan_es_compleixen_precisio_i_parametres(api, fake):
    ref = reference(api)
    fake.replies = [arch((12, "tanh")), arch((4, "tanh"))]
    r = auto(api, ref, [("accuracy", 50), ("params", 40)], arch_kw={"objective": "new"}, goal="Indicació meva")
    run = finish(api, go(api, r))
    assert run["reason"] == "target" and run["mode"] == "architecture" and run["best"] == 2 and len(run["rounds"]) == 2
    assert fake.sent[0] == r.json()["request"] and "Indicació meva" in fake.text(0) and "2-12-1 (tanh)" in fake.text(1)
    assert "Paràmetres ≤ 40" in fake.text(0) and "2-8-8-1" not in fake.text(1)
    t = run["rounds"][1]["trained"]
    assert t["params"] == 17 and {s["id"]: s["value"] for s in run["rounds"][1]["scores"]}["params"] == 17
    assert t["verdict"] is not None and t["layers"][0]["units"] == 4
    assert save(api, t, ref, proposals=[x["proposal"]["id"] for x in run["rounds"]]).status_code == 200
    assert len(api.get("/api/models/compacta").json()["origin"]["proposals"]) == 2


def test_a_igualtat_guanya_la_mes_petita(api, fake):
    # Una activació que sempre val zero fa que totes les amplades donin els mateixos encerts.
    zero = "x * 0"
    ref = reference(api, [{"units": 9, "activation": zero}])
    fake.replies = [arch((20, zero)), arch((3, zero)), arch((5, zero))]
    run = finish(api, go(api, auto(api, ref, arch_kw={"objective": "new", "base": {"label": "b", "layers": [{"units": 9, "activation": zero}]}})))
    assert len({r["trained"]["val"]["correct"] for r in run["rounds"]}) == 1 and run["best"] == 2


def test_millora_compta_els_canvis_des_de_la_millor(api, fake):
    ref = reference(api, T(9, 9, 9))
    # La segona té 2 canvis respecte de la primera, però 4 respecte de la referència.
    fake.replies = [arch((8, "tanh"), (9, "tanh")), arch((8, "tanh"), (9, "tanh"), (5, "gelu"), (5, "gelu"))]
    run = finish(api, go(api, auto(api, ref, limits={"rounds": 2}, arch_kw={"recipe": RECIPE})))
    assert run["rounds"][0]["error"] is None and run["best"] == 1
    assert run["rounds"][1]["error"] is None, run["rounds"][1]["error"]
    assert "Arquitectura de la qual has de partir:\n2-8-9-1" in fake.text(1)


def test_repetides_i_no_valides_compten_i_s_expliquen(api, fake):
    ref = reference(api)
    fake.replies = [arch((4, "tanh"), (8, "tanh")), arch((4, "tanh"), (8, "tanh")), "no és json"]
    run = finish(api, go(api, auto(api, ref, limits={"rounds": 9, "invalid": 2})))
    assert run["reason"] == "invalid" and len(run["rounds"]) == 3
    assert "ja s'ha provat" in run["rounds"][1]["error"] and "ja s'ha provat" in fake.text(2)


LONG = {"seeds": 2, "steps": 100000, "patience": None}


def long_reference(c, monkeypatch):
    """Una referència amb la recepta llarga sense haver-la d'entrenar."""
    from weightspace.adapters import MLP2D
    real = MLP2D.train

    def quick(self, layers, recipe):
        short = recipe.model_copy(update={"steps": 40}) if len(layers) < 3 else recipe
        return real(self, layers, short)

    monkeypatch.setattr(MLP2D, "train", quick)
    return reference(c, recipe=LONG)


def test_atura_interromp_l_entrenament(api, fake, monkeypatch):
    ref = long_reference(api, monkeypatch)
    fake.replies = [arch((8, "tanh")), arch((60, "tanh"), (60, "tanh"), (60, "tanh"))]
    kw = {"objective": "new", "recipe": LONG, "size": FREE}
    run = go(api, auto(api, ref, arch_kw=kw))
    while len(fake.sent) < 2:
        time.sleep(0.01)
    time.sleep(0.3)
    out = api.post(f"/api/runs/{run['id']}/stop").json()
    assert out["reason"] == "stopped" and out["total"] == 1
    idle()
    assert api.get(f"/api/runs/{run['id']}").json()["total"] == 1


def test_el_temps_interromp_l_entrenament(api, fake, monkeypatch):
    ref = long_reference(api, monkeypatch)
    fake.replies = [arch((8, "tanh")), arch((60, "tanh"), (60, "tanh"), (60, "tanh"))]
    t = time.time()
    run = finish(api, go(api, auto(api, ref, limits={"seconds": 2}, arch_kw={"objective": "new", "recipe": LONG, "size": FREE})))
    assert run["reason"] == "time" and time.time() - t < 3 and len(run["rounds"]) == 1


def test_la_millor_no_caduca(api, fake):
    one = {"seeds": 1, "steps": 5}
    ref = reference(api, recipe=one)
    fake.replies = [arch((8, "tanh"), (8, "relu")), *(arch((n, "x * 0")) for n in range(1, 120))]
    run = finish(api, go(api, auto(api, ref, [("params", 1), ("loss", 0)], limits={"rounds": 120},
                                   arch_kw={"objective": "new", "recipe": one})))
    assert len(run["rounds"]) == 120
    best = next(r for r in run["rounds"] if r["n"] == run["best"])
    assert save(api, best["trained"], ref).status_code == 200


def test_una_sola_execucio_per_model(api, fake):
    ref = reference(api)
    fake.delay = 0.3
    run = go(api, auto(api, ref))
    assert auto(api, ref).status_code == 409
    weights = api.post(f"{M}/preview", json={"provider": "claude", "model": "m", "base": "original",
                                             "auto": {"criteria": [{"metric": "accuracy", "target": 100}], "limits": {"rounds": 1}}})
    assert weights.status_code == 409
    api.post(f"/api/runs/{run['id']}/stop")


def test_el_cost_tambe_s_hi_controla(api, fake):
    ref = reference(api)
    r = auto(api, ref, limits={"usd": 0.01}, auto={"price": {"input": 4, "output": 20}})
    assert r.status_code == 422 and "cost" in r.json()["error"]


def test_parametres_no_es_un_criteri_de_pesos(api):
    r = api.post(f"{M}/preview", json={"provider": "claude", "model": "m", "base": "original",
                                       "auto": {"criteria": [{"metric": "params", "target": 40}], "limits": {"rounds": 1}}})
    assert r.status_code == 422


def test_la_vista_porta_la_referencia_nomes_el_primer_cop(api):
    ref = reference(api)
    run = finish(api, go(api, auto(api, ref, arch_kw={"objective": "new", "base": {"label": "b", "layers": T(8, 8)}}, limits={"rounds": 1})))
    assert run["reference"]["id"] == ref["id"] and run["objective"] == "new" and run["base_arch"]["label"] == "b"
    assert "reference" not in api.get(f"/api/runs/{run['id']}?since=1").json()


# Quina és la millor: entre les que empaten, la més petita.

def net(name, value, units, low=None, wrong=(), loss=0.1):
    pred = [0 if i in wrong else 1 for i in range(40)]
    return {"name": name, "layers": T(*units), "params": params(T(*units)), "low": low or value, "high": value, "value": value,
            "runs": [{"loss": loss}, {"loss": loss + 0.01}], "val": {"pred": pred}}


def best(*nets, metric="accuracy", y=(1,) * 40):
    return simplest(list(nets), lambda t: t["value"], lambda a, b: tied(a, b, metric, list(y)))["name"]


def test_entre_les_que_empaten_guanya_la_mes_petita():
    big, small = net("gran", 40, (8, 8)), net("petita", 39, (4,), wrong=(1,), low=38)
    assert best(big, small) == best(small, big) == "petita"  # Un punt de diferència pot ser atzar.


def test_una_de_clarament_pitjor_no_guanya_per_petita():
    big, bad = net("gran", 40, (8, 8)), net("dolenta", 30, (2,), wrong=range(10))
    assert best(big, bad) == "gran"


def test_no_es_baixa_d_empat_en_empat():
    # La mitjana empata amb la gran i la petita amb la mitjana, però la petita no empata amb la gran.
    a, b, c = net("gran", 40, (8, 8)), net("mitjana", 36, (5,), wrong=range(4)), net("petita", 32, (2,), wrong=range(8))
    assert best(a, b, c) == best(c, b, a) == "mitjana"


def test_mateixos_parametres_guanya_la_de_menys_capes():
    deep, flat = net("fonda", 40, (3, 2)), net("plana", 40, (5,))
    flat["params"] = deep["params"]
    assert best(deep, flat) == "plana"


def test_amb_una_sola_llavor_mana_la_metrica():
    big, small = net("gran", 40, (8, 8)), net("petita", 39, (4,), wrong=(1,))
    big["runs"] = small["runs"] = [{"loss": 0.1}]
    assert best(big, small) == "gran"


def test_l_empat_te_en_compte_la_metrica_principal():
    good, small = net("bona", -0.1, (8, 8)), net("petita", -0.5, (4,), loss=0.5)
    assert best(good, small, metric="accuracy") == "petita" and best(good, small, metric="loss") == "bona"
    # Vuit errors nous d'una classe, compensats amb vuit de l'altra: els encerts empaten i els de la classe 0, no.
    y = [0] * 20 + [1] * 20
    good, small = net("bona", 100, (8, 8)), net("petita", 60, (4,))
    good["val"]["pred"], small["val"]["pred"] = [0] * 20 + [0] * 8 + [1] * 12, [1] * 8 + [0] * 12 + [1] * 20
    good["low"] = small["low"] = 32
    good["high"] = small["high"] = 32
    assert best(good, small, metric="accuracy", y=y) == "petita" and best(good, small, metric="recall0", y=y) == "bona"


def test_en_automatic_una_de_petita_que_empata_es_la_millor(api, fake):
    full = {"seeds": 5, "steps": 3000}
    ref = reference(api, recipe=full)
    fake.replies = [arch((4, "tanh")), arch((16, "tanh"), (16, "gelu"))]
    run = finish(api, go(api, auto(api, ref, limits={"rounds": 2}, arch_kw={"objective": "new", "recipe": full})))
    small = run["rounds"][0]["trained"]
    assert small["verdict"]["kind"] == "tie" and small["val"]["correct"] <= ref["val"]["correct"]
    assert run["best"] == 1


def test_complir_la_fita_passa_davant_de_ser_petita(api, fake):
    full = {"seeds": 5, "steps": 3000}
    ref = reference(api, T(2), recipe=full)
    small, big = (train(api, x, ref["id"], recipe=full)["result"]["val"]["correct"] / 2 for x in (T(4), T(8, 8)))
    assert small < big
    fake.replies = [arch((4, "tanh")), arch((8, "tanh"), (8, "tanh"))]
    run = finish(api, go(api, auto(api, ref, [("accuracy", big)], arch_kw={"objective": "new", "recipe": full})))
    assert run["reason"] == "target" and run["best"] == 2


# Simplificar: mantenir el rendiment de la referència amb una xarxa més petita o més barata.

def test_les_operacions_compten_pesos_biaixos_i_activacions():
    assert operations([]) == 4 + 1  # 2 productes, 2 sumes i la sigmoide de la sortida.
    assert operations(T(4)) == (16 + 4) + (8 + 1)
    # Una fórmula costa tant com les operacions que té: si no, amagaria el cost dins de l'activació.
    assert operations([{"units": 4, "activation": "x * sigmoid(1.5 * x)"}]) == (16 + 4 * 3) + (8 + 1)


def test_les_metriques_de_simplificar_es_comparen_amb_la_referencia(api, fake):
    ref = reference(api)
    fake.replies = [arch((4, "tanh")), arch((20, "tanh"), (20, "tanh"))]
    run = finish(api, go(api, auto(api, ref, [("params_cut", 100), ("ops_cut", 100), ("drop", 0)], limits={"rounds": 2},
                                   arch_kw={"objective": "new"})))
    for r in run["rounds"]:
        t, s = r["trained"], {x["id"]: x["value"] for x in r["scores"]}
        mean = lambda n: sum(x["correct"] for x in n["runs"]) / len(n["runs"])
        assert s["params_cut"] == pytest.approx(100 - 100 * t["params"] / 105)
        assert s["ops_cut"] == pytest.approx(100 - 100 * operations(t["layers"]) / operations(T(8, 8)))
        assert s["drop"] == pytest.approx(max(0, (mean(ref) - mean(t)) / 2))
    assert run["rounds"][1]["scores"][0]["value"] < 0 and not run["rounds"][1]["scores"][0]["ok"]


def test_simplificar_s_atura_amb_una_de_mes_petita_que_rendeix_igual(api, fake):
    full = {"seeds": 5, "steps": 3000}
    ref = reference(api, recipe=full)
    # Sense capes ocultes és la més petita, però perd massa precisió: no pot guanyar.
    fake.replies = [arch(), arch((8, "tanh"), (7, "tanh")), arch((4, "tanh"))]
    run = finish(api, go(api, auto(api, ref, [("params_cut", 50), ("drop", 1)], arch_kw={"objective": "new", "recipe": full})))
    assert "Reducció de paràmetres ≥ 50 %" in fake.text(0) and "Precisió perduda respecte de la referència ≤ 1 p. p." in fake.text(0)
    first = {s["id"]: s["ok"] for s in run["rounds"][0]["scores"]}
    assert first == {"params_cut": True, "drop": False}
    assert run["reason"] == "target" and run["best"] == 3


def test_si_cap_no_mante_el_rendiment_es_queda_la_referencia(api, fake):
    full = {"seeds": 5, "steps": 3000}
    ref = reference(api, recipe=full)
    fake.replies = [arch(), arch((1, "tanh"))]
    run = finish(api, go(api, auto(api, ref, [("ops_cut", 50), ("drop", 1)], limits={"rounds": 2}, arch_kw={"objective": "new", "recipe": full})))
    assert run["reason"] == "rounds" and run["best"] is None


def test_en_simplificar_mana_la_reduccio_i_no_l_empat():
    # Si es mira el cost, no guanya la de menys paràmetres.
    cheap, small = net("barata", 60, (5,)), net("petita", 50, (4,))
    assert best(cheap, small, metric="ops_cut") == "barata"


def test_les_metriques_de_simplificar_no_son_de_pesos(api):
    for m in ("params_cut", "ops_cut", "drop"):
        assert api.post(f"{M}/preview", json={"provider": "claude", "model": "m", "base": "original",
                                              "auto": {"criteria": [{"metric": m, "target": 1}], "limits": {"rounds": 1}}}).status_code == 422
