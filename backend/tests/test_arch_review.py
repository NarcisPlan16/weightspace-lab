"""Casos que va trobar la revisió de les arquitectures."""
import json

import pytest
import torch

from test_app import wait
from test_arch_api import M, SIZE, api, arch, ask, fake, make, propose, reference, save, train  # noqa: F401
from test_arch_run import auto, finish, go
from test_architecture import T
from weightspace.activations import canonical, resolve
from weightspace.adapters import MLP2D
from weightspace.architecture import CEILING, Size, check
from weightspace.llm import Reply
from weightspace.problem import Problem
from weightspace.training import Recipe


def log_model(c, name="amb-log"):
    ref = reference(c)
    t = train(c, [{"units": 3, "activation": "log(x+8)"}], ref["id"])["result"]
    assert save(c, t, ref, name).status_code == 200
    return f"/api/models/{name}"


@pytest.mark.parametrize("value", [6, 60, -60])
def test_un_pes_que_dona_valors_no_finits_s_explica(api, value):
    url = log_model(api)
    change = {"param": "capa1.weight", "index": [0, 0], "after": value, "author": "manual"}
    j = wait(api, api.post(f"{url}/evaluate", json={"base": "original", "changes": [change]}))
    assert j["status"] == "failed" and "no finits" in j["error"]


def test_una_millora_amb_valors_no_finits_es_una_ronda_no_valida(api, fake):
    url = log_model(api)
    fake.replies = [{"summary": "s", "changes": [{"param": "capa1.weight", "index": [0, 0], "value": 60, "reason": "r"}]}]
    r = api.post(f"{url}/preview", json={"provider": "claude", "model": "m", "base": "original",
                                         "auto": {"criteria": [{"metric": "accuracy", "target": 100}], "limits": {"rounds": 9}}})
    run = finish(api, go(api, r))
    assert run["reason"] == "invalid" and "no finits" in run["rounds"][0]["error"]


def test_nova_sense_base_no_diu_la_mida_de_l_actual(api, fake):
    ref = reference(api)
    text = auto(api, ref, [("accuracy", 100), ("params", 40)], arch_kw={"objective": "new"}).json()["request"]["messages"][0]["content"]
    assert "105" not in text and "Paràmetres ≤ 40" in text and "no es compleix" in text
    known = auto(api, ref, [("accuracy", 100), ("params", 40)]).json()["request"]["messages"][0]["content"]
    assert "Paràmetres: 105" in known


def test_un_model_refet_amb_el_mateix_nom(api, tmp_path):
    ref = reference(api)
    a, b = (train(api, T(n), ref["id"])["result"] for n in (3, 5))
    save(api, a, ref)
    assert api.get("/api/models/compacta").json()["layers"] == T(3)
    (tmp_path / "models/compacta.pt").unlink()
    assert save(api, b, ref).status_code == 200
    assert api.get("/api/models/compacta").json()["layers"] == T(5)


def test_text_que_no_es_pot_escriure_en_utf8(api, fake):
    ref = reference(api)
    raw = '{"summary": "a\\ud83d", "layers": [{"units": 4, "activation": "tanh", "reason": "b\\ud83d"}]}'
    fake.replies = [raw]
    j = propose(api, ref, arch={"objective": "new"})
    assert j["status"] == "done" and j["result"]["layers"][0]["reason"] == "b?"
    out = Reply('{"summary": "\\ud83d", "changes": [{"param": "p", "index": [0], "value": 1, "reason": "\\ud83d"}]}', None, None).proposal()
    json.dumps(out, ensure_ascii=False).encode()


def test_text_trencat_dins_d_un_nom(api, fake):
    ref = reference(api)
    fake.replies = ['{"summary": "s", "layers": [{"units": 4, "activation": "\\ud83d", "reason": "r"}]}']
    assert "activació" in propose(api, ref, arch={"objective": "new"})["error"]
    fake.replies = ['{"summary": "s", "changes": [{"param": "\\ud83d", "index": [0], "value": 1, "reason": "r"}]}']
    r = api.post(f"{M}/preview", json={"provider": "claude", "model": "m", "base": "original", "goal": "g"})
    assert "paràmetre" in wait(api, api.post(f"/api/previews/{r.json()['id']}/send"))["error"]


def test_neurones_desmesurades():
    for n in (CEILING + 1, 10**4299):
        with pytest.raises(Problem):
            check(T(n, n), Size(layers=None, units=None, params=None))


def test_la_base_ha_de_complir_la_mida_i_ser_la_referencia(api):
    ref = reference(api, T(50))
    small = {"objective": "new", "size": {**SIZE, "units": 4}, "base": {"label": "b", "layers": T(50)}}
    assert ask(api, ref, arch=small).status_code == 422
    other = {"objective": "new", "base": {"label": "b", "layers": T(9)}}
    assert ask(api, ref, arch=other).status_code == 409


@pytest.mark.parametrize("bad", ["x # hola", "(x # c\n + 1)", "x + \\\n 1"])
def test_formules_amb_comentaris(bad):
    with pytest.raises(Problem):
        canonical(bad)


def test_una_formula_en_dues_linies_es_llegeix_igual():
    s = canonical("(x\n + 1)")
    assert s == "(x + 1)" and torch.equal(resolve(s)(torch.ones(1)), torch.full((1,), 2.0))


@pytest.mark.parametrize("name", ["COM¹", "lpt³", "com².x"])
def test_noms_reservats_amb_superindex(api, name):
    ref = reference(api)
    assert save(api, train(api, T(4), ref["id"])["result"], ref, name).status_code == 422


def test_una_xarxa_gran_es_pot_aturar_a_cada_pas(tmp_path):
    from weightspace.adapters import train_example
    train_example(tmp_path / "m.pt")
    steps = MLP2D.load(tmp_path / "m.pt").train(T(240_000), Recipe(seeds=1, steps=10))
    assert next(steps) < 0.5  # Sense esperar els deu passos.
