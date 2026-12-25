import json
import re

import httpx
import pytest

from test_app import sse
from test_architecture import T
from weightspace.activations import NAMED
from weightspace.adapters import train_example
from weightspace.arch_rounds import arch_brief
from weightspace.architecture import Size
from weightspace.llm import DEFAULTS, LLM, SCHEMA, SYSTEM, Reply, architecture_task
from weightspace.store import Problem, Workspace, drain
from weightspace.training import Recipe

QUICK = Recipe(seeds=2, steps=60)


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    d = tmp_path_factory.mktemp("w")
    train_example(d / "m.pt")
    return Workspace(d / "m.pt", d / "v")


@pytest.fixture(scope="module")
def ref(w):
    return drain(w.adapter.train(w.adapter.layers, QUICK))


@pytest.fixture(scope="module")
def other(w):
    return drain(w.adapter.train(T(3), QUICK))


@pytest.mark.parametrize("p", DEFAULTS)
def test_la_peticio_de_pesos_no_canvia(p):
    text = json.dumps(LLM(DEFAULTS).body(p, "m", "hola"), ensure_ascii=False)
    assert SYSTEM.replace("MAX_CHANGES", "64") in json.loads(text).get("system", json.loads(text)["messages"][0]["content"])
    assert json.dumps(SCHEMA) in text


@pytest.mark.parametrize("p", DEFAULTS)
def test_la_peticio_d_arquitectura_diu_els_limits(p):
    body = LLM(DEFAULTS).body(p, "m", "hola", task=architecture_task(Size(layers=3, units=17, params=None), 2))
    text = json.dumps(body, ensure_ascii=False)
    assert "3 capes ocultes" in text and "17 neurones" in text and "1.000.000 paràmetres" in text and "2 canvis" in text
    assert all(n in text for n in NAMED) and "softplus" in text and "min" in text and '"units"' in text
    assert "param" not in json.dumps(architecture_task(Size(), None).schema) and "canvis" not in architecture_task(Size(), None).system


def test_millorar_explica_l_arquitectura_i_els_errors(w, ref):
    text = arch_brief(w, "improve", ref, "Objectiu meu")
    assert "2-8-8-1 (tanh, tanh)" in text and "105 paràmetres" in text and "Objectiu meu" in text
    median = ref["runs"][ref["median"]]
    assert f"{median['train_loss']:.4g}" in text and f"{median['loss']:.4g}" in text
    x, y = w.adapter.data["val"]
    wrong = [i for i, p in enumerate(ref["val"]["pred"]) if p != int(y[i])]
    assert wrong and f"({x[wrong[0]][0]:.3f}, {x[wrong[0]][1]:.3f}, {int(y[wrong[0]])})" in text


def test_nova_sense_base_no_ensenya_l_actual(w, ref):
    text = arch_brief(w, "new", ref, "g", base_known=False)
    assert "2-8-8-1" not in text and "tanh" not in text and "105" not in re.findall(r"(\d+) paràmetres", text)
    assert f"{ref['low']}" in text and "superar" in text


def test_nova_amb_base_l_ensenya_com_a_referencia(w, ref):
    text = arch_brief(w, "new", ref, "g", base_known=True)
    assert "2-8-8-1 (tanh, tanh)" in text and "te'n pots allunyar" in text


def test_les_rondes_expliquen_que_s_ha_provat(w, ref, other):
    text = arch_brief(w, "new", ref, "g", best=other, last=other, history=[other], error="massa gran", judge=lambda t: "criteri X")
    assert "2-3-1 (tanh)" in text and "Últim intent" in text and "massa gran" in text and "criteri X" in text
    assert "Arreglats" in text and "Espatllats" in text


@pytest.mark.parametrize("objective,known", [("improve", True), ("new", True), ("new", False)])
def test_no_hi_surten_pesos_ni_prova_ni_entrenament(w, ref, other, objective, known):
    text = arch_brief(w, objective, ref, "g", base_known=known, best=other, last=other, history=[other])
    for s in ("test", "train"):
        assert not any(f"({a:.3f}, {b:.3f}," in text for a, b in w.adapter.data[s][0].tolist())
    assert "weight" not in text and "bias" not in text


def reply(value):
    return Reply(value if isinstance(value, str) else json.dumps(value), None, None)


def test_llegeix_una_arquitectura():
    out = reply({"summary": "s", "layers": [{"units": 4, "activation": "gelu", "reason": "r" * 900}]}).architecture()
    assert out["summary"] == "s" and out["layers"][0]["units"] == 4 and len(out["layers"][0]["reason"]) == 300
    assert reply({"summary": "s", "layers": []}).architecture()["layers"] == []


@pytest.mark.parametrize("bad", ["no", [], {"layers": 3}, {"summary": "s"}, {"layers": ["x"]}])
def test_respostes_no_valides(bad):
    with pytest.raises(Problem):
        reply(bad).architecture()


def test_una_arquitectura_tallada_no_parla_de_canvis_de_pesos(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "clau-de-prova")
    llm = LLM(DEFAULTS, httpx.MockTransport(lambda r: sse("{", "max_tokens")))
    p = DEFAULTS[0]
    error = llm.ask(p, llm.body(p, "m", "hola", task=architecture_task(Size(), None))).error
    with pytest.raises(Problem) as e:
        Reply("", None, error).architecture()
    assert "max_tokens" in e.value.message and "més tokens màxims" in e.value.message
    assert "millora" not in e.value.message and "canvis per proposta" not in e.value.message
