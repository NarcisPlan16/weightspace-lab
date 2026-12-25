import pytest
import torch
from pydantic import ValidationError

from test_architecture import T
from weightspace.adapters import MLP2D, train_example
from weightspace.store import Problem, drain
from weightspace.training import Recipe, sign_test, verdict

QUICK = Recipe(seeds=2, steps=60)


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    p = tmp_path_factory.mktemp("m") / "m.pt"
    train_example(p)
    return MLP2D.load(p)


def test_reentrenar_ja_millora(example):
    r = drain(example.train(T(8, 8), Recipe()))
    base = drain(example.evaluate(example.state, "val"))
    assert r["low"] > base["correct"] and len(r["runs"]) == 5 and r["high"] >= r["low"]
    assert r["params"] == 105 and r["layers"] == T(8, 8)


def test_es_reproduible(example):
    torch.manual_seed(1)
    a = drain(example.train(T(4), QUICK))
    torch.manual_seed(2)
    b = drain(example.train(T(4), QUICK))
    assert a["runs"] == b["runs"] and all(torch.equal(a["state"][k], b["state"][k]) for k in a["state"])


@pytest.mark.parametrize("seeds,place", [(3, 1), (4, 1), (1, 0)])
def test_mediana(example, seeds, place):
    r = drain(example.train(T(2), Recipe(seeds=seeds, steps=30)))
    losses = [x["loss"] for x in r["runs"]]
    assert losses[r["median"]] == sorted(losses)[place]
    assert r["val"]["loss"] == pytest.approx(losses[r["median"]], abs=1e-5)
    assert r["val"]["correct"] == r["runs"][r["median"]]["correct"]


def test_para_sola(example):
    r = drain(example.train(T(16, 16), Recipe(seeds=1, patience=20)))
    assert r["runs"][0]["step"] < 1000


def test_pot_mirar_els_encerts(example):
    r = drain(example.train(T(8, 8), Recipe(seeds=1, watch="accuracy", patience=50)))
    assert r["low"] > 150


def test_sense_parada_fa_servir_tots_els_punts(example):
    assert [x["step"] for x in drain(example.train(T(2), Recipe(seeds=2, steps=35, patience=None)))["runs"]] == [35, 35]
    a = drain(example.train(T(2), Recipe(seeds=1, steps=30, patience=None, held=20)))
    b = drain(example.train(T(2), Recipe(seeds=1, steps=30, patience=None, held=200)))
    assert a["runs"] == b["runs"]
    c = drain(example.train(T(2), Recipe(seeds=1, steps=30, held=200)))
    assert c["runs"] != a["runs"]


@pytest.mark.parametrize("act", ["log(x)", "x / (x - x)", "exp(exp(exp(x*9)))"])
def test_valors_no_finits(example, act):
    with pytest.raises(Problem) as e:
        drain(example.train([{"units": 4, "activation": act}], Recipe(seeds=1, steps=20)))
    assert "no finits" in e.value.message


def test_una_activacio_sense_gradient_no_peta(example):
    # hardshrink val zero en tot un interval: s'entrena malament, però és vàlida.
    assert drain(example.train([{"units": 2, "activation": "hardshrink"}], QUICK))["val"]["total"] == 200


def test_la_validacio_i_la_prova_no_hi_intervenen(tmp_path):
    train_example(tmp_path / "m.pt")
    m = MLP2D.load(tmp_path / "m.pt")
    one = Recipe(seeds=1, steps=60)
    a = drain(m.train(T(4), one))["state"]
    for k in ("val", "test"):
        x, y = m.data[k]
        m.data[k] = (x + 1, 1 - y)
    b = drain(m.train(T(4), one))["state"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_sense_dades_d_entrenament(tmp_path):
    train_example(tmp_path / "m.pt")
    m = MLP2D.load(tmp_path / "m.pt")
    del m.data["train"]
    with pytest.raises(Problem):
        drain(m.train(T(4), QUICK))


def test_dona_progres_sovint(example):
    ticks = list(example.train(T(4), QUICK))
    assert len(ticks) >= 12 and ticks == sorted(ticks) and 0 <= ticks[0] and ticks[-1] <= 1


@pytest.mark.parametrize("bad", [{"seeds": 0}, {"seeds": 21}, {"steps": 0}, {"steps": 100001}, {"held": 19}, {"held": 201},
                                 {"patience": 0}, {"delta": -1}, {"watch": "res"}])
def test_receptes_no_valides(bad):
    with pytest.raises(ValidationError):
        Recipe(**bad)


@pytest.mark.parametrize("fixed,broken,p", [(6, 0, 0.03125), (5, 0, 0.0625), (0, 0, 1.0), (0, 6, 0.03125), (3, 3, 1.0)])
def test_prova_de_signes(fixed, broken, p):
    assert sign_test(fixed, broken) == pytest.approx(p)


def fake(low, high, pred, seeds=5):
    return {"low": low, "high": high, "runs": [{}] * seeds, "val": {"pred": pred}}


def test_veredicte():
    y = [1] * 20
    good, bad = fake(18, 20, [1] * 20), fake(8, 10, [1] * 10 + [0] * 10)
    v = verdict(good, bad, y)
    assert v["kind"] == "better" and (v["fixed"], v["broken"]) == (10, 0)
    assert verdict(bad, good, y)["kind"] == "worse"
    assert verdict(good, fake(8, 18, bad["val"]["pred"]), y)["kind"] == "tie"  # Els rangs se solapen.
    near = fake(15, 17, [1] * 15 + [0] * 5)
    assert verdict(good, near, y)["kind"] == "tie"  # Cinc punts poden ser atzar.
    assert verdict(good, fake(8, 10, bad["val"]["pred"], seeds=1), y)["kind"] is None
