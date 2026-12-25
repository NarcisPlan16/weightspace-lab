import pytest
import torch

from weightspace.adapters import MLP2D, train_example
from weightspace.architecture import CEILING, Size, check, describe, edits, params, signature
from weightspace.store import Problem, drain


def T(*units):
    return [{"units": n, "activation": "tanh"} for n in units]


def test_parameters():
    assert [params(x) for x in (T(), T(2), T(4), T(8, 8), T(16, 16), T(32, 32, 32))] == [3, 9, 17, 105, 337, 2241]


def test_edits():
    assert edits(T(8, 8), T(8, 8)) == 0 and edits(T(8, 8), T(8)) == 1 and edits(T(), T(4)) == 1
    assert edits(T(8, 8), [{"units": 16, "activation": "gelu"}, *T(8)]) == 2
    assert edits(T(8, 16), T(4, 8, 16)) == 1


@pytest.mark.parametrize("bad,size", [
    (T(0), Size()), (T(300), Size()), (T(*[2] * 9), Size()), (T(100, 100), Size()), (T(True), Size()), (T(2.5), Size()),
    (T(2000, 2000), Size(layers=None, units=None, params=None)), ("x", Size()), ([3], Size()),
    ([{"units": 4}], Size()), ([{"units": 4, "activation": "softmax"}], Size())])
def test_limits(bad, size):
    with pytest.raises(Problem) as e:
        check(bad, size)
    assert e.value.status == 422


def test_an_empty_field_does_not_limit():
    assert params(check(T(300), Size(units=None))) == 1201 and CEILING == 1_000_000


def test_normalizes_and_compares():
    a = check([{"units": 4, "activation": "GELU", "reason": "r"}], Size())
    assert a == [{"units": 4, "activation": "gelu", "reason": "r"}]
    assert signature(a) == signature([{"units": 4, "activation": "gelu"}]) != signature(T(4))
    assert signature([{"units": 4, "activation": "x * 2"}]) == signature([{"units": 4, "activation": "x*2"}])
    assert describe(T(8, 8)) == "2-8-8-1 (tanh, tanh)" and describe([]) == "2-1 (sense capes ocultes)"


@pytest.fixture
def path(tmp_path):
    train_example(tmp_path / "m.pt")
    return tmp_path / "m.pt"


def test_old_and_new_format(path, tmp_path):
    before = path.read_bytes()
    old = MLP2D.load(path)
    assert old.layers == T(8, 8) and old.origin is None and path.read_bytes() == before
    torch.save(old.with_network(old.layers, old.state, "nota", {"a": 1}), tmp_path / "n.pt")
    new = MLP2D.load(tmp_path / "n.pt")
    assert new.layers == old.layers and new.note == "nota" and new.origin == {"a": 1}
    assert drain(new.evaluate(new.state, "val")) == drain(old.evaluate(old.state, "val"))


def test_one_activation_per_layer(path):
    old = MLP2D.load(path)
    m = MLP2D(old.with_network([{"units": 8, "activation": "relu"}, {"units": 8, "activation": "x * 2"}], old.state, "", None))
    x = old.data["val"][0]
    s = m.state
    h = torch.relu(x @ s["capa1.weight"].T + s["capa1.bias"])
    h = 2 * (h @ s["capa2.weight"].T + s["capa2.bias"])
    assert torch.allclose(m._forward(s, x), torch.sigmoid(h @ s["capa3.weight"].T + s["capa3.bias"]).squeeze(-1))
    assert [x["activation"] for x in m.structure()["layers"]] == ["relu", "x * 2", "sigmoid"]


def test_no_hidden_layers(path):
    old = MLP2D.load(path)
    m = MLP2D(old.with_network([], {"capa1.weight": torch.ones(1, 2), "capa1.bias": torch.zeros(1)}, "", None))
    layers = m.structure()["layers"]
    assert [x["name"] for x in layers] == ["Sortida"] and m.structure()["params"] == 3
    assert drain(m.evaluate(m.state, "val"))["total"] == 200
