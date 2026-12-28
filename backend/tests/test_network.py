import pytest
import torch

from weightspace.card import LayerCard, Network
from weightspace.network import Chain
from weightspace.problem import Problem


def chain(*activations):
    return Chain(Network(kind="layers", layers=[LayerCard(type="linear", params=f"enc.{i}", activation=a)
                                                for i, a in enumerate(activations)]))


def state(*sizes):
    g = torch.Generator().manual_seed(1)
    out = {}
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        out[f"enc.{i}.weight"], out[f"enc.{i}.bias"] = torch.randn(b, a, generator=g), torch.randn(b, generator=g)
    return out


def test_runs_the_layers_one_after_another():
    net, s, x = chain("relu", "x * 2", "sigmoid"), state(3, 4, 5, 2), torch.randn(6, 3)
    a = torch.relu(x @ s["enc.0.weight"].T + s["enc.0.bias"])
    b = (a @ s["enc.1.weight"].T + s["enc.1.bias"]) * 2
    z = b @ s["enc.2.weight"].T + s["enc.2.bias"]
    assert torch.equal(net.logits(s, x), z) and torch.equal(net.forward(s, x), torch.sigmoid(z))
    assert torch.equal(net.activations(s, "enc.0", x), a) and torch.equal(net.activations(s, "enc.1", x), b)
    assert torch.equal(net.activations(s, "enc.2", x), torch.sigmoid(z))
    assert torch.equal(net.logits_from(s, "enc.0", a), z) and torch.equal(net.logits_from(s, "enc.1", b), z)


def test_without_an_activation_the_output_goes_through():
    s, x = state(2, 3), torch.randn(4, 2)
    assert torch.equal(chain("").forward(s, x), x @ s["enc.0.weight"].T + s["enc.0.bias"])


def test_structure_takes_the_shapes_from_the_tensors():
    layers = chain("tanh", "").structure(state(3, 4, 2))
    assert [(x["id"], x["type"], x["inputs"], x["outputs"], x["activation"], x["size"]) for x in layers] == [
        ("enc.0", "Linear", 3, 4, "tanh", 16), ("enc.1", "Linear", 4, 2, "identity", 10)]
    assert layers[0]["params"] == [{"name": "enc.0.weight", "role": "weight", "shape": [4, 3]},
                                   {"name": "enc.0.bias", "role": "bias", "shape": [4]}]
    assert [x["name"] for x in layers] == ["Capa 1", "Sortida"]


@pytest.mark.parametrize("kind", ["activation", "normalization", "dropout"])
def test_other_layer_types_are_not_computed_yet(kind):
    with pytest.raises(Problem) as e:
        Chain(Network(kind="layers", layers=[LayerCard(type=kind)]))
    assert e.value.status == 422 and f"“{kind}”" in e.value.en and f"«{kind}»" in e.value.ca


def test_python_networks_are_not_run_yet():
    with pytest.raises(Problem) as e:
        Chain(Network(kind="python", entry="network.py:build"))
    assert "Python" in e.value.en
