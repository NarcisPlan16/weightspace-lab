import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from weightspace.adapters import MLP2D
from weightspace.card import Card, LayerCard, Network
from weightspace.network import Net, can_run, explained, load_module
from weightspace.problem import Problem
from weightspace.recognise import layers_of
from weightspace.weights import MEMORIES, Weights

EXAMPLE = Path(__file__).parents[1] / "weightspace/examples/mlp-2d.pt"


def layers(*items, **more):
    return asdict(Network(kind="layers", layers=[LayerCard(**x) for x in items], **more))


def linear(p, activation=""):
    return {"type": "linear", "params": p, "activation": activation}


def norm(p):
    return {"type": "normalization", "params": p}


def split(module):
    """State and buffers of a module, each tensor once, as a file of weights gives them."""
    all_ = dict(module.state_dict(keep_vars=True))
    seen, state, buffers, aliases = {}, {}, {}, {}
    for n, t in all_.items():
        if id(t) in seen:
            aliases[n] = seen[id(t)]
            continue
        seen[id(t)] = n
        (buffers if n.rsplit(".", 1)[-1] in MEMORIES else state)[n] = t.detach().clone()
    return state, buffers, aliases


def mlp():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Dropout(), nn.Linear(8, 6), nn.LayerNorm(6),
                          nn.Tanh(), nn.Linear(6, 2))
    model.train()
    model(torch.randn(32, 4) * 3 + 1)
    return model.eval()


MLP = layers(linear("0"), norm("1"), {"type": "activation", "activation": "relu"}, {"type": "dropout"}, linear("4"), norm("5"),
             {"type": "activation", "activation": "tanh"}, linear("7"))


def test_layers_are_computed_like_the_module():
    model, x = mlp(), torch.randn(5, 4)
    state, buffers, _ = split(model)
    net = Net(MLP, state, buffers, None)
    before = {n: t.clone() for n, t in {**state, **buffers}.items()}
    with torch.no_grad():
        assert torch.allclose(net.check(x), model(x)) and torch.allclose(net.forward(state, x), model(x))
        assert net.ids == ["0", "1", "4", "5", "7"] and net.shape() == [4]
        assert torch.allclose(net.activations(state, "0", x), model[0](x))
        assert torch.allclose(net.activations(state, "1", x), model[:3](x))  # With the activation that follows.
        assert torch.allclose(net.activations(state, "5", x), model[:7](x))
    assert all(torch.equal(t, before[n]) for n, t in {**state, **buffers}.items())


def test_half_precision_and_extra_dimensions():
    model = nn.Linear(3, 2)
    state = {"weight": model.weight.detach().half(), "bias": model.bias.detach().half()}
    net, x = Net(layers(linear("(root)")), state, {}, None), torch.randn(4, 5, 3)
    want = F.linear(x, state["weight"].float(), state["bias"].float())
    assert torch.allclose(net.forward(state, x), want)
    assert torch.allclose(net.activations(state, "(root)", x), want.mean(1))


def test_influence_of_the_example_equals_that_of_the_2d_mlp():
    old = MLP2D.load(EXAMPLE)
    net = Net(asdict(old.card.network), old.state, {}, None)
    x, y = old.evaluation.mistakes(lambda x: old.chain.forward(old.state, x).squeeze(-1))
    assert len(x)
    loss = lambda out: F.binary_cross_entropy(out.squeeze(-1), y.float(), reduction="sum")  # noqa: E731
    for layer in old.chain.ids[:-1]:
        assert torch.allclose(net.influence(old.state, layer, x, loss), old.influence(old.state, layer), rtol=1e-3)
        assert torch.equal(net.activations(old.state, layer, x), old.activations(old.state, layer, x))


@pytest.mark.parametrize("network,names,said", [
    (asdict(Network(kind="unknown")), set(), "network.py"),
    (layers({"type": "convolution", "params": "c"}), {"c.weight"}, "“c” is of type “convolution”"),
    (layers({"type": "embedding", "params": "e"}), {"e.weight"}, "network.py"),
    (layers({"type": "other", "params": "o"}), {"o.x"}, "network.py"),
    (layers(linear("a")), {"a.bias"}, "“a.weight” is missing"),
    (layers(linear("a")), {"a.weight", "a.scale"}, "also has scale"),
    (asdict(Network(kind="python", entry="../x.py:build")), set(), "must be a file of the model's folder"),
    (asdict(Network(kind="python", entry="x.py")), set(), "must be a file"),
])
def test_what_cannot_be_run_says_why(network, names, said):
    problem = can_run(network, names)
    assert problem.status == 422 and said in problem.en and problem.ca
    with pytest.raises(Problem):
        Net(network, {n: torch.zeros(2, 2) for n in names}, {}, None)


def test_a_wrong_input_is_explained():
    state, buffers, _ = split(mlp())
    with pytest.raises(Problem) as e:
        Net(MLP, state, buffers, None).check(torch.randn(2, 7))
    assert "shape [7]" in e.value.en and "Layer “0”: RuntimeError" in e.value.en and "Capa «0»" in e.value.ca


# Networks in Python.

CODE = '''import torch
from torch import nn
from torch.nn import functional as F
from parts import Block

print("loading")


class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(Block(6, 4), Block(4, 2))
        self.decoder = nn.Sequential(Block(2, 4), nn.Linear(4, 6))

    def forward(self, x):
        return self.decoder(self.encoder(x))


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 3, 3)
        self.norm = nn.BatchNorm2d(3)
        self.head = nn.Linear(3 * 4 * 4, 2)

    def forward(self, x):
        x = F.relu(self.norm(self.conv(x)), inplace=True)
        return self.head(x.flatten(1))


class Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Linear(5, 3, bias=False)
        self.dec = nn.Linear(3, 5)
        self.dec.weight = nn.Parameter(self.enc.weight.T.detach())
        self.other = nn.Linear(5, 5, bias=False)
        self.again = nn.Linear(5, 5, bias=False)
        self.again.weight = self.other.weight

    def forward(self, x):
        return self.again(self.other(self.dec(torch.tanh(self.enc(x)))))


class Functional(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(4, 4)
        self.scale = nn.Parameter(torch.ones(4))
        self.unused = nn.Linear(4, 4)
        self.lstm = nn.LSTM(4, 3, batch_first=True)
        self.register_buffer("count", torch.zeros(1))
        self.register_buffer("constant", torch.ones(1), persistent=False)

    def forward(self, x):
        self.count += 1
        x = F.linear(x.relu_(), self.unused.weight) + F.gelu(self.first(x)) * self.scale * self.constant
        return self.lstm(x[:, None])[0][:, 0]


def ae(): return AE()
def cnn(): return CNN()
def tied(): return Tied()
def functional(): return Functional()
def number(): return 3
def boom(): raise ValueError("no luck")
'''
PARTS = '''from torch import nn


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.linear, self.act = nn.Linear(a, b), nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.linear(x))
'''


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "network.py").write_text(CODE, encoding="utf-8")
    (tmp_path / "parts.py").write_text(PARTS, encoding="utf-8")
    return tmp_path


def python(function, **more):
    return asdict(Network(kind="python", entry=f"network.py:{function}", **more))


def build(folder, function, prefix=""):
    torch.manual_seed(0)
    module = getattr(load_module(folder / "network.py"), function)().eval()
    state, buffers, aliases = split(module)
    state, buffers = ({prefix + n: t for n, t in d.items()} for d in (state, buffers))
    return module, state, buffers, {prefix + a: prefix + k for a, k in aliases.items()}


@pytest.mark.parametrize("prefix", ["", "module.", "model.", "module.model."])
def test_an_autoencoder(folder, prefix):
    module, state, buffers, _ = build(folder, "ae", prefix)
    path, x = list(sys.path), torch.randn(3, 6)
    net = Net(python("ae"), state, buffers, folder)
    assert sys.path == path and "parts" not in sys.modules and not (folder / "__pycache__").exists()
    with torch.no_grad():
        assert torch.equal(net.check(x), module(x))
        assert net.ids == [prefix + n for n in ("encoder.0.linear", "encoder.1.linear", "decoder.0.linear", "decoder.1")]
        # The output of the module itself, although the ReLU after it writes in place.
        assert torch.equal(net.activations(state, prefix + "encoder.0.linear", x), module.encoder[0].linear(x))
    assert net.shape() == [6]
    card = Card(name="x", task="other", network=Network(kind="python", entry="network.py:ae"))
    weights = Weights({**state, **buffers})
    assert set(net.ids) == {x["id"] for x in layers_of(weights, card)}


def test_influence_by_hooks_is_gradient_times_activation(folder):
    module, state, buffers, _ = build(folder, "ae")
    net, x = Net(python("ae"), state, buffers, folder), torch.randn(3, 6)
    a = module.encoder[0].linear(x).detach().requires_grad_(True)
    loss = module.decoder(module.encoder[1](F.relu(a))).square().sum()
    grad, = torch.autograd.grad(loss, a)
    got = net.influence(state, "encoder.0.linear", x, lambda out: out.square().sum())
    assert torch.allclose(got, (grad * a).sum(0))
    assert all(p.grad is None for p in net.module.parameters())


def test_a_small_cnn(folder):
    module, state, buffers, _ = build(folder, "cnn")
    net, x = Net(python("cnn", shape=[1, 6, 6]), state, buffers, folder), torch.randn(5, 1, 6, 6)
    with torch.no_grad():
        assert torch.equal(net.check(x), module(x)) and net.ids == ["conv", "norm", "head"] and net.shape() == [1, 6, 6]
        assert torch.allclose(net.activations(state, "conv", x), module.conv(x).mean((2, 3)))
    assert net.influence(state, "conv", x, lambda out: out.sum()).shape == (3,)
    assert Net(python("cnn"), state, buffers, folder).shape() is None


def test_tied_weights_are_held_once(folder):
    module, state, buffers, aliases = build(folder, "tied")
    assert aliases == {"again.weight": "other.weight"}
    state["enc.weight"] = state["enc.weight"] * 1.0
    net, x = Net(python("tied"), state, buffers, folder), torch.randn(3, 5)
    with torch.no_grad():
        assert torch.equal(net.check(x), module(x))
        state["other.weight"] = state["other.weight"] * 2  # Changes both of its uses.
        assert torch.allclose(net.forward(state, x), module(x) * 4)
    # A file that shares what the module does not tie needs the other names.
    two = {"0.weight": torch.eye(2), "0.bias": torch.zeros(2), "1.bias": torch.ones(2)}
    (folder / "two.py").write_text("from torch import nn\ndef b(): return nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))\n",
                                   encoding="utf-8")
    network = asdict(Network(kind="python", entry="two.py:b"))
    with pytest.raises(Problem) as e:
        Net(network, two, {}, folder)
    assert "missing in the file: 1.weight" in e.value.en
    net = Net(network, two, {}, folder, aliases={"1.weight": "0.weight"})
    assert torch.equal(net.forward(two, torch.zeros(1, 2)), torch.ones(1, 2))


def test_functional_calls_tuples_and_buffers_written_in_forward(folder):
    module, state, buffers, _ = build(folder, "functional")
    state["count"] = buffers.pop("count", state.get("count"))
    net, x = Net(python("functional"), state, buffers, folder), torch.randn(3, 4)
    own, before = x.clone(), {n: t.clone() for n, t in state.items()}
    out = net.check(x)
    assert torch.equal(x, own) and all(torch.equal(t, before[n]) for n, t in state.items())
    assert torch.equal(net.module.count, torch.zeros(1))
    with torch.no_grad():
        assert torch.equal(out, module(x.clone()))
    assert net.ids == ["first", "lstm"]  # `unused` is only used through its weight, and `scale` has no output.
    assert net.activations(state, "lstm", x).shape == (3, 3)
    assert net.influence(state, "lstm", x, lambda o: o.sum()).shape == (3,)
    assert net.influence(state, "first", x, lambda o: o.sum()).shape == (4,)
    with pytest.raises(Problem) as e:
        net.activations(state, "unused", x)
    assert e.value.status == 404


def test_names_and_shapes_that_do_not_fit(folder):
    _, state, buffers, _ = build(folder, "ae")
    state["decoder.1.weight"] = torch.zeros(3, 3)
    state["extra"] = state.pop("decoder.1.bias")
    with pytest.raises(Problem) as e:
        Net(python("ae"), state, buffers, folder)
    for part in ("missing in the file: decoder.1.bias", "not in the network: extra", "decoder.1.weight ([3, 3] ≠ [6, 4])"):
        assert part in e.value.en, e.value.en
    assert "falten al fitxer" in e.value.ca


@pytest.mark.parametrize("code,said", [
    ("x = 1\n\nraise RuntimeError('at import')\n", "network.py, line 3: RuntimeError: at import"),
    ("def build(:\n", "network.py, line 1: SyntaxError"),
    ("import nothing_like_this\n", "network.py, line 1: ModuleNotFoundError"),
    ("import sys\nsys.exit(2)\n", "network.py, line 2: SystemExit"),
    ("def other(): pass\n", "has no function “build”"),
    ("def build():\n    return 3\n", "must return a torch.nn.Module, not int"),
    ("def build():\n    raise ValueError('no')\n", "network.py, line 2: ValueError: no"),
])
def test_errors_of_the_code_are_explained(tmp_path, code, said):
    (tmp_path / "network.py").write_text(code, encoding="utf-8")
    path = list(sys.path)
    with pytest.raises(Problem) as e:
        Net(python("build"), {}, {}, tmp_path)
    assert said in e.value.en and e.value.status == 422 and sys.path == path, e.value.en


def test_an_error_in_forward_and_a_file_that_is_not_there(tmp_path):
    (tmp_path / "network.py").write_text("from torch import nn\nclass M(nn.Module):\n    def forward(self, x):\n"
                                         "        return x @ x\ndef build(): return M()\n", encoding="utf-8")
    with pytest.raises(Problem) as e:
        Net(python("build"), {}, {}, tmp_path).check(torch.zeros(2, 3))
    assert "network.py, line 4: RuntimeError" in e.value.en and "network.py, línia 4" in e.value.ca
    with pytest.raises(Problem) as e:
        Net(asdict(Network(kind="python", entry="gone.py:build")), {}, {}, tmp_path)
    assert "not in the folder" in e.value.en
    assert explained(tmp_path, KeyError("k")).en == "The code failed: KeyError: 'k'"


def test_it_is_imported_where_only_torch_is():
    blocked = ("fastapi", "httpx", "safetensors", "tomllib", "weightspace.card")
    code = f"import sys\nfor m in {blocked}: sys.modules[m] = None\nimport weightspace.network"
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parents[1], check=True)


def test_the_shape_of_a_chain_written_in_python(tmp_path):
    (tmp_path / "network.py").write_text("from torch import nn\ndef build():\n    return nn.Sequential(nn.Linear(3, 4), "
                                         "nn.LayerNorm(4), nn.ReLU(), nn.Linear(4, 2))\n", encoding="utf-8")
    state = {"0.weight": torch.zeros(4, 3), "0.bias": torch.zeros(4), "1.weight": torch.ones(4), "1.bias": torch.zeros(4),
             "3.weight": torch.zeros(2, 4), "3.bias": torch.zeros(2)}
    assert Net(python("build"), state, {}, tmp_path).shape() == [3]
