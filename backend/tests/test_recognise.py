import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from weightspace.blocks import outline
from weightspace.card import LayerCard, from_dict, read as read_card, to_dict, write
from weightspace.i18n import speak
from weightspace.problem import Problem
from weightspace.recognise import check, layers_of, recognise
from weightspace.weights import read


def opened(tmp_path, module, name="w.pt"):
    """Through a real file, with its card checked and round tripped."""
    path = tmp_path / name
    state = module if isinstance(module, dict) else module.state_dict()
    if path.suffix == ".safetensors":
        save_file(dict(state), path)
    else:
        torch.save(state, path)
    weights = read(path)
    card, notes = recognise("m", weights)
    check(card, weights)
    assert read_card(write(card)) == card and from_dict(to_dict(card)) == card
    assert all(n["level"] in ("assumed", "warning", "info") and n["en"] and n["ca"] for n in notes)
    layers = layers_of(weights, card)
    assert sorted(p["name"] for x in layers for p in x["params"]) == sorted(weights.state)
    ids = []

    def walk(nodes):
        for n in nodes:
            ids.append(n["id"])
            walk(n.get("children", []))

    walk(outline(layers, "series" if card.network.kind == "layers" else "unknown"))
    assert len(ids) == len(set(ids))
    return card, {x["id"]: x for x in layers}, " ".join(n["en"] for n in notes)


def brief(layers):
    return [(i, x["type"], x["inputs"], x["outputs"], x["activation"], x["source"]) for i, x in layers.items()]


def test_a_sequential_mlp_is_a_chain(tmp_path):
    card, layers, notes = opened(tmp_path, nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 8), nn.Linear(8, 2)))
    assert card.network.kind == "layers" and card.task == "other"
    assert brief(layers) == [("0", "Linear", 4, 8, "relu", "assumed"), ("2", "Linear", 8, 8, "", "recognised"),
                             ("3", "Linear", 8, 2, "", "assumed")]
    assert layers["0"]["size"] == 40 and "do not say the activations" in notes


def test_without_gaps_there_is_no_activation_and_a_list_of_modules_has_them(tmp_path):
    _, layers, _ = opened(tmp_path, nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2)))
    assert [x["activation"] for x in layers.values()] == ["", ""]

    class Listed(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(4, 3), nn.Linear(3, 2)])

    _, layers, _ = opened(tmp_path, Listed())
    assert [x["activation"] for x in layers.values()] == ["relu", ""]


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(52, 16), nn.Tanh(), nn.Linear(16, 4))
        self.decoder = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 52))


@pytest.mark.parametrize("name", ["w.pt", "w.safetensors"])
def test_an_autoencoder_reconstructs(tmp_path, name):
    card, layers, notes = opened(tmp_path, Autoencoder(), name)
    assert card.network.kind == "layers" and card.task == "reconstruction" and "symmetric" in notes
    assert list(layers) == ["encoder.0", "encoder.2", "decoder.0", "decoder.2"]
    assert [x["activation"] for x in layers.values()] == ["relu", "relu", "relu", ""]
    assert ("does not keep the order" in notes) == name.endswith("safetensors")


def test_safetensors_names_that_say_no_order_are_not_a_chain(tmp_path):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Linear(4, 4)
            self.after = nn.Linear(4, 4)

    assert opened(tmp_path, Net(), "w.safetensors")[0].network.kind == "unknown"
    assert opened(tmp_path, Net())[0].network.kind == "layers"


def test_normalizations_between_linear_layers(tmp_path):
    net = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 8), nn.LayerNorm(8), nn.Linear(8, 1))
    card, layers, _ = opened(tmp_path, net)
    assert card.network.kind == "layers"
    assert [(x["type"], x["activation"]) for x in layers.values()] == [
        ("Linear", ""), ("BatchNorm", "relu"), ("Linear", ""), ("Norm", ""), ("Linear", "")]
    batch = layers["1"]
    assert batch["inputs"] == batch["outputs"] == 8 and batch["size"] == 16
    assert [p.get("buffer", False) for p in batch["params"]] == [False, False, True, True, True]


def test_a_cnn(tmp_path):
    net = nn.Sequential(nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(8, 16, 3, groups=8),
                        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 10))
    card, layers, notes = opened(tmp_path, net)
    assert card.network.kind == "unknown" and card.task == "other" and "does not know how" in notes
    assert [(x["type"], x["inputs"], x["outputs"], x["activation"]) for x in layers.values()] == [
        ("Conv2d", 3, 8, ""), ("BatchNorm", 8, 8, ""), ("Conv2d", 1, 16, ""), ("Linear", 16, 10, "")]
    _, layers, _ = opened(tmp_path, nn.Sequential(nn.Conv1d(2, 3, 3), nn.Conv3d(3, 4, 1), nn.ConvTranspose2d(4, 6, 2)))
    assert [x["type"] for x in layers.values()] == ["Conv1d", "Conv3d", "Other"]


def test_a_transformer_encoder_layer(tmp_path):
    card, layers, _ = opened(tmp_path, nn.TransformerEncoderLayer(16, 4, 32))
    assert card.network.kind == "unknown"
    assert {i: x["type"] for i, x in layers.items()} == {
        "self_attn.in_proj_weight": "Other", "self_attn.in_proj_bias": "Other", "self_attn.out_proj": "Linear",
        "linear1": "Linear", "linear2": "Linear", "norm1": "Norm", "norm2": "Norm"}
    attention = layers["self_attn.in_proj_weight"]
    assert attention["inputs"] is attention["outputs"] is None and attention["params"][0]["role"] == "in_proj_weight"


def test_attention_projections_are_not_a_chain(tmp_path):
    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.query, self.key, self.value = (nn.Linear(8, 8) for _ in range(3))

    assert opened(tmp_path, Attention())[0].network.kind == "unknown"


def test_an_lstm_and_free_parameters(tmp_path):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(4, 8, num_layers=2)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, 8))
            self.head = nn.Linear(8, 2)

    _, layers, _ = opened(tmp_path, Net())
    assert [(i, x["type"]) for i, x in layers.items()] == [("cls_token", "Other"), ("lstm", "Other"), ("head", "Linear")]
    assert layers["lstm"]["params"][0]["role"] == "weight_ih_l0" and len(layers["lstm"]["params"]) == 8


def test_a_tied_embedding_and_head(tmp_path):
    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.wte = nn.Embedding(20, 8)
            self.norm = nn.LayerNorm(8)
            self.head = nn.Linear(8, 20, bias=False)
            self.head.weight = self.wte.weight

    card, layers, notes = opened(tmp_path, LM())
    assert card.network.kind == "unknown" and "wte.weight = head.weight" in notes
    assert brief(layers)[0] == ("wte", "Embedding", 20, 8, "", "recognised") and list(layers) == ["wte", "norm"]
    assert layers["wte"]["params"][0]["shared"] == ["head.weight"]


@pytest.mark.parametrize("module,ids", [
    (nn.DataParallel(nn.Sequential(nn.Linear(3, 2))), ["module.0"]),
    (nn.Linear(3, 2), ["(root)"]),
    ({"weight": torch.ones(2, 3), "0": torch.ones(2, 3), "1": torch.ones(4)}, ["(root)", "0", "1"]),
])
def test_prefixes_and_bare_names(tmp_path, module, ids):
    _, layers, _ = opened(tmp_path, module)
    assert list(layers) == ids
    with speak("ca"):
        assert "(root)" not in layers or layers_of(*again(tmp_path))[0]["name"] == "Capa"


def again(tmp_path):
    weights = read(tmp_path / "w.pt")
    return weights, recognise("m", weights)[0]


def test_half_precision_and_values_that_are_not_finite(tmp_path):
    net = nn.Sequential(nn.Linear(3, 3).half(), nn.ReLU(), nn.Linear(3, 3).bfloat16())
    with torch.no_grad():
        net[0].weight[0, 0] = float("inf")
    card, _, notes = opened(tmp_path, net)
    assert card.network.kind == "layers" and "infinite or NaN values in 0.weight" in notes


def test_notes_of_a_checkpoint(tmp_path):
    model = nn.Sequential(nn.Linear(2, 2))
    torch.save({"state_dict": model.state_dict(), "ema": model.state_dict(), "epoch": 3}, tmp_path / "w.pt")
    weights = read(tmp_path / "w.pt")
    notes = " ".join(n["en"] for n in recognise("m", weights)[1])
    assert "inside the key “state_dict”" in notes and "left out: ema" in notes and "not tensors: epoch" in notes


def test_what_the_user_corrects_is_shown(tmp_path):
    card, _, _ = opened(tmp_path, Autoencoder())
    weights = read(tmp_path / "w.pt")
    card.network.layers[0] = LayerCard(type="linear", params="encoder.0", activation="tanh", source="user")
    card.network.layers.insert(2, LayerCard(type="activation", activation="sigmoid"))
    check(card, weights)
    layers = layers_of(weights, card)
    assert [(x["activation"], x["source"]) for x in layers[:2]] == [("tanh", "user"), ("relu", "assumed")]
    card.network.kind = "unknown"
    card.network.layers = [LayerCard(type="embedding", params="decoder.0.weight")]
    check(card, weights)
    layers = layers_of(weights, card)
    assert [x["id"] for x in layers] == ["encoder.0", "encoder.2", "decoder.0.weight", "decoder.0", "decoder.2"]
    assert layers[2]["type"] == "Embedding" and layers[2]["source"] == "user"


@pytest.mark.parametrize("kind,layers,en", [
    ("unknown", [("linear", "encodr.0")], "Did you mean “encoder.0”?"),
    ("unknown", [("convolution", "encoder.0")], "shape of a layer of type “convolution”"),
    ("unknown", [("linear", "encoder.0"), ("linear", "encoder.0.weight")], "already in another layer"),
    ("layers", [("linear", "encoder.0"), ("linear", "decoder.0")], "takes 4 values and the layer before gives 16"),
    ("layers", [("linear", "encoder.0")], "in no layer"),
    ("layers", [("other", "encoder.0")], "cannot be part of a chain"),
])
def test_a_card_that_does_not_fit(tmp_path, kind, layers, en):
    card, _, _ = opened(tmp_path, Autoencoder())
    card.network.kind = kind
    card.network.layers = [LayerCard(type=t, params=p) for t, p in layers]
    with pytest.raises(Problem) as e:
        check(card, read(tmp_path / "w.pt"))
    assert en in e.value.en and e.value.status == 422 and e.value.ca.startswith(("Capa", "Una"))
