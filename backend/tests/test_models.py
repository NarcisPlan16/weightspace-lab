"""Model files of the 2D MLP, built by hand: both formats, activations, the origin, export and saving a new model."""
import json

import pytest
import torch

from test_app import CHANGE, wait
from test_rounds import api, auto, fake, finish, go  # noqa: F401
from weightspace.adapters import EXAMPLE, MLP2D
from weightspace.llm import parse
from weightspace.problem import Problem
from weightspace.results import summary
from weightspace.store import drain, save_model

ORIGIN = {"model": "mlp-2d", "objective": "improve", "layers": [{"units": 8, "activation": "tanh", "reason": "r"}], "proposals": []}


def example():
    return MLP2D.load(EXAMPLE)


def network(layers, state=None, origin=None):
    """The file of a model with these hidden layers, with small fixed weights unless a state is given."""
    old = example()
    sizes = [2, *(n for n, _ in layers), 1]
    if state is None:
        g = torch.Generator().manual_seed(0)
        state = {f"capa{i}.{k}": torch.randn(*shape, generator=g) / 2 for i, (a, b) in enumerate(zip(sizes, sizes[1:]), 1)
                 for k, shape in (("weight", (b, a)), ("bias", (b,)))}
    return old.with_network([{"units": n, "activation": a} for n, a in layers], state, "nota", origin)


def add(tmp_path, name, blob):
    torch.save(blob, tmp_path / "models" / f"{name}.pt")
    return f"/api/models/{name}"


def test_old_and_new_format(tmp_path):
    before = EXAMPLE.read_bytes()
    old = example()
    assert old.layers == [{"units": 8, "activation": "tanh"}] * 2 and old.origin is None and EXAMPLE.read_bytes() == before
    torch.save(old.with_network(old.layers, old.state, "nota", {"a": 1}), tmp_path / "n.pt")
    new = MLP2D.load(tmp_path / "n.pt")
    assert new.layers == old.layers and new.note == {"en": "nota", "ca": "nota"} and new.origin == {"a": 1}
    assert drain(new.evaluate(new.state, "val")) == drain(old.evaluate(old.state, "val"))


def test_one_activation_per_layer():
    old = example()
    m = MLP2D(old.with_network([{"units": 8, "activation": "relu"}, {"units": 8, "activation": "x * 2"}], old.state, "", None))
    x = old.data["val"][0]
    s = m.state
    h = torch.relu(x @ s["capa1.weight"].T + s["capa1.bias"])
    h = 2 * (h @ s["capa2.weight"].T + s["capa2.bias"])
    assert torch.allclose(m._forward(s, x), torch.sigmoid(h @ s["capa3.weight"].T + s["capa3.bias"]).squeeze(-1))
    assert [x["activation"] for x in m.structure()["layers"]] == ["relu", "x * 2", "sigmoid"]


def test_no_hidden_layers():
    m = MLP2D(network([], {"capa1.weight": torch.ones(1, 2), "capa1.bias": torch.zeros(1)}))
    layers = m.structure()["layers"]
    assert [x["name"] for x in layers] == ["Sortida"] and m.structure()["params"] == 3
    assert summary(drain(m.evaluate(m.state, "val")))["examples"]["total"] == 200


# Activations that can give non-finite values.

def log_model(tmp_path):
    state = {"capa1.weight": torch.zeros(3, 2), "capa1.bias": torch.zeros(3), "capa2.weight": torch.ones(1, 3), "capa2.bias": torch.zeros(1)}
    return add(tmp_path, "amb-log", network([(3, "log(x+8)")], state))


@pytest.mark.parametrize("value", [6, 60, -60])
def test_a_weight_giving_non_finite_values_is_explained(api, tmp_path, value):
    url = log_model(tmp_path)
    change = {"param": "capa1.weight", "index": [0, 0], "after": value, "author": "manual"}
    j = wait(api, api.post(f"{url}/evaluate", json={"base": "original", "changes": [change]}))
    assert j["status"] == "failed" and "no finits" in j["error"]


def test_a_patch_with_non_finite_values_is_an_invalid_round(api, fake, tmp_path):
    url = log_model(tmp_path)
    fake.replies = [{"summary": "s", "edits": [{"statement": "capa1.weight[0, 0] = 60", "reason": "r"}]}]
    r = api.post(f"{url}/preview", json={"provider": "claude", "model": "m", "base": "original",
                                         "auto": {"criteria": [{"metric": "accuracy", "target": 100}], "limits": {"rounds": 9}}})
    run = finish(api, go(api, r))
    assert run["reason"] == "invalid" and "no finits" in run["rounds"][0]["error"]


# Odd text in a reply.

def test_text_that_cannot_be_written_in_utf8():
    out = parse('{"summary": "a\\ud83d", "edits": [{"statement": "\\ud83d", "reason": "b\\ud83d"}]}')
    assert out["summary"] == "a?" and out["edits"][0]["reason"] == "b?"
    json.dumps(out, ensure_ascii=False).encode()


def test_broken_text_inside_a_name(api, fake):
    fake.replies = ['{"summary": "s", "edits": [{"statement": "\\ud83d[0] = 1", "reason": "r"}]}']
    r = api.post("/api/models/mlp-2d/preview", json={"provider": "claude", "model": "m", "base": "original", "goal": "g"})
    assert "paràmetre" in wait(api, api.post(f"/api/previews/{r.json()['id']}/send"))["error"]


# The origin of a model created from an architecture proposal.

def compact(tmp_path):
    return add(tmp_path, "compacta", network([(8, "x * sigmoid(1.5 * x)"), (8, "tanh")], origin=ORIGIN))


def exported(c, tmp_path, url, vid):
    path = tmp_path / "models" / f"copia-{vid}.pt"
    path.write_bytes(c.get(f"{url}/versions/{vid}/export").content)
    return torch.load(path, weights_only=True), c.get(f"/api/models/{path.stem}").json()


def test_export_keeps_activations_and_origin(api, tmp_path):
    url = compact(tmp_path)
    old = api.get(url).json()
    _, new = exported(api, tmp_path, url, "original")
    assert new["structure"]["layers"] == old["structure"]["layers"]
    assert old["structure"]["layers"][0]["activation"] == "x * sigmoid(1.5 * x)"
    assert new["origin"] == old["origin"] == ORIGIN
    assert new["versions"][0]["evaluation"] == old["versions"][0]["evaluation"]


def test_a_changed_version_does_not_inherit_the_origin(api, tmp_path):
    url = compact(tmp_path)
    e = wait(api, api.post(f"{url}/evaluate", json={"base": "original", "changes": [CHANGE]}))
    assert api.post(f"{url}/versions", json={"evaluation": e["result"]["evaluation"]}).status_code == 200
    blob, new = exported(api, tmp_path, url, "v1")
    assert blob["origin"] is None and new["origin"] is None and blob["exported"]["version"] == "v1"


# Saving a new model.

@pytest.fixture
def folders(tmp_path):
    (tmp_path / "models").mkdir()
    return tmp_path / "models", tmp_path / "versions"


def refused(folders, name, status):
    with pytest.raises(Problem) as e:
        save_model(*folders, name, example().with_network([], {}, "", None))
    assert e.value.status == status, name


def test_saving_names(folders):
    blob = network([(4, "tanh")])
    for bad in ("", "  ", "../x", "a/b", "a\\b", "CON", "con.txt", "x.", "a" * 61, "a?b", "a\n", "COM¹", "lpt³", "com².x"):
        refused(folders, bad, 422)
    assert not list(folders[0].iterdir())
    assert save_model(*folders, " Més petita 2.0 ", blob) == "Més petita 2.0"
    assert [p.name for p in folders[0].iterdir()] == ["Més petita 2.0.pt"]
    assert MLP2D.load(folders[0] / "Més petita 2.0.pt").layers == [{"units": 4, "activation": "tanh"}]


def test_an_existing_model_is_never_replaced(folders):
    save_model(*folders, "mlp-2d", network([(4, "tanh")]))
    before = (folders[0] / "mlp-2d.pt").read_bytes()
    refused(folders, "mlp-2d", 409)
    refused(folders, "MLP-2D", 409)
    assert (folders[0] / "mlp-2d.pt").read_bytes() == before


def test_a_model_remade_with_the_same_name(folders):
    save_model(*folders, "compacta", network([(3, "tanh")]))
    (folders[0] / "compacta.pt").unlink()
    save_model(*folders, "compacta", network([(5, "tanh")]))
    assert MLP2D.load(folders[0] / "compacta.pt").layers == [{"units": 5, "activation": "tanh"}]


def test_versions_of_a_deleted_model_are_not_reused(folders):
    (folders[1] / "vella").mkdir(parents=True)
    (folders[1] / "vella/v1.json").write_text("{}")
    refused(folders, "vella", 409)
