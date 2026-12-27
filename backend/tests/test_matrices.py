"""Whole matrices: a patch that replaces a parameter, from the request to the saved version."""
import json

import pytest
import torch

from test_app import api, fake, make  # noqa: F401
from test_ops import M, change, op, run, save, weights
from weightspace import matrices
from weightspace.problem import Problem


def stored(tmp_path, values, model="mlp-2d"):
    return matrices.Drafts(tmp_path / "drafts").put(torch.as_tensor(values, dtype=torch.float32))


def matrix(param, t, ref):
    return {**op(param, [0, t.shape[0]], [0, t.shape[1]] if t.dim() == 2 else None, "matrix", None, "llm"), "ref": ref}


@pytest.fixture
def forget():
    """As if the backend had been restarted."""
    yield lambda: (matrices._recent.clear(), matrices._folders.clear())


def test_a_matrix_is_evaluated_saved_and_opened_again(api, make, tmp_path, forget):
    new = torch.arange(16.0).reshape(8, 2) * 20  # Beyond 100: the core only requires finite values.
    j = run(api, [matrix("capa1.weight", new, stored(tmp_path, new))], [change("capa1.weight", [0, 0], 4.0)],
            [change("capa1.weight", [1, 0], 9.0, "llm")])
    v = save(api, j)
    assert v["format"] == 3 and v["ops"][0]["count"] and set(v["ops"][0]["top"]) == {"index", "before", "after"}
    expected = new.clone()
    expected[0, 0], expected[1, 0] = 4.0, weights(api, "original", "capa1.weight")[1, 0]
    assert torch.equal(weights(api, "v1", "capa1.weight"), expected)
    forget()
    again = make()
    assert torch.equal(weights(again, "v1", "capa1.weight"), expected)
    out = tmp_path / "out.pt"
    out.write_bytes(again.get(f"{M}/versions/v1/export").content)
    assert torch.equal(torch.load(out, weights_only=True)["state"]["capa1.weight"], expected)


def test_later_operations_go_on_top_and_earlier_ones_are_replaced(api, tmp_path):
    new = torch.ones(8)
    ops = [op("capa1.bias", [0, 8], None, "set", 5.0), matrix("capa1.bias", new, stored(tmp_path, new)),
           op("capa1.bias", [0, 1], None, "mul", 3.0)]
    save(api, run(api, ops))
    assert weights(api, "v1", "capa1.bias")[:, 0].tolist() == [3, *[1] * 7]


def test_its_values_and_its_map_can_be_seen(api, tmp_path):
    new = torch.arange(16.0).reshape(8, 2)
    ref = stored(tmp_path, new)
    assert api.get(f"{M}/matrices/{ref}?row=1").json()["values"][0] == [2, 3]
    assert api.get(f"{M}/matrices/{ref}/map").json()["mean"] == new.tolist()
    assert api.get(f"{M}/matrices/{'0' * 64}").status_code == 409


@pytest.mark.parametrize("bad", ["shape", "missing", "path", "part"])
def test_a_wrong_matrix_is_rejected(api, tmp_path, bad):
    new = torch.ones(8, 3 if bad == "shape" else 2)
    o = matrix("capa1.weight", torch.ones(8, 2), stored(tmp_path, new))
    o |= {"missing": {"ref": "0" * 64}, "path": {"ref": "../../x"}, "part": {"rows": [0, 4]}}.get(bad, {})
    r = api.post(f"{M}/evaluate", json={"base": "original", "ops": [o], "changes": []})
    assert r.status_code in (409, 422) and r.json()["error"]


def test_a_changed_file_is_not_used(tmp_path, forget):
    folder = tmp_path / "m"
    ref = matrices.digest(torch.ones(2))
    matrices.write(folder, ref, torch.ones(2))
    forget()
    matrices.register(folder)
    torch.save(torch.zeros(2), folder / f"{ref}.pt")
    with pytest.raises(Problem):
        matrices.load(ref)


def test_a_version_from_a_newer_application_is_not_misread(api, make, tmp_path):
    save(api, run(api, changes=[change("capa1.bias", [0], 1.0)]))
    f = tmp_path / "versions/mlp-2d/v1.json"
    f.write_text(json.dumps({**json.loads(f.read_text("utf-8")), "format": 99}), "utf-8")
    r = make().get(M)
    assert r.status_code == 409 and "més nou" in r.json()["error"]


def test_values_that_do_not_fit_are_rejected(api):
    for body in ({"changes": [change("capa1.bias", [0], 1e39)]}, {"ops": [op("capa1.bias", [0, 8], None, "add", 1e39)]}):
        assert api.post(f"{M}/evaluate", json={"base": "original", "changes": [], **body}).status_code == 422
