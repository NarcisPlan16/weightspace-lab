import time

import pytest
import torch
from fastapi.testclient import TestClient

from weightspace.app import create_app
from weightspace.maps import summarise

URL = "/api/models/mlp-2d/versions/{}/params/{}/map"


@pytest.fixture
def api(tmp_path):
    c = TestClient(create_app(tmp_path))
    c.post("/api/models/example")
    return c


def test_mean_and_peak_of_each_zone():
    t = torch.tensor([[1., -3., 2., 0.], [5., 1., -2., -4.], [0., 0., 6., 6.]])
    m = summarise(t, 2, 2)
    assert m["shape"] == [3, 4] and m["rows"] == [0, 1, 3] and m["cols"] == [0, 2, 4]
    assert m["mean"] == [[-1.0, 1.0], [1.5, 1.5]]
    assert m["peak"] == [[3.0, 2.0], [5.0, 6.0]] and m["max"] == 6.0


def test_an_uneven_size_is_covered_without_empty_zones():
    t = torch.arange(700, dtype=torch.float32).reshape(100, 7)
    m = summarise(t, 32, 32)
    assert len(m["rows"]) == 33 and m["cols"] == list(range(8)) and m["rows"][0] == 0 and m["rows"][-1] == 100
    assert all(b > a for a, b in zip(m["rows"], m["rows"][1:]))
    assert len(m["mean"]) == 32 and all(len(r) == 7 for r in m["mean"])
    a, b = m["rows"][5:7]
    assert m["mean"][5][3] == pytest.approx(float(t[a:b, 3].mean())) and m["peak"][31][6] == 699


def test_a_bias_is_a_column():
    m = summarise(torch.tensor([1., -2., 3.]), 2, 32)
    assert m["shape"] == [3, 1] and m["cols"] == [0, 1] and m["mean"] == [[1.0], [0.5]] and m["peak"] == [[1.0], [3.0]]


def test_one_by_one():
    m = summarise(torch.tensor([[-0.5]]), 32, 32)
    assert m == {"shape": [1, 1], "rows": [0, 1], "cols": [0, 1], "mean": [[-0.5]], "peak": [[0.5]], "max": 0.5}


def test_a_change_in_a_version_shows_on_the_map(api):
    before = api.get(URL.format("original", "capa2.weight")).json()
    assert before["shape"] == [8, 8] and len(before["mean"]) == 8
    r = api.post("/api/models/mlp-2d/evaluate", json={"base": "original", "changes": [
        {"param": "capa2.weight", "index": [3, 5], "after": 9.0, "author": "manual"}]}).json()
    for _ in range(3000):
        if r["status"] != "running":
            break
        time.sleep(0.01)
        r = api.get(f"/api/jobs/{r['id']}").json()
    api.post("/api/models/mlp-2d/versions", json={"evaluation": r["result"]["evaluation"]})
    after = api.get(URL.format("v1", "capa2.weight")).json()
    assert after["mean"][3][5] == 9.0 and after["max"] == 9.0 and before["mean"][3][5] != 9.0
    assert api.get(URL.format("v1", "capa2.weight") + "?rows=2&cols=1").json()["peak"][0] == [9.0]


def test_missing_parameter_and_bad_size(api):
    assert api.get(URL.format("original", "nope")).status_code == 404
    for query in ("rows=0", "cols=65", "rows=x"):
        assert api.get(URL.format("original", "capa1.weight") + "?" + query).status_code == 422


def test_a_large_matrix_is_quick():
    t = torch.randn(3072, 768)
    start = time.perf_counter()
    m = summarise(t, 32, 32)
    assert time.perf_counter() - start < 1 and len(m["mean"]) == 32
