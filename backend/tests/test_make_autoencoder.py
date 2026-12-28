"""The example of the guide, from its script to the application that opens and measures it."""
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from test_app import wait
from weightspace import generic
from weightspace.app import create_app

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_autoencoder  # noqa: E402


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    data = tmp_path_factory.mktemp("guide")
    make_autoencoder.build(data)
    return data


def test_the_app_opens_and_measures_it_as_it_is(made):
    with TestClient(create_app(made)) as c:
        name = make_autoencoder.NAME
        job = wait(c, c.post(f"/api/models/{name}/versions/original/measure", json={"splits": ["val", "test"]}))
        assert job["status"] == "done", job
        model = c.get(f"/api/models/{name}").json()
    assert model["known"]["ok"] is True
    assert model["can"]["halves"] and model["can"]["measure"] and model["can"]["inspect"]
    assert model["structure"]["inputs"] == make_autoencoder.SENSORS
    assert all(x["activation"] == "tanh" for x in model["structure"]["layers"][:-1])
    for split in ("val", "test"):
        found = job["result"]["evaluation"][split]["metrics"]
        assert 60 < found["fdr"] <= 100 and 0 <= found["far"] < 15, found
    assert job["result"]["evaluation"]["val"]["metrics"]["fdr"] < 95, "there is room for improvement"


def test_before_measuring_the_known_figure_has_a_name_and_a_measurement_under_way_is_told(tmp_path):
    make_autoencoder.build(tmp_path)
    name, started = make_autoencoder.NAME, threading.Event()
    with TestClient(create_app(tmp_path)) as c:
        model = c.get(f"/api/models/{name}", headers={"Accept-Language": "ca"}).json()
        assert model["known"]["label"] == "Error de reconstrucció (quadràtic)"
        assert model["metrics"] == [] and model["measuring"] == []
        release = threading.Event()
        real = generic.Generic.evaluate

        def slow(self, *args, **kwargs):
            started.set()
            release.wait(30)
            return (yield from real(self, *args, **kwargs))

        with patch.object(generic.Generic, "evaluate", slow):
            asked = c.post(f"/api/models/{name}/versions/original/measure", json={"splits": ["val"]})
            job = asked.json()
            assert started.wait(30)
            assert c.get(f"/api/models/{name}").json()["measuring"] == [{"version": "original", "job": job["id"], "splits": ["val"]}]
            release.set()
            assert wait(c, asked)["status"] == "done"
        assert c.get(f"/api/models/{name}").json()["measuring"] == []


def test_it_is_always_the_same_and_never_overwrites(made, tmp_path):
    make_autoencoder.build(tmp_path)
    for path in ("models/sensor-autoencoder/model.toml", "evaluations/sensor-autoencoder/evaluation.toml"):
        assert (tmp_path / path).read_bytes() == (made / path).read_bytes()
    with pytest.raises(SystemExit, match="already exists"):
        make_autoencoder.build(tmp_path)


def test_the_example_server_measures_it(tmp_path):
    """Its `y` are labels of faults, not what the network has to give."""
    import evaluation_server
    import make_autoencoder

    made = make_autoencoder.build(tmp_path)
    server = evaluation_server.Server(("127.0.0.1", 0), str(made["evaluation"] / "data.npz"), "tanh,tanh,tanh,identity",
                                      str(made["model"] / "weights.pt"))
    try:
        got = evaluation_server.measure(server, server.original, "val", {"cancelled": False})
        assert got["metrics"]["mse"] == pytest.approx(0.0164787, rel=1e-3)
    finally:
        server.server_close()
