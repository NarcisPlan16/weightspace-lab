"""The example of the guide, from its script to the application that opens and measures it."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from test_app import wait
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


def test_it_is_always_the_same_and_never_overwrites(made, tmp_path):
    make_autoencoder.build(tmp_path)
    for path in ("models/sensor-autoencoder/model.toml", "evaluations/sensor-autoencoder/evaluation.toml"):
        assert (tmp_path / path).read_bytes() == (made / path).read_bytes()
    with pytest.raises(SystemExit, match="already exists"):
        make_autoencoder.build(tmp_path)
