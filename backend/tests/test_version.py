import json
from pathlib import Path

import torch
from fastapi.testclient import TestClient

from weightspace import __version__
from weightspace.app import create_app

ROOT = Path(__file__).resolve().parents[2]


def test_the_frontend_package_has_the_same_version():
    for f in ("package.json", "package-lock.json"):
        assert json.loads((ROOT / "frontend" / f).read_text("utf-8"))["version"] == __version__


def test_the_version_is_shown_and_travels_with_what_is_saved(tmp_path):
    c = TestClient(create_app(tmp_path))
    assert c.get("/api/version").json() == {"version": __version__}
    c.post("/api/models/example")
    out = tmp_path / "out.pt"
    out.write_bytes(c.get("/api/models/mlp-2d/versions/original/export").content)
    assert torch.load(out, weights_only=True)["exported"]["app_version"] == __version__
