"""What 0.3.0 saved keeps opening, and reading it changes no file. See `samples/README.md`."""
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import httpx
import pytest
import torch
from fastapi.testclient import TestClient

from waiting import settle

from weightspace.app import create_app
from weightspace.llm import DEFAULTS, LLM
from weightspace.results import summary

SAMPLES = Path(__file__).parent / "samples" / "v0.3.0"
EXPECTED = json.loads((SAMPLES / "expected.json").read_text("utf-8"))
MODELS = EXPECTED["models"]
VERSIONS = [(name, vid) for name, m in MODELS.items() for vid in m["versions"]]


def hashes(data):
    return {p.relative_to(data).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in data.rglob("*") if p.is_file()}


@pytest.fixture
def data(tmp_path):
    out = tmp_path / "data"
    shutil.copytree(SAMPLES, out, ignore=shutil.ignore_patterns("expected.json"))
    # A proposal that has just arrived is locked for a while, and a checkout has just written these.
    for p in out.rglob("*"):
        os.utime(p, (time.time() - 3600,) * 2)
    return out


@pytest.fixture
def api(data):
    return TestClient(create_app(data, LLM(DEFAULTS, httpx.MockTransport(lambda r: httpx.Response(500)))))


def get(c, url):
    r = c.get(url)
    assert r.status_code == 200, r.text
    return r.json()


def check_figures(evaluation, expected, splits=("val", "test")):
    for split in splits:
        e, x = evaluation[split], expected[split]
        assert summary(e)["examples"] == {"ok": x["correct"], "total": x["total"]}
        assert e["metrics"]["loss"] == pytest.approx(x["loss"], abs=1e-5)


def check_weights(c, name, vid, params):
    for param, values in params.items():
        assert get(c, f"/api/models/{name}/versions/{vid}/params/{param}")["values"] == values, param


def check_model(c, name):
    expected, m = MODELS[name], get(c, f"/api/models/{name}")
    assert m["sha256"] == expected["sha256"] and m["origin"] == expected["origin"]
    assert [v["id"] for v in m["versions"]] == list(expected["versions"])
    for v in m["versions"]:
        x = expected["versions"][v["id"]]
        assert (v["name"], v["parent"]) == (x["name"], x["parent"])
        check_figures(v["evaluation"], x)
        check_weights(c, name, v["id"], x["params"])


def check_evaluate(c, name, vid):
    """A change that leaves a weight as it is, so the figures have to be those of the version."""
    x = MODELS[name]["versions"][vid]
    same = {"param": "capa1.weight", "index": [0, 1], "after": x["params"]["capa1.weight"][0][1], "author": "manual"}
    r = c.post(f"/api/models/{name}/evaluate", json={"base": vid, "changes": [same]})
    assert r.status_code == 200, r.text
    job = settle(c, "job", r.json()["id"])
    assert job["status"] == "done", job["error"]
    check_figures(job["result"], x, ["val"])


def check_export(c, data, name, vid):
    r = c.get(f"/api/models/{name}/versions/{vid}/export")
    assert r.status_code == 200, r.text
    copy = f"copy-{name}-{vid}"
    (data / "models" / f"{copy}.pt").write_bytes(r.content)
    m, x = get(c, f"/api/models/{copy}"), MODELS[name]["versions"][vid]
    check_figures(m["versions"][0]["evaluation"], x)
    check_weights(c, copy, "original", x["params"])
    assert m["origin"] == (MODELS[name]["origin"] if vid == "original" else None)


def check_log(c):
    found = [{k: x[k] for k in ("id", "model", "mode", "error", "goal", "used")} for x in get(c, "/api/storage/log")]
    assert sorted(found, key=lambda x: x["id"]) == EXPECTED["log"]


def check_protocols(c):
    listed = {p["id"]: p for p in get(c, "/api/protocols")}
    assert set(listed) == {"default", *(p["id"] for p in EXPECTED["protocols"])}
    for x in EXPECTED["protocols"]:
        assert {k: listed[x["id"]][k] for k in x} == x
        r = c.post(f"/api/models/mlp-2d/protocols/{x['id']}/preview", json={"base": "v2", "goal": "g"})
        assert r.status_code == 200 and r.json()["text"], r.text


def test_every_model_and_version_opens(api):
    assert get(api, "/api/models") == list(MODELS) == ["compacta", "mlp-2d"]
    for name in MODELS:
        check_model(api, name)


def test_the_samples_hold_what_they_should(api):
    original, v1, v2 = get(api, "/api/models/mlp-2d")["versions"]
    assert (v1["parent"], v2["parent"]) == ("original", "v1")
    assert [o["op"] for o in v1["ops"]] == ["add", "mul"] and v1["excluded"] and v1["changes"] and v1["provenance"]
    matrix, = v2["ops"]
    assert matrix["op"] == "matrix" and v2["format"] == 4 and v2["trace"][0]["id"] == "v1"
    assert get(api, f"/api/models/mlp-2d/matrices/{matrix['ref']}")["shape"] == [8, 2]


@pytest.mark.parametrize("name,vid", VERSIONS)
def test_a_version_is_evaluated_and_exported(api, data, name, vid):
    check_evaluate(api, name, vid)
    check_export(api, data, name, vid)


def test_a_rewritten_trace_keeps_the_old_evaluation(api, data):
    """Without its trace, as before 0.3.0, a child gets one when its parent is deleted, and nothing else in its file changes."""
    path = data / "versions/mlp-2d/v2.json"
    old = {k: v for k, v in json.loads(path.read_text("utf-8")).items() if k != "trace"} | {"format": 3}
    path.write_text(json.dumps(old, ensure_ascii=False), "utf-8")
    assert list(old["evaluation"]["val"]) == ["split", "total", "correct", "loss", "pred", "grid"]
    r = api.post("/api/storage/versions/delete", json={"ids": ["mlp-2d/v1"]})
    assert r.status_code == 200 and r.json()["failed"] == [], r.text
    new = json.loads(path.read_text("utf-8"))
    assert new["format"] == 4 and [s["id"] for s in new["trace"]] == ["v1"]
    assert {k: v for k, v in new.items() if k not in ("trace", "format")} == {k: v for k, v in old.items() if k != "format"}
    before = path.read_bytes()
    v = get(api, "/api/models/mlp-2d")["versions"][-1]
    check_figures(v["evaluation"], MODELS["mlp-2d"]["versions"]["v2"])
    check_weights(api, "mlp-2d", "v2", MODELS["mlp-2d"]["versions"]["v2"]["params"])
    assert path.read_bytes() == before


def test_the_origin_of_an_architecture_is_complete(api):
    o = get(api, "/api/models/compacta")["origin"]
    assert [x["units"] for x in o["layers"]] == [8, 4] and o["layers"][0]["activation"] == "x * sigmoid(1.5 * x)"
    assert all(x["reason"] for x in o["layers"]) and [x["units"] for x in o["reference"]["layers"]] == [8, 8]
    assert o["verdict"]["kind"] == "tie" and o["recipe"]["seeds"] == 2 and o["recipe"]["steps"] == 60
    assert [p["mode"] for p in o["proposals"]] == ["architecture"] and o["proposals"][0]["sent"] and o["proposals"][0]["reply"]


def test_the_log_and_the_protocols(api):
    check_log(api)
    assert sorted(x["mode"] for x in EXPECTED["log"]) == ["architecture", "weights", "weights", "weights"]
    check_protocols(api)


def test_the_example_does_not_replace_the_saved_one(api, data):
    before = (data / "models/mlp-2d.pt").read_bytes()
    assert api.post("/api/models/example").json() == {"name": "mlp-2d"}
    assert (data / "models/mlp-2d.pt").read_bytes() == before
    check_model(api, "mlp-2d")


def test_reading_changes_no_file_and_the_log_can_be_deleted(api, data):
    before = hashes(data)
    api.post("/api/models/example")
    for name in MODELS:
        check_model(api, name)
    for name, vid in VERSIONS:
        check_evaluate(api, name, vid)
        check_export(api, data, name, vid)
    check_log(api)
    check_protocols(api)
    after = hashes(data)
    assert {k: after.get(k) for k in before} == before

    gone = [x["id"] for x in EXPECTED["log"] if x["mode"] == "architecture" or x["error"]]
    r = api.post("/api/storage/log/delete", json={"ids": gone})
    assert r.status_code == 200 and r.json()["count"] == len(gone) == 2, r.text
    assert {x["id"] for x in get(api, "/api/storage/log")} == {x["id"] for x in EXPECTED["log"]} - set(gone)
    check_model(api, "compacta")  # Its origin keeps its own copy.
