"""Measurements made after a version is saved, on a slow, on-demand variant of the tiny autoencoder of `test_families.py`."""
import json
import threading
import time

import pytest
import torch

from test_app import fake, make, wait  # noqa: F401
from test_families import CHANGE, FORMAT, M, PATCH, TinyAE, ask, blob, evaluate
from waiting import settle
from weightspace import adapters
from weightspace.i18n import tr
from weightspace.problem import Problem
from weightspace.store import Workspace


class Slow(TinyAE):
    """Measured only when asked. What measures it can change while it is open, and a test can hold or break a measurement."""

    can = adapters.Can(on_demand=True)
    version = "1"  # Of the evaluation.
    hold: threading.Event | None = None  # A measurement waits here, yielding as a process does.
    broken: str | None = None  # The split that fails.
    measured, closed = [], 0

    @property
    def measured_with(self):
        return None if self.version is None else {"network": "net", "evaluation": self.version}

    def evaluate(self, state, split, part=None):
        try:
            Slow.measured.append(split)
            while self.hold and not self.hold.is_set():
                yield 0.1
                time.sleep(0.005)
            if split == self.broken:
                raise Problem("It broke.", "S'ha espatllat.", 422)
            result = yield from super().evaluate(state, split, part)
            return {**result, "measured_with": self.measured_with}
        finally:
            Slow.closed += 1

    def definitions(self):
        return [{**super().metrics()[0], "label": {"en": "Error", "ca": "Errada"}}]

    def metrics(self):
        return [{**m, "label": tr(m["label"]["en"], m["label"]["ca"]), "min": None, "max": None} for m in self.definitions()]


@pytest.fixture
def api(make, tmp_path, monkeypatch):
    for name, value in (("version", "1"), ("hold", None), ("broken", None), ("measured", []), ("closed", 0)):
        monkeypatch.setattr(Slow, name, value)
    monkeypatch.setitem(adapters.FAMILIES, FORMAT, Slow)
    (tmp_path / "models").mkdir()
    torch.save(blob(), tmp_path / "models/tiny.pt")
    return make()


def measure(c, vid="original", **body):
    return wait(c, c.post(f"{M}/versions/{vid}/measure", json=body))


def versions(c):
    return {v["id"]: v for v in c.get(M).json()["versions"]}


def save(c):
    r = c.post(f"{M}/versions", json={"evaluation": evaluate(c)["evaluation"]})
    assert r.status_code == 200, r.text
    return r.json()


def test_opening_measures_nothing_and_a_job_does(api, make, tmp_path):
    m = api.get(M).json()
    assert m["can"]["on_demand"] and m["versions"][0]["evaluation"] == {} and m["versions"][0]["others"] == [] and Slow.measured == []
    j = measure(api)
    assert j["status"] == "done" and set(j["result"]["evaluation"]) == {"val", "test"} and Slow.measured == ["val", "test"], j
    assert measure(api)["status"] == "done" and len(Slow.measured) == 2  # Not repeated.
    assert measure(api, splits=["val"], again=True)["status"] == "done" and Slow.measured[2:] == ["val"]
    assert versions(make())["original"]["evaluation"] == j["result"]["evaluation"]
    [record] = json.loads((tmp_path / "versions/tiny/measures/original.json").read_text("utf-8"))
    assert record["key"] == "net-1" and record["kind"] == "current" and record["metrics"][0]["label"] == {"en": "Error", "ca": "Errada"}


def test_saving_keeps_validation_and_a_failed_or_cancelled_test_leaves_the_version(api, make, tmp_path):
    v = save(api)
    assert set(v["evaluation"]) == {"val"} and v["evaluation"]["val"]["measured_with"] == {"network": "net", "evaluation": "1"}
    assert "test" not in Slow.measured and v["others"] == []
    file = tmp_path / "versions/tiny/v1.json"
    before = file.read_bytes()
    Slow.broken = "test"
    j = measure(api, "v1")
    assert j["status"] == "failed" and j["error"] == "S'ha espatllat." and set(versions(api)["v1"]["evaluation"]) == {"val"}

    Slow.broken, Slow.hold, closed = None, threading.Event(), Slow.closed
    r = api.post(f"{M}/versions/v1/measure", json={}).json()
    api.post(f"/api/jobs/{r['id']}/cancel")
    assert settle(api, "job", r["id"])["status"] == "cancelled" and Slow.closed == closed + 1
    assert set(versions(make())["v1"]["evaluation"]) == {"val"}

    Slow.hold = None
    assert set(measure(api, "v1")["result"]["evaluation"]) == {"val", "test"} and file.read_bytes() == before


def test_another_evaluation_makes_the_earlier_ones_old(api, tmp_path):
    save(api)
    measure(api, "v1")
    file = tmp_path / "versions/tiny/measures/v1.json"
    before = file.read_bytes()
    Slow.version = "2"
    v = versions(api)["v1"]
    [old] = v["others"]
    assert v["evaluation"] == {} and old["kind"] == "old" and old["key"] == "net-1" and set(old["evaluation"]) == {"val", "test"}
    assert old["metrics"][0]["label"] == "Errada" and "model_sha256" not in old and file.read_bytes() == before
    v = measure(api, "v1", splits=["val"])["result"]
    assert set(v["evaluation"]) == {"val"} and [x["key"] for x in v["others"]] == ["net-1"]
    Slow.version = "1"
    v = versions(api)["v1"]
    assert set(v["evaluation"]) == {"val", "test"} and [x["key"] for x in v["others"]] == ["net-2"]
    Slow.version = None  # Nothing measures: nothing is of now.
    v = versions(api)["v1"]
    assert v["evaluation"] == {} and {x["key"] for x in v["others"]} == {"net-1", "net-2"}


def test_old_results_of_a_version_file_alone_are_named_and_stay_as_they_are(api, make, tmp_path):
    save(api)
    (tmp_path / "versions/tiny/measures/v1.json").unlink()
    Slow.version = "2"
    c = make()
    for _ in range(2):  # Shown again, the same.
        [old] = versions(c)["v1"]["others"]
        assert old["kind"] == "old" and set(old["evaluation"]) == {"val"} and [m["label"] for m in old["metrics"]] == ["Errada"]


def test_an_evaluation_of_something_else_cannot_start_a_round(api):
    e = evaluate(api)["evaluation"]
    Slow.version = "2"
    r = ask(api, evaluation=e)
    assert r.status_code == 409


def test_results_from_outside(api, make):
    url = f"{M}/versions/original/outside"
    body = {"name": "El meu script", "results": {"val": {"metrics": {"error": 0.5, "speed": 2}}}}
    v = api.post(url, json=body).json()
    [r] = v["others"]
    assert r["kind"] == "outside" and r["name"] == "El meu script"
    assert r["evaluation"]["val"] == {"split": "val", "metrics": {"error": 0.5, "speed": 2}}
    assert [m["label"] for m in r["metrics"]] == ["Errada", "speed"] and v["evaluation"] == {}
    v = api.post(url, json={**body, "results": {"test": {"metrics": {"error": 0.7, "speed": 1}}}}).json()
    assert set(v["others"][0]["evaluation"]) == {"val", "test"} and versions(make())["original"]["others"] == v["others"]
    for wrong, told in (({**body, "name": " "}, "nom"), ({**body, "results": {}}, "resultat"),
                        ({**body, "results": {"val": {"metrics": {"error": "x"}}}}, "metrics.error"),
                        ({**body, "metrics": [{"id": "error"}]}, "metrics.speed")):
        x = api.post(url, json=wrong)
        assert x.status_code == 422 and told in x.json()["error"], x.text
    assert api.delete(f"{url}/outside-none").status_code == 404
    assert api.delete(f"{url}/{r['key']}").json()["others"] == []


def test_deleting_a_version_deletes_its_measures_and_their_size_counts(api, tmp_path):
    save(api)
    stored = lambda: api.get("/api/storage/versions").json()[0]["bytes"]
    file = tmp_path / "versions/tiny/measures/v1.json"
    alone, small = stored(), file.stat().st_size
    measure(api, "v1")
    assert stored() - alone == file.stat().st_size - small > 0
    total = stored()
    out = api.post("/api/storage/versions/delete", json={"ids": ["tiny/v1"]}).json()
    assert out["count"] == 1 and out["bytes"] == total and not file.exists()


@pytest.mark.parametrize("content", ["{not json", "{}", '[{"key": 1}]'])
def test_a_damaged_measures_file_is_set_aside(api, tmp_path, content):
    file = tmp_path / "versions/tiny/measures/original.json"
    file.parent.mkdir(parents=True)
    file.write_text(content, "utf-8")
    v = versions(api)["original"]
    assert v["evaluation"] == {} and v["others"] == []
    assert set(measure(api)["result"]["evaluation"]) == {"val", "test"}
    assert file.with_suffix(".damaged").read_text("utf-8") == content


def test_measures_of_another_file_of_weights_are_not_shown(api, make, tmp_path):
    measure(api)
    other = blob()
    other["state"]["dec.bias"] += 1
    torch.save(other, tmp_path / "models/tiny.pt")
    assert versions(make())["original"]["evaluation"] == {}


def test_neurons_of_an_example(api):
    assert api.get(f"{M}/versions/original/neurons?layer=dec").status_code == 422
    api.post("/api/models/example")
    mlp = "/api/models/mlp-2d/versions/original/neurons"
    first = api.get("/api/models/mlp-2d").json()["structure"]["layers"][0]
    x = api.get(f"{mlp}?layer={first['id']}&id=3").json()
    assert x["id"] == 3 and x["count"] == 200 and len(x["values"]) == first["outputs"] and len(x["input"]) == 2
    assert x["target"] in (0, 1) and len(x["output"]) == 1
    assert api.get(f"{mlp}?layer=nope").status_code == 404 and api.get(f"{mlp}?layer={first['id']}&id=200").status_code == 404


def test_a_network_that_runs_and_is_not_measured_says_how_much_it_moves(api, monkeypatch):
    class Runs(TinyAE):
        can = adapters.Can(measure=False)
        fails = False

        def change(self, state):
            if Runs.fails:
                raise Problem("No.", "No es pot.", 422)
            return {"relative": 0.1, "mean": 0.2, "max": 0.3, "inputs": 256}

    monkeypatch.setitem(adapters.FAMILIES, FORMAT, Runs)
    r = evaluate(api, CHANGE)
    assert r["val"] is None and r["change"]["inputs"] == 256 and "change_error" not in r
    Runs.fails = True
    r = evaluate(api, CHANGE)
    assert r["change"] is None and r["change_error"] == "No es pot."
    assert api.post(f"{M}/versions", json={"evaluation": r["evaluation"]}).status_code == 200
    assert api.post(f"{M}/versions/original/measure", json={}).status_code == 422


def auto(c, target, **limits):
    spec = {"criteria": [{"metric": "error", "target": target}], "limits": {"rounds": 1, **limits}}
    return ask(c, goal="", auto=spec)


def measured_base(c):
    wait(c, c.post(f"{M}/versions/original/measure", json={"splits": ["val"]}))


def test_automatic_rounds_without_limits_of_a_metric(api, fake, tmp_path):
    """The preview does not wait for a measurement: the original is measured first, once, and kept."""
    fake.reply = PATCH
    refused = auto(api, -5)
    assert refused.status_code == 409 and "Mesura-la" in refused.json()["error"] and not Slow.measured
    measured_base(api)
    pre = auto(api, -5)  # Below any percentage: this metric has no limits.
    assert pre.status_code == 200, pre.text
    assert Slow.measured == ["val"] and set(versions(api)["original"]["evaluation"]) == {"val"}


@pytest.mark.parametrize("low, high, told", [(0, None, "com a mínim 0"), (None, -9, "com a màxim -9"), (0, 9, "entre 0 i 9")])
def test_a_target_out_of_the_limits_is_explained(api, monkeypatch, low, high, told):
    metrics = Slow.metrics
    monkeypatch.setattr(Slow, "metrics", lambda self: [{**m, "min": low, "max": high} for m in metrics(self)])
    r = auto(api, -5)
    assert r.status_code == 422 and told in r.json()["error"], r.text


def test_stopping_a_run_stops_its_measurement(api, fake, tmp_path, monkeypatch):
    monkeypatch.setattr(Slow, "described", lambda self: ({}, []), raising=False)
    fake.reply = PATCH
    measured_base(api)
    pre = auto(api, -5).json()
    Slow.hold, closed = threading.Event(), Slow.closed
    run = api.post(f"/api/previews/{pre['id']}/start").json()
    for _ in range(1000):
        if len(Slow.measured) > 1:
            break
        time.sleep(0.01)
    assert api.put(f"{M}/card", json={"card": {}}).status_code == 409  # What measures does not change under a run.
    api.post(f"/api/runs/{run['id']}/stop")
    assert settle(api, "run", run["id"])["reason"] == "stopped" and Slow.closed == closed + 1
    assert len(list((tmp_path / "proposals").glob("*.json"))) == 1  # The paid reply is kept.


def test_a_round_measures_a_base_that_has_no_result(api, tmp_path):
    w = Workspace(tmp_path / "models/tiny.pt", tmp_path / "versions")
    assert w.val("original")["metrics"]["error"] > 0 and w.val("original") and Slow.measured == ["val"]
