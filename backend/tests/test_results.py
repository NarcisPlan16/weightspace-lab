"""The common shape of results, and the ones saved before it turned into it."""
import json
import shutil
from pathlib import Path

import pytest
import torch

from weightspace.results import compare, fingerprint, score, summary
from weightspace.store import Workspace, drain

SAMPLES = Path(__file__).parent / "samples" / "v0.3.0"


def result(marks, part=None, **metrics):
    return {"split": "val", "metrics": metrics, "examples": [{"id": i, "ok": ok, "output": 0} for i, ok in marks],
            **({"part": part} if part else {})}


def test_examples_are_compared_by_their_id():
    base = result([(7, True), (2, False), (5, False), (9, True)])
    new = result([(5, False), (9, False), (2, True), (7, True)])
    assert compare(base, new) == ([2], [9], [5])


def test_only_results_of_the_same_part_are_compared():
    a, b = result([(1, True)], "explore"), result([(1, False)], "explore")
    assert compare(a, b) == ([], [1], [])
    for other in (result([(1, True)], "confirm"), result([(1, True)])):
        with pytest.raises(ValueError):
            compare(a, other)


def test_broken_compares_and_the_other_metrics_are_read_from_the_result():
    base, new = result([(0, True), (1, True), (2, False)], error=0.5), result([(0, False), (1, False), (2, True)], error=0.25)
    assert score("broken", base, new) == 2 and score("broken", base, base) == 0
    assert score("error", base, new) == 0.25
    with pytest.raises(KeyError):
        score("loss", base, new)


def test_the_summary_counts_the_examples_if_there_are_any():
    assert summary(result([(0, True), (1, False), (2, True)], "explore", accuracy=2.0)) == {
        "metrics": {"accuracy": 2.0}, "examples": {"ok": 2, "total": 3}}
    assert summary({"split": "val", "metrics": {"error": 0.1}, "views": []}) == {"metrics": {"error": 0.1}}


def test_the_fingerprint_follows_the_content():
    t = torch.arange(6.0).reshape(2, 3)
    a = fingerprint({"sizes": [2, 1], "name": "à"}, t)
    assert a == fingerprint({"name": "à", "sizes": [2, 1]}, t.clone()) and len(a) == 16
    assert a == fingerprint({"sizes": [2, 1], "name": "à"}, t.T.T)
    others = [fingerprint({"sizes": [2, 2], "name": "à"}, t), fingerprint({"sizes": [2, 1], "name": "à"}, t + 1),
              fingerprint({"sizes": [2, 1], "name": "à"}), fingerprint({"sizes": [2, 1], "name": "à"}, t, t)]
    assert len({a, *others}) == 5


@pytest.mark.parametrize("name,vid", [("mlp-2d", "v1"), ("mlp-2d", "v2"), ("compacta", "v1")])
def test_an_old_result_turns_into_what_is_measured_now(tmp_path, name, vid):
    shutil.copytree(SAMPLES, tmp_path, dirs_exist_ok=True)
    w = Workspace(tmp_path / f"models/{name}.pt", tmp_path / "versions")
    saved = json.loads((tmp_path / f"versions/{name}/{vid}.json").read_text("utf-8"))["evaluation"]
    for split, old in saved.items():
        now, then = drain(w.adapter.evaluate(w.state(vid), split)), w.adapter.upgrade(old)
        assert set(then) == set(now) - {"measured_with"}  # What 0.3.0 measured with is not known.
        assert then["split"] == split and then["examples"] == now["examples"]
        assert then["metrics"] == pytest.approx(now["metrics"], abs=1e-5)
        [a], [b] = then["views"], now["views"]
        assert a["kind"] == b["kind"] == "boundary" and torch.allclose(torch.tensor(a["grid"]), torch.tensor(b["grid"]), atol=2e-3)
        assert w.evaluation(vid)[split] == then
