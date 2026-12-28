"""What comes from outside is checked field by field."""
import pytest

from weightspace.problem import Problem
from weightspace.results import check_metrics, check_result

OK = {"metrics": {"far": 1.5}}


def test_a_whole_result_comes_back_clean():
    raw = {"format": 1, **OK, "examples": [{"id": 0, "ok": True, "output": [1, 2], "error": 0.1, "group": "a"}, {"id": 3}], "views": [
        {"kind": "table", "columns": ["a", {"en": "x", "ca": "y"}], "rows": [["t", 1], [None, 2.5]]},
        {"kind": "lines", "title": "T", "x": [0, 1], "series": [{"name": "e", "y": [1, None]}], "threshold": 0.5},
        {"kind": "distribution", "edges": [0, 1, 2], "series": [{"name": "e", "counts": [3, 0]}]},
        {"kind": "confusion", "labels": ["0", "1"], "counts": [[1, 2], [3, 4]]},
        {"kind": "boundary", "grid": [[0, 1], [1, 0]], "bounds": [0, 0, 1, 1], "points": {"x": [[0, 1]], "y": [1]}},
        {"kind": "from the future", "z": 1}]}
    assert check_result(raw) == {k: v for k, v in raw.items() if k != "format"}


@pytest.mark.parametrize("raw, field", [
    ([], "object"), ({}, "metrics"), ({"metrics": {}}, "metrics"), ({"metrics": {"a": float("nan")}}, "metrics.a"),
    ({"metrics": {"a": True}}, "metrics.a"), ({"metrics": {"broken": 1}}, "broken"), ({**OK, "exemples": []}, "examples"),
    ({**OK, "format": 2}, "format"), ({**OK, "examples": [{"ok": True}]}, "examples[0].id"),
    ({**OK, "examples": [{"id": 1}, {"id": 1}]}, "more than once"), ({**OK, "examples": [{"id": 1, "ok": 1}]}, "examples[0].ok"),
    ({**OK, "examples": [{"id": 0, "output": float("inf")}]}, "examples[0]"), ({**OK, "views": [{}]}, "views[0]"),
    ({**OK, "views": [{"kind": "lines", "series": [{"name": "a", "y": [1]}, {"name": "b", "y": []}]}]}, "views[0].series[1].y"),
    ({**OK, "views": [{"kind": "confusion", "labels": ["a"], "counts": [[1, 2]]}]}, "views[0].counts[0]"),
    ({**OK, "views": [{"kind": "distribution", "edges": [1, 0], "series": [{"name": "a", "counts": [1]}]}]}, "views[0].edges"),
    ({**OK, "views": [{"kind": "boundary", "grid": [[1, 2], [1]]}]}, "views[0].grid[1]")])
def test_errors_name_the_field(raw, field):
    with pytest.raises(Problem) as e:
        check_result(raw, where=("server", "servidor"))
    assert e.value.en.startswith("server:") and e.value.ca.startswith("servidor:") and field in e.value.en and e.value.status == 422


def test_metrics_are_those_declared():
    declared = check_metrics([{"id": "far", "better": "min", "unit": "%"}])
    assert declared == [{"id": "far", "label": "far", "unit": "%", "better": "min", "min": None, "max": None, "integer": False, "example": None}]
    assert check_result(OK, declared) == OK
    for metrics, word in (({"far": 1, "fdr": 2}, "metrics.fdr"), ({"fdr": 2}, "metrics.fdr")):
        with pytest.raises(Problem, match=word):
            check_result({"metrics": metrics}, declared)
    for raw in ([], [{"id": "a"}, {"id": "a"}], [{"id": "1 a"}], [{"id": "a", "better": "up"}], [{"id": "a", "min": "0"}]):
        with pytest.raises(Problem):
            check_metrics(raw)
