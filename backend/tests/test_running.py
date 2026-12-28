"""The adapter of any network, on its own: when its code runs, what it keeps for the next time and what an LLM is told."""
import json

import pytest
import torch

from test_end_to_end import CODE, SPEC, build, endpoint, trained  # noqa: F401
from weightspace.allowed import Allowed
from weightspace.bench import Bench
from weightspace.evaluations import Evaluations
from weightspace.generic import Home
from weightspace.i18n import speak
from weightspace.problem import Problem
from weightspace.runner import Runner
from weightspace.store import Workspace, drain


def open_at(root, forbidden=()):
    home = Home(Evaluations(root / "evaluations"), Allowed(root / "allowed.json"), None, frozenset(forbidden))
    folder = root / "models" / "ae"
    return Workspace(folder / "ae.pt", root / "versions", name="ae", card=folder / "model.toml", home=home).adapter


def measured(a, split="val", part=None, state=None):
    return drain(a.evaluate(state or a.state, split, part))


@pytest.fixture
def opened():
    found = []

    def make(*args, **kw):
        found.append(open_at(*args, **kw))
        return found[-1]

    yield make
    for a in found:
        a.close()


def test_opening_runs_no_code_and_reads_no_data(tmp_path, trained, opened):
    build(tmp_path, trained, code=True)
    for file in (tmp_path / "models/ae/network.py", tmp_path / "evaluations/rec/evaluation.py"):
        file.write_text("raise SystemExit('ran')\n", "utf-8")
    (tmp_path / "evaluations/rec/data.npz").write_bytes(b"not data")
    a = opened(tmp_path)
    assert a.can.run and a.can.measure and a.can.on_demand and not a.can.halves and not a.can.inspect
    assert a.metrics() == [] and a.evaluating()["key"] is None and a.evaluating()["sizes"] is None
    assert a.running() == {"kind": "python", "error": None, "code": True} and a.notes is not None
    assert a._bench is None and not (tmp_path / "versions/ae/info.json").exists()


def test_code_runs_apart_and_the_built_in_one_here(tmp_path, trained, opened):
    for code, kind in ((False, Bench), (True, Runner)):
        build(tmp_path / str(code), trained, code=code)
        a = opened(tmp_path / str(code))
        assert measured(a)["metrics"]["mse"] > 0 and type(a._bench) is kind


def test_what_was_learnt_is_kept_until_something_changes(tmp_path, trained, opened):
    build(tmp_path, trained)
    a = opened(tmp_path)
    result = measured(a)
    assert result["measured_with"] == a.measured_with and a.can.halves and a.can.inspect and not a.can.examples
    again = opened(tmp_path)
    assert again.can.halves and again.measured_with == a.measured_with and again.evaluating()["sizes"] == {"val": 60, "test": 40}
    assert [m["id"] for m in again.metrics()] == ["mse", "mae"] and again._bench is None
    assert json.loads((tmp_path / "versions/ae/info.json").read_text("utf-8"))["info"]["halves"] is True

    bench = a._built_bench(a._usable())
    assert a._built_bench(a._usable()) is bench
    (tmp_path / "evaluations/rec/evaluation.toml").write_text(SPEC + "[options]\nthreshold = 0.1\n", "utf-8")
    assert a._built_bench(a._usable()) is not bench and a.measured_with != result["measured_with"] and a.metrics() == []
    assert a.measured_with["network"] == result["measured_with"]["network"]


def test_going_back_to_an_evaluation_keeps_what_was_learnt_of_it(tmp_path, trained, opened):
    build(tmp_path, trained)
    a = opened(tmp_path)
    measured(a)
    spec = tmp_path / "evaluations/rec/evaluation.toml"
    spec.write_text(SPEC + "[options]\nthreshold = 0.1\n", "utf-8")
    measured(a)
    spec.write_text(SPEC, "utf-8")
    again = opened(tmp_path)
    assert [m["id"] for m in again.metrics()] == ["mse", "mae"] and again.can.inspect and again._bench is None


def test_the_network_print_leaves_out_the_shape_and_takes_the_code_in(tmp_path, trained, opened):
    build(tmp_path, trained, code=True)
    a = opened(tmp_path)
    first = a.measured_with["network"]
    card = tmp_path / "models/ae/model.toml"
    card.write_text(card.read_text("utf-8").replace("shape = [6]\n", ""), "utf-8")
    assert a.measured_with["network"] == first
    code = tmp_path / "models/ae/network.py"
    code.write_text(code.read_text("utf-8") + "# Another one.\n", "utf-8")
    assert a.measured_with["network"] != first


def test_broken_is_a_metric_once_the_examples_say_how_they_do(tmp_path, trained, opened):
    build(tmp_path, trained, code=True)
    (tmp_path / "evaluations/rec/evaluation.py").write_text(CODE.replace(
        '    return {"mse": error.square().mean().item(), "mae": error.abs().mean().item()}',
        '    examples = [{"id": i, "ok": bool(e < 0.1), "error": e} for i, e in zip(data.ids, error.square().mean(1).tolist())]\n'
        '    return Result({"mse": error.square().mean().item(), "mae": error.abs().mean().item()}, examples)'), "utf-8")
    a = opened(tmp_path)
    a.prepare()
    assert not a.can.examples
    base = measured(a, part="explore")
    assert a.can.examples and [m["id"] for m in a.definitions()] == ["mse", "mae", "broken"]
    worse = {**a.state, "2.bias": a.state["2.bias"] + 1}
    result = measured(a, part="explore", state=worse)
    line = a.llm_line(base, result)
    assert "mse " in line and " -> " in line and "broken" in line
    told = a.llm_effect(base, result) + a.llm_examples(base)
    assert "Broken:" in told and "- example " in told and told.count("- example ") <= 30
    assert a.llm_examples(measured(a, "test")) == "" and measured(a, "test")["metrics"]["mse"] > 0
    with speak("ca"):
        assert a.metrics()[-1]["label"] == "Exemples espatllats"
    assert opened(tmp_path).can.examples


def test_the_task_says_how_it_is_measured(tmp_path, trained, opened):
    build(tmp_path, trained)
    a = opened(tmp_path)
    a.prepare()
    text = a.llm_task()
    assert "built-in reconstruction" in text and "mse" in text and "lower is better" in text and "tanh" in text
    assert "Nothing is measured" not in text


def test_looking_inside(tmp_path, trained, opened):
    build(tmp_path, trained)
    a = opened(tmp_path)
    a.prepare()
    x, labels = a.exploration()
    assert len(x) == len(labels) == 30 and a.activations(a.state, "0", x[:4]).shape == (4, 3)
    assert a.influence(a.state, "0").shape == (3,) and a.example(a.state, "0", 2)["count"] == 60
    assert a.change({**a.state, "2.bias": a.state["2.bias"] + 1})["relative"] > 0


def test_a_network_that_runs_without_evaluation_only_tells_its_change(tmp_path, trained, opened):
    build(tmp_path, trained)
    card = tmp_path / "models/ae/model.toml"
    card.write_text(card.read_text("utf-8").replace('evaluation = "rec"\n', ""), "utf-8")
    a = opened(tmp_path)
    assert a.can.run and not a.can.measure and a.measured_with is None and a.evaluating()["id"] is None
    assert a.change(a.state) == {"relative": 0.0, "mean": 0.0, "max": 0.0, "inputs": 256}
    with pytest.raises(Problem, match="no evaluation"):
        measured(a)
    card.write_text(card.read_text("utf-8").replace('task = "reconstruction"\n', 'task = "reconstruction"\nevaluation = "gone"\n'), "utf-8")
    assert not a.can.measure and a.evaluating()["error"]


def test_the_keys_of_the_llms_never_go_to_a_server(tmp_path, trained, opened, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    build(tmp_path, trained, spec=endpoint("http://127.0.0.1:9").replace("[endpoint]\n", '[endpoint]\nkey_env = "ANTHROPIC_API_KEY"\n'))
    with pytest.raises(Problem, match="never sent"):
        measured(opened(tmp_path, forbidden={"ANTHROPIC_API_KEY"}))


def test_a_new_card_closes_what_computed_the_old_one(tmp_path, trained, opened):
    build(tmp_path, trained)
    a = opened(tmp_path)
    measured(a)
    a.save_card(a.card, tmp_path / "models/ae/model.toml")
    assert a._bench is None and measured(a)["metrics"]["mse"] > 0


def test_halves_are_not_forgotten_when_the_data_changes(tmp_path, trained, opened):
    build(tmp_path, trained)
    a = opened(tmp_path)
    measured(a)
    (tmp_path / "evaluations/rec/evaluation.toml").write_text(SPEC + "[options]\nthreshold = 0.1\n", "utf-8")
    assert a.metrics() == [] and a.can.halves
