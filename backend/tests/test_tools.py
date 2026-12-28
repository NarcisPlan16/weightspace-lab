"""Tools an LLM can use on a model, and the two halves of validation they rest on."""
import copy
import re
import sys
from pathlib import Path

import pytest
import torch

from test_families import TinyAE, blob
from weightspace.adapters import EXAMPLE, MLP2D
from weightspace.edits import apply_ops, parse_statement
from weightspace.results import compare, score, summary
from weightspace.tools import MAX_OUTPUT, Tools

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from recipe import initial  # noqa: E402

MARK = 77.777  # No weight, activation or exploration point of the example comes near it.


@pytest.fixture(scope="module")
def model():
    return MLP2D.load(EXAMPLE)


def drain(steps):
    while True:
        try:
            next(steps)
        except StopIteration as end:
            return end.value


def evaluate(model, part=None, state=None):
    return drain(model.evaluate(state or model.state, "val", part))


def marked(model):
    """A copy whose confirmation and test points are unmistakable."""
    m = copy.copy(model)
    x, y = (t.clone() for t in model.data["val"])
    x[model.part_ids("confirm")] = MARK
    tx, ty = model.data["test"]
    m.data = {**model.data, "val": (x, y), "test": (torch.full_like(tx, MARK), ty)}
    return m


CALLS = [
    ("read", {"param": "capa1.weight"}),
    ("stats", {"target": "capa2"}),
    ("top_neurons", {"layer": "capa1", "by": "error_influence"}),
    ("top_neurons", {"layer": "capa1", "by": "norm"}),
    ("activations", {"layer": "capa1", "points": [0, 1, 99]}),
    ("activations", {"layer": "capa3", "points": [5]}),
    ("try", {"statements": ["capa3.bias[0] += 3"]}),
    ("try", {"statements": ["capa3.bias[0] += -30"]}),
]


def test_halves_are_fixed_disjoint_and_stratified(model):
    explore, confirm = model.part_ids("explore"), model.part_ids("confirm")
    assert sorted(explore + confirm) == list(range(200)) and len(explore) == len(confirm) == 100
    y = model.data["val"][1]
    assert int(y[explore].sum()) == int(y[confirm].sum()) == 50
    assert MLP2D(model.with_network(model.layers, model.state, "", None)).part_ids("explore") == explore
    assert explore != list(range(100))  # Shuffled, not the first half.


def test_full_evaluation_is_unchanged_and_partial_ones_add_up(model):
    full, a, b = evaluate(model), evaluate(model, "explore"), evaluate(model, "confirm")
    assert "part" not in full and full == drain(model.evaluate(model.state, "val"))
    totals = [summary(r)["examples"] for r in (a, b, full)]
    assert (a["part"], b["part"], totals[0]["total"], totals[1]["total"]) == ("explore", "confirm", 100, 100)
    assert totals[0]["ok"] + totals[1]["ok"] == totals[2]["ok"]
    assert a["examples"] == [full["examples"][i] for i in model.part_ids("explore")]
    assert a["split"] == "val" and a["views"] == full["views"]
    with pytest.raises(ValueError):
        drain(model.evaluate(model.state, "test", "explore"))
    with pytest.raises(ValueError):
        drain(model.evaluate(model.state, "val", "other"))


@pytest.mark.parametrize("part", ["explore", "confirm"])
def test_comparisons_take_the_points_of_the_part(model, part):
    state = {**model.state, "capa3.bias": model.state["capa3.bias"] + 30}  # Everything becomes class 1.
    base, new = evaluate(model, part), evaluate(model, part, state)
    y = model.data["val"][1].tolist()
    ids = model.part_ids(part)
    outputs = [x["output"] for x in base["examples"]]
    fixed = [i for i, p in zip(ids, outputs) if p != y[i] and y[i] == 1]
    broken = [i for i, p in zip(ids, outputs) if p == y[i] and y[i] == 0]
    still = [i for i, p in zip(ids, outputs) if p != y[i] and y[i] == 0]
    assert compare(base, new) == (fixed, broken, still)
    assert score("broken", base, new) == len(broken)
    assert score("recall1", base, new) == 100 and score("recall0", base, new) == 0
    assert score("accuracy", base, new) == 50
    assert f"{len(fixed)} points fixed and {len(broken)} broken" in model.llm_line(base, new)
    effect = model.llm_effect(base, new)
    assert f"Broken ({len(broken)}): {model.evaluation._points(broken, 60)}" in effect


def test_results_of_different_parts_are_not_compared(model):
    with pytest.raises(ValueError):
        model.llm_line(evaluate(model), evaluate(model, "explore"))


def test_the_five_tools_are_listed(model):
    listed = Tools(model, model.state).available()
    assert [t["name"] for t in listed] == ["read", "stats", "top_neurons", "activations", "try"]
    assert all(t["description"] and t["args"] for t in listed)
    assert "first-order estimate" in listed[2]["description"]


def test_confirmation_and_test_points_never_reach_a_tool_output(model):
    other = marked(model)
    assert other.can.inspect
    for name, args in CALLS:
        out = Tools(other, other.state).run(name, args)
        assert "77.7" not in out and not out.startswith("Error"), (name, out)
        # Nor does anything computed from them: the output is the same whatever those points are.
        assert out == Tools(model, model.state).run(name, args), name


def test_read_returns_a_range_in_compact_form(model):
    out = Tools(model, model.state).run("read", {"param": "capa1.weight", "rows": [2, 4], "cols": [1, 2]})
    assert "rows 2:4, cols 1:2" in out and "capa1.weight (2 x 1), scale 1e" in out
    scale = 10.0 ** int(re.search(r"scale 1e(-?\d+)", out).group(1))
    values = [int(v) * scale for v in out.splitlines()[-2:]]
    assert values == pytest.approx(model.state["capa1.weight"][2:4, 1].tolist(), abs=0.02)
    assert "capa1.bias (8)" in Tools(model, model.state).run("read", {"param": "capa1.bias"})


def test_read_limits_values_and_length(model):
    big = {"capa1.weight": torch.full((64, 64), -1.234)}
    tools = Tools(model, big)
    assert tools.run("read", {"param": "capa1.weight"}).startswith("Error")  # 4,096 values.
    out = tools.run("read", {"param": "capa1.weight", "rows": [0, 32]})  # 2,048 values, too long as text.
    assert len(out) <= MAX_OUTPUT and "-123" in out
    shown = int(re.search(r"rows 0:(\d+)", out).group(1))
    assert 0 < shown < 32 and len(out.splitlines()) == shown + 3 and "Ask for the rest" in out


def test_stats_of_a_parameter_and_of_a_block(model):
    tools = Tools(model, model.state)
    w = model.state["capa1.weight"].double()
    out = tools.run("stats", {"target": "capa1.weight"})
    assert f"mean {float(w.mean()):.4g}" in out and f"100% {float(w.max()):.4g}" in out
    assert f"row {int(w.norm(dim=1).argmax())}: {float(w.norm(dim=1).max()):.4g}" in out
    block = tools.run("stats", {"target": "capa1"})
    assert "24 values" in block and "capa1.weight" in block and "capa1.bias" in block


def test_top_neurons(model):
    tools = Tools(model, model.state)
    out = tools.run("top_neurons", {"layer": "capa1", "by": "norm", "n": 2})
    norms = model.state["capa1.weight"].norm(dim=1)
    assert [int(i) for i in re.findall(r"neuron (\d+)", out)] == norms.argsort(descending=True)[:2].tolist()
    values = model.influence(model.state, "capa1")
    out = tools.run("top_neurons", {"layer": "capa1", "by": "error_influence", "n": 3})
    assert [int(i) for i in re.findall(r"neuron (\d+)", out)] == values.abs().argsort(descending=True)[:3].tolist()


def test_influence_is_gradient_times_activation_on_the_wrong_exploration_points(model):
    ids = model.part_ids("explore")
    x, y = (t[ids] for t in model.data["val"])
    wrong = torch.tensor([not x["ok"] for x in evaluate(model, "explore")["examples"]])
    a = model.activations(model.state, "capa2", x[wrong]).requires_grad_(True)
    z = a @ model.state["capa3.weight"].T + model.state["capa3.bias"]
    torch.nn.functional.binary_cross_entropy_with_logits(z.squeeze(-1), y[wrong].float(), reduction="sum").backward()
    assert model.influence(model.state, "capa2") == pytest.approx((a * a.grad).sum(0).detach(), abs=1e-5)


def test_activations_are_summarised_in_wide_layers(model):
    wide = MLP2D(model.with_network([{"units": 100, "activation": "tanh"}],
                                    initial([2, 100, 1], 0), "", None))
    out = Tools(wide, wide.state).run("activations", {"layer": "capa1", "points": list(range(8))})
    assert "100 neurons" in out and "largest" in out and len(out) <= MAX_OUTPUT
    assert out.count("neuron ") <= 8 * 8


def test_try_shows_changes_metrics_and_points(model):
    out = Tools(model, model.state).run("try", {"statements": ["capa3.bias[0] += 30"]})
    before = float(model.state["capa3.bias"][0])
    assert "Weights changed: 1" in out and f"capa3.bias[0]: {before:.4g} -> {before + 30:.4g}" in out
    assert "Exploration" in out and "accuracy" in out and "Fixed (" in out and "Broken (" in out


def test_many_statements_leave_room_for_the_results(model):
    out = Tools(model, model.state).run("try", {"statements": ["capa3.bias[0] += 0.125"] * 256})
    assert "236 more statements" in out and "Broken (" in out and len(out) <= MAX_OUTPUT


def test_a_magnitude_slip_shows_in_try(model):
    state = {**model.state, "capa3.bias": torch.tensor([-35.0])}
    out = Tools(model, state).run("try", {"statements": ["capa3.bias = -3.5"]})
    assert out.startswith("Error")  # Without a range it is not a statement.
    out = Tools(model, state).run("try", {"statements": ["capa3.bias[0] = -3.5"]})
    assert "capa3.bias[0]: -35 -> -3.5" in out and "largest |value| 35 -> 3.5" in out


def test_try_measures_what_finalize_returns(model):
    """A weight set by hand wins over a statement, and hand-made changes are already in what is read."""
    def finalize(ops):
        state = apply_ops(model.state, ops)
        state["capa3.bias"] = torch.tensor([1.25])
        return state

    tools = Tools(model, model.state, finalize)
    assert "125" in tools.run("read", {"param": "capa3.bias"})
    out = tools.run("try", {"statements": ["capa3.bias[0] = -20", "capa3.weight[0, 0] += 1"]})
    assert "Weights changed: 1" in out and "capa3.bias[0]:" not in out
    assert "1 weight kept at the user's value" in out


@pytest.mark.parametrize("name,args", [
    ("nothing", {}), ("read", {}), ("read", None), ("read", {"param": "x"}), ("read", {"param": "capa1.weight", "rows": [0, 99]}),
    ("read", {"param": "capa1.bias", "cols": [0, 1]}), ("read", {"param": "capa1.weight", "rows": "1"}),
    ("read", {"param": ["capa1.weight"]}), ("read", {"param": "capa1.weight", "extra": 1}), ("stats", {"target": "capa9"}),
    ("top_neurons", {"layer": "capa1", "by": "size"}), ("top_neurons", {"layer": "capa1", "by": "norm", "n": 21}),
    ("top_neurons", {"layer": "capa3", "by": "error_influence"}), ("activations", {"layer": "capa1", "points": list(range(9))}),
    ("activations", {"layer": "capa1", "points": [100]}), ("activations", {"layer": "capa1", "points": [-1]}),
    ("try", {"statements": []}), ("try", {"statements": "capa3.bias[0] = 1"}), ("try", {"statements": [1]}),
    ("try", {"statements": ["capa3.bias[0] *= 1e9"]}), ("try", {"statements": ["capa3.bias[0] = 0"] * 257}),
])
def test_a_bad_query_is_answered_with_the_error(model, name, args):
    out = Tools(model, model.state).run(name, args)
    assert out.startswith("Error: ") and len(out) <= MAX_OUTPUT


def test_an_unexpected_failure_and_a_long_answer_stay_inside_the_limits(model):
    def finalize(ops):
        if ops:
            raise RuntimeError("internal detail")
        return model.state

    out = Tools(model, model.state, finalize).run("try", {"statements": ["capa3.bias[0] = 0"]})
    assert out.startswith("Error: ") and "internal detail" not in out
    assert len(Tools(model, model.state).run("read", {"param": "x" * 20000})) <= MAX_OUTPUT


def test_a_family_that_cannot_be_inspected_has_no_neuron_tools():
    ae = TinyAE(blob())
    tools = Tools(ae, ae.state)
    assert not ae.can.inspect
    assert [t["name"] for t in tools.available()] == ["read", "stats", "try"]
    assert tools.run("activations", {"layer": "dec", "points": [0]}).startswith("Error: ")
    assert "enc.norm.weight" in tools.run("stats", {"target": "enc"})
    out = tools.run("try", {"statements": ["dec.bias[1] = 0.3"]})
    assert "Weights changed: 1" in out and "error" in out and not out.startswith("Error")
    assert parse_statement("dec.bias[1] = 0.3", ae.state)  # The same language for every family.


def test_examples_of_a_half_only_list_its_own_points():
    a = MLP2D.load(EXAMPLE)
    x, y = a.data["val"]
    confirm = a.part_ids("confirm")
    x[confirm] = 7.777  # Recognisable: none of these may reach the LLM.
    steps = a.evaluate(a.state, "val", part="explore")
    while True:
        try:
            next(steps)
        except StopIteration as end:
            text = a.llm_examples(end.value)
            break
    assert "7.777" not in text and "Validation: " in text


def test_statistics_leave_out_the_values_that_are_not_finite(model):
    odd = {**model.state, "capa1.bias": torch.tensor([1.0, 3.0, float("nan"), float("inf")] + [1.0] * 4)}
    out = Tools(model, odd).run("stats", {"target": "capa1.bias"})
    assert "2 values are not finite; the others: 6 values, mean 1.333" in out
    assert "nan" not in out and "inf" not in out
