import pytest
import torch

from weightspace.edits import LIMITS, MAX_STATEMENTS, apply_ops, check_op, parse_statement, size, statement
from weightspace.problem import Problem


def state():
    return {"capa1.weight": torch.arange(12, dtype=torch.float32).reshape(4, 3) / 10, "capa1.bias": torch.zeros(4),
            "layers.0.mlp.up.weight": torch.ones(2, 2)}


def op(text):
    return parse_statement(text, state())


@pytest.mark.parametrize("text, expected", [
    ("capa1.weight[1:3, :] = 0", ([1, 3], [0, 3], "set", 0.0)),
    ("capa1.weight[:, 2] *= 0.5", ([0, 4], [2, 3], "mul", 0.5)),
    ("capa1.bias[0:3] = [0.5, 2, -1]", ([0, 3], None, "set", [0.5, 2.0, -1.0])),
    ("capa1.weight[0, 1] += 0.25", ([0, 1], [1, 2], "add", 0.25)),
    ("capa1.bias[0] -= 2", ([0, 1], None, "add", -2.0)),
    ("capa1.bias[:2] -= [1, -2]", ([0, 2], None, "add", [-1.0, 2.0])),
])
def test_statements(text, expected):
    o = op(text)
    assert (o["rows"], o["cols"], o["op"], o["value"]) == expected


def test_dotted_names_and_one_value_over_a_range():
    o = op("layers.0.mlp.up.weight[:, :] = 3")
    assert o["param"] == "layers.0.mlp.up.weight" and size(o) == 4
    assert torch.equal(apply_ops(state(), [o])["layers.0.mlp.up.weight"], torch.full((2, 2), 3.0))


@pytest.mark.parametrize("text", [
    "capa1.weight[0, :] = [1, 2]",          # Wrong size.
    "capa1.weight[:, :] = [1, 2, 3]",       # A list needs one row or one column.
    "capa1.weight[4, 0] = 1",
    "capa1.weight[0:5, 0] = 1",
    "capa1.weight[2:2, 0] = 1",
    "capa1.weight[-1, 0] = 1",
    "capa1.weight[0:4:2, 0] = 1",
    "capa1.weight[0] = 1",
    "capa1.bias[0, 0] = 1",
    "capa9.weight[0, 0] = 1",
    "capa1.weight = 0",
    "capa1.weight[0, 0] == 1",
    "capa1.weight[0, 0] /= 2",
    "capa1.weight[0, 0] = __import__('os')",
    "capa1.weight[0, 0] = x if x else 1",
    "capa1.weight[0, 0] = 9**9**9",
    "capa1.weight[9**9**9, 0] = 1",
    "capa1.weight[0, 0] = True",
    "capa1.weight[0, 0] = 1e999",
    "capa1.bias[0:4] = []",
    "capa1.weight[0, 0] = 1  " + "#" * 300,
])
def test_rejected(text):
    with pytest.raises(Problem) as e:
        parse_statement(text, state(), 3)
    assert e.value.status == 422 and "3" in e.value.en


def test_order_of_overlapping_statements_and_original_untouched():
    s = state()
    ops = [op("capa1.weight[:, :] = 1"), op("capa1.weight[0, :] *= 4")]
    new = apply_ops(s, ops)
    assert new["capa1.weight"][0, 0] == 4 and new["capa1.weight"][1, 0] == 1
    assert apply_ops(s, ops[::-1])["capa1.weight"][0, 0] == 1
    assert torch.equal(s["capa1.weight"], state()["capa1.weight"])


def test_result_out_of_range():
    for text in ("capa1.weight[:, :] = 101", "capa1.weight[:, :] *= 1000", "capa1.weight[0, 1] += -101"):
        with pytest.raises(Problem):
            apply_ops(state(), [op(text)], LIMITS)
        apply_ops(state(), [op(text)])  # The core only requires finite values.


def test_check_op_keeps_extra_fields_and_validates():
    o = check_op(state(), {"param": "capa1.bias", "rows": [0, 2], "cols": None, "op": "mul", "value": 2, "reason": "r"})
    assert o["value"] == 2.0 and o["reason"] == "r"
    for bad in ({"rows": [0, 9]}, {"cols": [0, 1]}, {"op": "pow"}, {"value": float("nan")}, {"value": "1"},
                {"param": "nope"}, {"rows": [0.0, 1]}, {"value": [1.0]}):
        with pytest.raises(Problem):
            check_op(state(), {**o, **bad})


def test_statement_writes_back():
    for text in ("capa1.weight[1:3, :] = 0", "capa1.weight[0, 1] += 0.25", "capa1.bias[0:3] = [0.5, 2, -1]",
                 "capa1.weight[:, 2] *= 0.5"):
        o = op(text)
        assert op(statement(o, state())) == o


def test_limit_of_statements():
    assert MAX_STATEMENTS == 256
    with pytest.raises(Problem):
        apply_ops(state(), [op("capa1.bias[0] = 1")] * 257, LIMITS)
