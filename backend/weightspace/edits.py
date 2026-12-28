"""Changes by blocks: statements like `capa2.weight[:, 3] *= 0.5`. The text is read, never run as code."""
from __future__ import annotations

import ast
import math
import re
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

import torch

from . import matrices
from .maps import differs
from .problem import Problem

State = dict[str, torch.Tensor]
# {"param", "rows": [a, b], "cols": [a, b] | None, "op": "set" | "mul" | "add", "value": float | list}. A parameter of more than
# two dimensions also has "rest": [[a, b], ...], one range for each of the others. With "op": "matrix", the whole parameter is
# replaced: "value" is None and "ref" says which file has the values.
Op = dict[str, Any]

MAX_ABS = 100.0
MAX_CHARS = 300
MAX_LIST = 64
MAX_STATEMENTS = 256


@dataclass(frozen=True)
class Limits:
    """What a protocol accepts from its statements. None is no limit. The core only requires finite values."""
    statements: int | None = MAX_STATEMENTS
    values: int | None = MAX_LIST  # In a list.
    most: float | None = MAX_ABS  # Absolute value of a resulting weight.

    @property
    def chars(self) -> int | None:
        return MAX_CHARS if self.values == MAX_LIST else self.values and MAX_CHARS + 24 * self.values


LIMITS = Limits()
FREE = Limits(None, None, None)

_SIGNS = {"set": "=", "mul": "*=", "add": "+="}


def _bad(n: int, text: str, en: str, ca: str) -> Problem:
    shown = text.strip()[:80]
    return Problem(f"Statement {n} “{shown}”: {en}", f"Sentència {n} «{shown}»: {ca}", 422)


def _number(node: ast.AST) -> float:
    sign = 1.0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign, node = -1.0 if isinstance(node.op, ast.USub) else 1.0, node.operand
    if not (isinstance(node, ast.Constant) and type(node.value) in (int, float)):
        raise ValueError
    value = sign * float(node.value)
    if not math.isfinite(value):
        raise ValueError
    return value


def _whole(node: ast.AST | None, default: int) -> int:
    if node is None:
        return default
    if not (isinstance(node, ast.Constant) and type(node.value) is int):
        raise ValueError
    return node.value


def _span(node: ast.AST, length: int) -> list[int]:
    if isinstance(node, ast.Slice):
        if node.step is not None:
            raise ValueError
        a, b = _whole(node.lower, 0), _whole(node.upper, length)
    else:
        a = _whole(node, 0)
        b = a + 1
    if not 0 <= a < b <= length:
        raise IndexError
    return [a, b]


def spans(op: Op) -> list[list[int]]:
    """The range of each dimension."""
    return [op["rows"], *([] if op["cols"] is None else [op["cols"]]), *(op.get("rest") or [])]


def _ranges(found: list[list[int]]) -> dict[str, Any]:
    """The same the other way round, as an operation has them."""
    return {"rows": found[0], "cols": found[1] if len(found) > 1 else None, **({"rest": found[2:]} if len(found) > 2 else {})}


def size(op: Op) -> int:
    """How many weights the statement touches."""
    return math.prod(b - a for a, b in spans(op))


def covers(op: Op, param: str, index: list[int]) -> bool:
    found = spans(op)
    return op["param"] == param and len(index) == len(found) and all(a <= i < b for i, (a, b) in zip(index, found))


def split(ops: list[Op]) -> tuple[list[Op], list[dict[str, Any]]]:
    """An `=` over one weight is an ordinary change by weight, so it is listed, discarded and remembered like any other.
    If a later operation touches the same weight it stays an operation, to keep the order."""
    kept, changes = [], []
    for n, op in enumerate(ops):
        index = [a for a, _ in spans(op)]
        if op["op"] != "set" or size(op) != 1 or any(covers(later, op["param"], index) for later in ops[n + 1:]):
            kept.append(op)
            continue
        value = op["value"]
        changes.append({**{k: v for k, v in op.items() if k not in ("rows", "cols", "rest", "op", "value", "param")},
                        "param": op["param"], "index": index, "after": value[0] if isinstance(value, list) else value})
    return kept, changes


def fixed(state: State, name: str, locked: Collection[str] = ()) -> tuple[str, str] | None:
    """Why a parameter cannot be changed, in both languages, or None if it can. `locked` are the internal memories of the network."""
    t = state[name]
    if not t.dim():
        return f"{name} is a single number (a scalar), which cannot be changed.", f"{name} és un sol número (un escalar), que no es pot canviar."
    if name in locked or not t.is_floating_point():
        return (f"{name} is an internal memory of the network, not a weight, and cannot be changed.",
                f"{name} és una memòria interna de la xarxa, no un pes, i no es pot canviar.")
    return None


def _shape(state: State, name: str, n: int, text: str, locked: Collection[str]) -> torch.Size:
    if name not in state:
        raise _bad(n, text, f"there is no parameter “{name}”.", f"no existeix cap paràmetre «{name}».")
    if why := fixed(state, name, locked):
        raise _bad(n, text, *why)
    return state[name].shape


def _fit_list(op: Op, n: int, text: str, limits: Limits) -> None:
    if not isinstance(op["value"], list):
        return
    if limits.values is not None and len(op["value"]) > limits.values:
        raise _bad(n, text, f"a list has at most {limits.values} values.", f"una llista té com a màxim {limits.values} valors.")
    lengths = [b - a for a, b in spans(op)]
    if sum(x > 1 for x in lengths) > 1:
        if len(lengths) > 2:
            raise _bad(n, text, "a list only fits weights along one dimension: every other range must take one position.",
                       "una llista només val per a pesos al llarg d'una dimensió: els altres rangs han de prendre una sola posició.")
        raise _bad(n, text, "a list only fits part of one row, one column or a bias.",
                   "una llista només val per a una part d'una fila, d'una columna o d'un biaix.")
    if len(op["value"]) != size(op):
        raise _bad(n, text, f"the range has {size(op)} weights and the list has {len(op['value'])} values.",
                   f"el rang té {size(op)} pesos i la llista té {len(op['value'])} valors.")


def parse_statement(text: str, state: State, n: int = 1, limits: Limits = LIMITS, locked: Collection[str] = ()) -> Op:
    """Reads one statement. `n` is its position, for the error message."""
    if not isinstance(text, str) or (limits.chars is not None and len(text) > limits.chars):
        raise _bad(n, str(text), f"it must be a text of at most {limits.chars or MAX_CHARS} characters.",
                   f"ha de ser un text de {limits.chars or MAX_CHARS} caràcters com a màxim.")
    form = ("expected name[range] followed by =, *=, += or -= and a number or a list of numbers.",
            "s'esperava nom[rang] seguit de =, *=, += o -= i un número o una llista de números.")
    # Parameter names have dots, so they are split off and checked against the model; only the rest is parsed.
    found = re.fullmatch(r"\s*([^\[\]=]+?)\s*\[([^\[\]]*)\]\s*(=|\*=|\+=|-=)(.*)", text, re.DOTALL)
    if not found:
        raise _bad(n, text, *form)
    name, index, sign, value = found.groups()
    shape = _shape(state, name, n, text, locked)
    try:
        where = ast.parse(f"_[{index}]", mode="eval").body.slice
        parts = where.elts if isinstance(where, ast.Tuple) else [where]
        if len(parts) != len(shape):
            raise _bad(n, text, f"{name} needs {len(shape)} ranges, as its shape is {list(shape)}.",
                       f"{name} necessita {len(shape)} rangs, perquè té forma {list(shape)}.")
        found = [_span(p, s) for p, s in zip(parts, shape)]
        node = ast.parse(value.strip(), mode="eval").body
        if isinstance(node, ast.List):
            if not node.elts:
                raise ValueError
            number: float | list[float] = [_number(x) for x in node.elts]
        else:
            number = _number(node)
    except IndexError:
        raise _bad(n, text, f"the range is outside {name}, of shape {list(shape)}. Ranges start at 0 and leave out the end.",
                   f"el rang no és dins de {name}, de forma {list(shape)}. Els rangs comencen a 0 i no inclouen el final.") from None
    except (SyntaxError, ValueError, OverflowError, MemoryError, RecursionError):
        raise _bad(n, text, *form) from None
    if sign == "-=":
        number = [-x for x in number] if isinstance(number, list) else -number
    op = {"param": name, **_ranges(found),
          "op": {"=": "set", "*=": "mul", "+=": "add", "-=": "add"}[sign], "value": number}
    _fit_list(op, n, text, limits)
    return op


def check_op(state: State, op: Op, n: int = 1, locked: Collection[str] = ()) -> Op:
    """Validates an operation that arrives already built: from the interface or from a saved version.
    Returns it with the value as floats; any other field is kept."""
    text = str({k: op.get(k) for k in ("param", "rows", "cols", "rest", "op", "value") if k != "rest" or k in op})
    name = op.get("param")
    shape = _shape(state, name, n, text, locked)
    op = {k: v for k, v in op.items() if k != "rest" or v is not None}

    def span(v: Any, length: int) -> bool:
        return isinstance(v, list) and len(v) == 2 and all(type(i) is int for i in v) and 0 <= v[0] < v[1] <= length

    rest = op.get("rest", [])
    ok = span(op.get("rows"), shape[0]) and (op.get("cols") is None if len(shape) == 1 else span(op.get("cols"), shape[1]))
    ok = ok and isinstance(rest, list) and len(rest) == len(shape[2:]) and all(map(span, rest, shape[2:]))
    if op.get("op") == "matrix":
        ok = ok and spans(op) == [[0, s] for s in shape]
        if not ok or tuple(matrices.load(op.get("ref")).shape) != tuple(shape):
            raise _bad(n, text, f"the matrix must have the shape of {name}, {list(shape)}.",
                       f"la matriu ha de tenir la forma de {name}, {list(shape)}.")
        return whole(state, name, op["ref"], {k: v for k, v in op.items() if k in ("author", "reason")})
    value = op.get("value")
    values = value if isinstance(value, list) else [value]
    ok = ok and op.get("op") in _SIGNS and bool(values) and all(type(x) in (int, float) and math.isfinite(x) for x in values)
    if not ok:
        raise _bad(n, text, f"it is not a valid operation on {name}, of shape {list(shape)}.",
                   f"no és una operació vàlida sobre {name}, de forma {list(shape)}.")
    out = {**op, "value": [float(x) for x in value] if isinstance(value, list) else float(value)}
    _fit_list(out, n, text, FREE)
    return out


def whole(state: State, name: str, ref: str, extra: dict[str, Any]) -> Op:
    """The operation that replaces a parameter, with how many weights change and the biggest change."""
    old, new = state[name], matrices.load(ref)
    # What stops or starts being finite is the biggest change there is.
    jump = torch.where(differs(new, old), (new.double() - old.double()).abs().nan_to_num(nan=math.inf, posinf=math.inf), 0.0)
    index = torch.unravel_index(jump.argmax(), jump.shape)
    return {"param": name, **_ranges([[0, s] for s in old.shape]), "op": "matrix",
            "value": None, "ref": ref, "count": int(differs(new, old).sum()),
            "top": {"index": [int(i) for i in index], "before": float(old[index]), "after": float(new[index])}, **extra}


def statement(op: Op, state: State) -> str:
    """The operation written as a statement, always the same way."""
    if op["op"] == "matrix":
        return f"{op['param']} = a new matrix ({size(op)} weights)"

    def span(v: list[int], length: int) -> str:
        if v == [0, length] and length > 1:
            return ":"
        return str(v[0]) if v[1] - v[0] == 1 else f"{v[0]}:{v[1]}"

    shape = state[op["param"]].shape
    index = ", ".join(map(span, spans(op), shape))
    value = op["value"]
    written = f"[{', '.join(map(_short, value))}]" if isinstance(value, list) else _short(value)
    return f"{op['param']}[{index}] {_SIGNS[op['op']]} {written}"


def _short(x: float) -> str:
    text = repr(float(x))
    return text[:-2] if text.endswith(".0") else text


def own(new: State, base: State, name: str) -> torch.Tensor:
    """The tensor of `new` that can be written on, copied the first time if it is still the one of `base`."""
    if new[name] is base[name]:
        new[name] = base[name].clone()
    return new[name]


def apply_ops(state: State, ops: list[Op], limits: Limits = FREE) -> State:
    """The weights after the operations, in order. The input is not modified: only the parameters that change are copied."""
    if limits.statements is not None and len(ops) > limits.statements:
        raise Problem(f"There are {len(ops)} statements and the maximum is {limits.statements}.",
                      f"Hi ha {len(ops)} sentències i el màxim és {limits.statements}.", 422)
    new = dict(state)
    for n, op in enumerate(ops, 1):
        t = own(new, state, op["param"])
        where = tuple(slice(*s) for s in spans(op))
        value = matrices.load(op["ref"]) if op["op"] == "matrix" else op["value"]
        if isinstance(value, list):
            value = torch.tensor(value, dtype=t.dtype).reshape(t[where].shape)
        result = value if op["op"] in ("set", "matrix") else t[where] * value if op["op"] == "mul" else t[where] + value
        t[where] = result
        if not bool(torch.isfinite(t[where]).all()):
            raise _bad(n, statement(op, state), "some value is not finite.", "algun valor no és finit.")
        if limits.most is not None and not bool((t[where].abs() <= limits.most).all()):
            most = f"{limits.most:g}"
            raise _bad(n, statement(op, state), f"some value ends up outside −{most} to {most}.",
                       f"algun valor queda fora de −{most} a {most}.")
    return new
