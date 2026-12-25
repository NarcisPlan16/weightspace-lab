"""Activations: by name, like PyTorch's, or as a formula. The text is never run as code."""
from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from functools import lru_cache

import torch
from torch import Tensor
from torch.nn import functional as F

from .problem import Problem

Fn = Callable[[Tensor], Tensor]
MAX_CHARS = 200

NAMED: dict[str, Fn] = {
    "identity": lambda x: x, "tanh": torch.tanh, "relu": torch.relu, "sigmoid": torch.sigmoid, "gelu": F.gelu,
    "silu": F.silu, "elu": F.elu, "selu": F.selu, "celu": F.celu, "mish": F.mish, "softplus": F.softplus,
    "softsign": F.softsign, "leaky_relu": F.leaky_relu, "relu6": F.relu6, "hardtanh": F.hardtanh,
    "hardswish": F.hardswish, "hardsigmoid": F.hardsigmoid, "logsigmoid": F.logsigmoid, "tanhshrink": F.tanhshrink,
    "softshrink": F.softshrink, "hardshrink": F.hardshrink,
}
_PLAIN = {k.replace("_", ""): k for k in NAMED}
_ONE = {k: getattr(torch, k) for k in ("exp", "log", "sqrt", "abs", "sin", "cos", "tanh", "sigmoid", "relu", "erf")}
_ONE["softplus"] = F.softplus
_TWO = {"min": torch.minimum, "max": torch.maximum}
FUNCTIONS = (*_ONE, *_TWO)
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: torch.pow}


def _build(n: ast.AST) -> Fn:
    match n:
        case ast.Name(id="x"):
            return lambda x: x
        case ast.Constant(value=v) if type(v) in (int, float):
            # As a tensor, a huge power gives infinity instead of an integer computation that never ends.
            return lambda x, v=float(v): x.new_tensor(v)
        case ast.UnaryOp(op=ast.USub() | ast.UAdd() as op, operand=a):
            f = _build(a)
            return (lambda x: -f(x)) if isinstance(op, ast.USub) else f
        case ast.BinOp(left=a, op=op, right=b) if type(op) in _BINARY:
            f, g, do = _build(a), _build(b), _BINARY[type(op)]
            return lambda x: do(f(x), g(x))
        case ast.Call(func=ast.Name(id=name), args=[a], keywords=[]) if name in _ONE:
            f, do = _build(a), _ONE[name]
            return lambda x: do(f(x))
        case ast.Call(func=ast.Name(id=name), args=[a, b], keywords=[]) if name in _TWO:
            f, g, do = _build(a), _build(b), _TWO[name]
            return lambda x: do(f(x), g(x))
    raise ValueError


@lru_cache(maxsize=512)
def _parse(spec: str) -> tuple[str, Fn]:
    plain = spec.strip().lower().replace("_", "")
    if plain in _PLAIN:
        name = _PLAIN[plain]
        return name, NAMED[name]
    shown = spec.strip()[:60]
    if len(spec) > MAX_CHARS:
        raise Problem(f"The formula “{shown}…” is longer than {MAX_CHARS} characters.",
                      f"La fórmula «{shown}…» passa de {MAX_CHARS} caràcters.", 422)
    text = " ".join(spec.split())
    try:
        if "#" in text:  # A comment would make the same formula look different.
            raise ValueError
        tree = ast.parse(text, mode="eval").body
        if not any(isinstance(n, ast.Name) and n.id == "x" for n in ast.walk(tree)):
            raise ValueError
        return text, _build(tree)
    except (SyntaxError, ValueError, OverflowError, MemoryError, RecursionError):
        raise Problem(f"The activation “{shown}” cannot be used. It must be a known name or a formula with x, numbers, "
                      f"+ - * / **, parentheses and {', '.join(FUNCTIONS)}.",
                      f"No es pot fer servir l'activació «{shown}». Ha de ser un nom conegut o una fórmula amb x, nombres, "
                      f"+ - * / **, parèntesis i {', '.join(FUNCTIONS)}.", 422) from None


def canonical(spec: str) -> str:
    """The name or formula, always written the same way."""
    return _parse(spec)[0]


def operations(spec: str) -> int:
    """Operations per value: one for a named function, and those written out in a formula."""
    text = canonical(spec)
    if text in NAMED:
        return 1
    return sum(isinstance(n, (ast.BinOp, ast.UnaryOp, ast.Call)) for n in ast.walk(ast.parse(text, mode="eval")))


def resolve(spec: str) -> Fn:
    return _parse(spec)[1]
