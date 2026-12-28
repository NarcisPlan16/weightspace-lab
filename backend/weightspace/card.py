"""The card of a model, `model.toml`: what it is for and how its network is built from the tensors of its file."""
from __future__ import annotations

import math
import re
import tomllib
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from .activations import resolve
from .problem import Problem, near

FILE = "model.toml"
TASKS = ("classification", "regression", "reconstruction", "other")
KINDS = ("layers", "python", "unknown")  # With "unknown", the layers are known but not how they connect.
TYPES = ("linear", "convolution", "embedding", "normalization", "activation", "dropout", "other")
SOURCES = ("recognised", "assumed", "user")
SPLITS = ("val", "test")


@dataclass(kw_only=True)
class LayerCard:
    type: str
    params: str = ""  # The prefix of its tensors: `encoder.0` for `encoder.0.weight` and `encoder.0.bias`.
    activation: str = ""  # A name or a formula, see `activations.py`.
    source: str = ""  # Where this comes from.


@dataclass(kw_only=True)
class Network:
    kind: str
    layers: list[LayerCard] = field(default_factory=list)
    entry: str = ""  # Of a network in Python, such as `network.py:build`.
    shape: list[int] = field(default_factory=list)  # Of one input, without the batch. Only if it cannot be deduced.
    python: str = ""  # Another interpreter, for code that needs it.


@dataclass(kw_only=True)
class Known:
    """A figure of the original weights that the user knows, to check that the network is computed well."""
    metric: str
    value: float
    split: str = "val"
    tolerance: float = 0.01  # Relative.


@dataclass(kw_only=True)
class Card:
    name: str
    task: str
    description: str = ""
    inputs: list[str] = field(default_factory=list)
    evaluation: str = ""
    network: Network
    known: Known | None = None


Path = tuple[str | int, ...]
_TOKEN = re.compile(r'''(?P<text>"""(?:\\.|[^\\])*?"""(?!")|\'\'\'.*?\'\'\'(?!')|"(?:\\.|[^"\\\n])*"|'[^'\n]*')|(?P<comment>#[^\n]*)'''
                    r'''|(?P<mark>[\[\]{}=,.\n])|(?P<space>[ \t\r]+)|(?P<bare>[^\s\[\]{}=,.#"']+)''', re.S)


def _lines(toml: str) -> dict[Path, int]:
    """The line of every table, key and array item of a valid TOML text, by its path: `tomllib` does not tell."""
    tokens, line = [], 1
    for m in _TOKEN.finditer(toml):
        if m.lastgroup not in ("space", "comment"):
            tokens.append((m.lastgroup, m[0], line))
        line += m[0].count("\n")
    tokens.append(("mark", "\n", line))
    at: dict[Path, int] = {}
    arrays: dict[Path, int] = {}  # How many tables each array of tables has so far.
    i = 0

    def take(mark: str) -> bool:
        nonlocal i
        found = i < len(tokens) and tokens[i][:2] == ("mark", mark)
        i += found
        return found

    def key() -> Path:
        nonlocal i
        parts = []
        while True:
            kind, word, _ = tokens[i]
            parts.append(tomllib.loads(f"k={word}")["k"] if kind == "text" else word)
            i += 1
            if not take("."):
                return tuple(parts)

    def note(path: Path, n: int) -> None:
        for end in range(1, len(path) + 1):
            at.setdefault(path[:end], n)

    def pair(table: Path) -> None:
        n = tokens[i][2]
        path = table + key()
        take("=")
        note(path, n)
        value(path)

    def value(path: Path) -> None:
        nonlocal i
        if take("["):
            n = 0
            while not take("]"):
                if not (take("\n") or take(",")):
                    note((*path, n), tokens[i][2])
                    value((*path, n))
                    n += 1
        elif take("{"):
            while not take("}"):
                if not take(","):
                    pair(path)
        else:
            while tokens[i][0] != "mark" or tokens[i][1] == ".":
                i += 1

    table: Path = ()
    while i < len(tokens):
        if take("\n"):
            continue
        n = tokens[i][2]
        if not take("["):
            pair(table)
            continue
        many = take("[")
        parts, table = key(), ()
        for k, part in enumerate(parts):
            table += (part,)
            if many and k == len(parts) - 1:
                arrays[table] = arrays.get(table, 0) + 1
            if table in arrays:
                note(table, n)
                table += (arrays[table] - 1,)
        note(table, n)
        at[table] = n  # Its heading, even if a table inside it came first.
        take("]")
        take("]")
    return at


def _wrong(line: int, en: str, ca: str) -> Problem:
    return Problem(f"{FILE}, line {line}: {en}", f"{FILE}, línia {line}: {ca}", 422)


_SHAPES = {
    "text": (lambda v: isinstance(v, str), "a text", "un text"),
    "texts": (lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v), "a list of texts", "una llista de textos"),
    "table": (lambda v: isinstance(v, dict), "a table", "una taula"),
    "tables": (lambda v: isinstance(v, list) and all(isinstance(x, dict) for x in v), "a list of tables", "una llista de taules"),
    "sizes": (lambda v: isinstance(v, list) and all(type(x) is int and x > 0 for x in v),
              "a list of positive whole numbers", "una llista de nombres enters positius"),
    "number": (lambda v: _finite(v), "a finite number", "un nombre finit"),
}


def _finite(v: Any) -> bool:
    try:
        return type(v) in (int, float) and math.isfinite(v)
    except OverflowError:  # A huge integer.
        return False


class _Reader:
    """Checks what a card says. `wrong` says where a mistake is, which depends on where the card comes from."""

    def __init__(self, wrong: Callable[[Path, str, str], Problem]):
        self.wrong = wrong

    def table(self, data: dict[str, Any], path: Path, keys: dict[str, str], required: tuple[str, ...]) -> None:
        for k, v in data.items():
            if k not in keys:
                en, ca = near(k, keys)
                raise self.wrong((*path, k), f"there is no key “{k}”.{en}", f"no hi ha cap clau «{k}».{ca}")
            fits, en, ca = _SHAPES[keys[k]]
            if not fits(v):
                raise self.wrong((*path, k), f"“{k}” must be {en}.", f"«{k}» ha de ser {ca}.")
        for k in required:
            if k not in data or data[k] == "":
                raise self.wrong(path, f"“{k}” is missing.", f"falta «{k}».")

    def choice(self, data: dict[str, Any], path: Path, key: str, options: tuple[str, ...]) -> None:
        if key in data and data[key] not in options:
            en, ca = near(data[key], options)
            raise self.wrong((*path, key), f"“{key}” cannot be “{data[key]}”.{en}", f"«{key}» no pot ser «{data[key]}».{ca}")

    def layer(self, data: dict[str, Any], path: Path) -> LayerCard:
        self.table(data, path, dict.fromkeys(("type", "params", "activation", "source"), "text"), ("type",))
        self.choice(data, path, "type", TYPES)
        self.choice(data, path, "source", SOURCES)
        kind = data["type"]
        if kind == "activation":
            if "params" in data:
                raise self.wrong((*path, "params"), "a layer of type “activation” has no “params”.",
                                 "una capa de tipus «activation» no té «params».")
            self.table(data, path, dict.fromkeys(data, "text"), ("activation",))
        elif kind != "dropout":  # Which has no tensors.
            self.table(data, path, dict.fromkeys(data, "text"), ("params",))
        if data.get("activation"):
            try:
                resolve(data["activation"])
            except Problem as e:
                raise self.wrong((*path, "activation"), e.en, e.ca) from None
        return LayerCard(**data)

    def network(self, data: dict[str, Any]) -> Network:
        path = ("network",)
        keys = {"kind": "text", "layers": "tables", "entry": "text", "shape": "sizes", "python": "text"}
        self.table(data, path, keys, ("kind",))
        self.choice(data, path, "kind", KINDS)
        if data["kind"] == "python":
            self.table(data, path, keys, ("entry",))
        elif "entry" in data:
            raise self.wrong((*path, "entry"), "“entry” is only for kind = \"python\".", "«entry» només és per a kind = \"python\".")
        layers = [self.layer(x, (*path, "layers", n)) for n, x in enumerate(data.get("layers", []))]
        return Network(kind=data["kind"], layers=layers, entry=data.get("entry", ""), shape=data.get("shape", []),
                       python=data.get("python", ""))

    def known(self, data: dict[str, Any]) -> Known:
        path = ("known",)
        self.table(data, path, {"metric": "text", "value": "number", "split": "text", "tolerance": "number"}, ("metric", "value"))
        self.choice(data, path, "split", SPLITS)
        if data.get("tolerance", 0) < 0:
            raise self.wrong((*path, "tolerance"), "“tolerance” cannot be negative.", "«tolerance» no pot ser negativa.")
        return Known(**{k: float(v) if k in ("value", "tolerance") else v for k, v in data.items()})

    def card(self, data: dict[str, Any]) -> Card:
        self.table(data, (), {"name": "text", "task": "text", "description": "text", "inputs": "texts", "evaluation": "text",
                              "network": "table", "known": "table"}, ("name", "task", "network"))
        self.choice(data, (), "task", TASKS)
        known = self.known(data["known"]) if "known" in data else None
        return Card(**{**data, "network": self.network(data["network"]), "known": known})


def read(text: str) -> Card:
    toml = text.removeprefix("\ufeff").replace("\r\n", "\n")
    try:
        data = tomllib.loads(toml)
    except (tomllib.TOMLDecodeError, RecursionError) as e:
        where = re.search(r" \(at (?:line (\d+), column \d+|end of document)\)$", str(e))
        detail = str(e)[:where.start()] if where else str(e)
        line = int(where[1]) if where and where[1] else toml.rstrip().count("\n") + 1
        raise _wrong(line, f"this is not valid TOML ({detail}).", f"això no és TOML vàlid ({detail}).") from None
    at = _lines(toml)

    def wrong(path: Path, en: str, ca: str) -> Problem:
        """At the line of `path`, or of the nearest table that holds it."""
        while path and path not in at:
            path = path[:-1]
        return _wrong(at.get(path, 1), en, ca)

    return _Reader(wrong).card(data)


def _filled(value: Any) -> Any:
    """Without the empty values, which are the defaults."""
    if isinstance(value, dict):
        return {k: _filled(v) for k, v in value.items() if v not in (None, "", [])}
    return [_filled(x) if isinstance(x, dict) else x for x in value] if isinstance(value, list) else value


def from_dict(data: Any) -> Card:
    """A card that arrives as JSON, checked like one of a file. Errors name the layer and the key."""
    def wrong(path: Path, en: str, ca: str) -> Problem:
        if path[:2] != ("network", "layers") or len(path) < 3:
            return Problem(f"Card: {en}", f"Fitxa: {ca}", 422)
        layer = data["network"]["layers"][path[2]]
        name = f" ({layer['params']})" if isinstance(layer.get("params"), str) and layer["params"] else ""
        return Problem(f"Layer {path[2] + 1}{name}: {en}", f"Capa {path[2] + 1}{name}: {ca}", 422)

    if not isinstance(data, dict):
        raise wrong((), "it must be a table.", "ha de ser una taula.")
    return _Reader(wrong).card(_filled(data))


def to_dict(card: Card) -> dict[str, Any]:
    """With every key, to be sent as JSON."""
    return asdict(card)


_ESCAPES = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\t": "\\t", "\n": "\\n", "\f": "\\f", "\r": "\\r"}


def _text(s: str) -> str:
    return '"' + "".join(_ESCAPES.get(c) or (f"\\u{ord(c):04X}" if c < " " or c == "\x7f" else c) for c in s) + '"'


def _pairs(item: Any, *keys: str) -> list[str]:
    """Without the empty ones, which are the defaults."""
    return [f"{k} = {_text(getattr(item, k))}" for k in keys if getattr(item, k)]


def write(card: Card) -> str:
    out = _pairs(card, "name", "task", "description")
    if card.inputs:
        out.append(f"inputs = [{', '.join(map(_text, card.inputs))}]")
    out += [*_pairs(card, "evaluation"), "", "[network]", *_pairs(card.network, "kind", "entry", "python")]
    if card.network.shape:
        out.append(f"shape = [{', '.join(map(str, card.network.shape))}]")
    for x in card.network.layers:
        out += ["", "[[network.layers]]", *_pairs(x, "type", "params", "activation", "source")]
    if k := card.known:
        out += ["", "[known]", f"metric = {_text(k.metric)}", f"value = {float(k.value)!r}"]
        out += _pairs(k, "split") if k.split != Known.split else []
        out += [f"tolerance = {float(k.tolerance)!r}"] if k.tolerance != Known.tolerance else []
    return "\n".join(out) + "\n"
