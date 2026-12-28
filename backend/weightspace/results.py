"""What measuring some weights gives, the same for any network:

    {"split": "val", "metrics": {"error": 0.12}, "measured_with": {"network": "…", "evaluation": "…"},
     "examples": [{"id": 0, "ok": True, "output": 1}], "views": [{"kind": "boundary", …}], "part": "explore"}

Only `split` and `metrics` are always there. An example is told from the others by its `id`, its position in the split; `ok`
says whether the network gets it right. A view is data for one of the panels that the interface knows. `part` is the half of
validation it was measured on, if it was only one.

What an evaluation in Python returns, an endpoint answers or a file brings is the same without `split`, `measured_with` and `part`,
and with an optional "format": 1. `check_result` is the only door: nothing from outside is used before going through it."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
from typing import Any

import torch

from .i18n import tr
from .problem import Problem, near

FORMAT = 1
MAX_METRICS, MAX_EXAMPLES, MAX_VIEWS = 50, 20_000, 10
MAX_TEXT = 300
Where = tuple[str, str]  # What the result comes from, in English and Catalan, such as "evaluation.py".

Result = dict[str, Any]
BROKEN = "broken"  # The only metric that needs two results: how many examples the second one gets wrong and the first did not.


def fingerprint(value: Any, *tensors: torch.Tensor) -> str:
    """The same for the same content. It says whether two results were measured with the same thing."""
    digest = hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())
    for t in tensors:
        digest.update(t.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()[:16]


def compare(base: Result, result: Result) -> tuple[list[int], list[int], list[int]]:
    """The examples fixed, broken and still wrong, by their `id`."""
    if base.get("part") != result.get("part"):
        raise ValueError("Results on different parts of validation cannot be compared.")
    before = {x["id"]: x["ok"] for x in base["examples"]}
    now = [(x["id"], before[x["id"]], x["ok"]) for x in result["examples"]]
    return ([i for i, a, b in now if b and not a], [i for i, a, b in now if a and not b], [i for i, a, b in now if not a and not b])


def score(metric: str, base: Result, result: Result) -> float:
    """The value of a metric. KeyError if the result does not have it, like one of a version saved long ago."""
    return len(compare(base, result)[1]) if metric == BROKEN else result["metrics"][metric]


def summary(result: Result) -> Result:
    """The figures of a result, without the detail: what the log keeps and what is told of each half of validation."""
    marks = [x["ok"] for x in result.get("examples", []) if "ok" in x]
    return {"metrics": result["metrics"], **({"examples": {"ok": sum(marks), "total": len(marks)}} if marks else {})}


_ID = re.compile(r"[A-Za-z_][\w.-]{0,39}")
HERE: Where = ("Result", "Resultat")


class _Check:
    """Reads what comes from outside. Every error says the exact field."""

    def __init__(self, where: Where):
        self.where = where

    def wrong(self, path: str, en: str, ca: str) -> Problem:
        name = f" {path}" if path else ""
        return Problem(f"{self.where[0]}:{name} {en}", f"{self.where[1]}:{name} {ca}", 422)

    def table(self, x: Any, path: str, keys: tuple[str, ...], required: tuple[str, ...] = ()) -> dict[str, Any]:
        if not isinstance(x, dict):
            raise self.wrong(path, "must be an object.", "ha de ser un objecte.")
        for k in x:
            if k not in keys:
                en, ca = near(str(k), keys)
                raise self.wrong(path, f"has an unknown key “{k}”.{en}", f"té una clau desconeguda, «{k}».{ca}")
        for k in required:
            if x.get(k) is None:
                raise self.wrong(f"{path}.{k}".lstrip("."), "is missing.", "hi falta.")
        return x

    def number(self, x: Any, path: str, none: bool = False) -> float | int | None:
        if x is None and none:
            return None
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise self.wrong(path, "must be a finite number.", "ha de ser un número finit.")
        return x

    def text(self, x: Any, path: str) -> str | dict[str, str]:
        """A text, or one for each language."""
        both = isinstance(x, dict) and set(x) == {"en", "ca"} and all(isinstance(v, str) for v in x.values())
        if not both and not isinstance(x, str):
            raise self.wrong(path, "must be a text, or {\"en\", \"ca\"}.", "ha de ser un text, o {\"en\", \"ca\"}.")
        return {k: v[:MAX_TEXT] for k, v in x.items()} if both else x[:MAX_TEXT]

    def items(self, x: Any, path: str, read: Callable[[Any, str], Any], most: int, least: int = 0) -> list[Any]:
        if not isinstance(x, list):
            raise self.wrong(path, "must be a list.", "ha de ser una llista.")
        if not least <= len(x) <= most:
            raise self.wrong(path, f"must have between {least} and {most} items, and has {len(x)}.",
                             f"ha de tenir entre {least} i {most} elements, i en té {len(x)}.")
        return [read(v, f"{path}[{i}]") for i, v in enumerate(x)]

    def numbers(self, x: Any, path: str, most: int, least: int = 0, none: bool = False) -> list[Any]:
        return self.items(x, path, lambda v, p: self.number(v, p, none), most, least)

    def count(self, x: Any, path: str) -> int:
        if type(x) is not int or x < 0:
            raise self.wrong(path, "must be a whole number, 0 or more.", "ha de ser un enter, 0 o més.")
        return x

    def example(self, x: Any, path: str) -> dict[str, Any]:
        self.table(x, path, ("id", "ok", "output", "error", "group"), ("id",))
        self.count(x["id"], f"{path}.id")
        if x.get("ok") is not None and type(x["ok"]) is not bool:
            raise self.wrong(f"{path}.ok", "must be true or false.", "ha de ser true o false.")
        if x.get("error") is not None:
            self.number(x["error"], f"{path}.error")
        try:
            size = len(json.dumps(x, allow_nan=False))
        except (TypeError, ValueError):
            raise self.wrong(path, "has something that is not finite or cannot be written as JSON.",
                             "té alguna cosa que no és finita o que no es pot escriure com a JSON.") from None
        if size > 2000:
            raise self.wrong(path, "is too large: at most 2000 characters.", "és massa gran: com a màxim, 2000 caràcters.")
        return {k: v for k, v in x.items() if v is not None}

    def series(self, x: Any, path: str, key: str, most: int, whole: bool) -> list[dict[str, Any]]:
        def one(v: Any, p: str) -> dict[str, Any]:
            self.table(v, p, ("name", key), ("name", key))
            return {"name": self.text(v["name"], f"{p}.name"), key: self.items(v[key], f"{p}.{key}", self.count, most) if whole
                    else self.numbers(v[key], f"{p}.{key}", most, none=True)}

        out = self.items(x, path, one, 8, 1)
        for i, v in enumerate(out):
            if len(v[key]) != len(out[0][key]):
                raise self.wrong(f"{path}[{i}].{key}", "must be as long as the first one.", "ha de ser tan llarga com la primera.")
        return out

    def square(self, x: Any, path: str, rows: int, cols: int, cell: Callable[[Any, str], Any]) -> list[list[Any]]:
        out = self.items(x, path, lambda v, p: self.items(v, p, cell, max(cols, 1)), rows)
        for i, r in enumerate(out):
            if len(r) != cols:
                raise self.wrong(f"{path}[{i}]", f"must have {cols} items, and has {len(r)}.", f"ha de tenir {cols} elements, i en té {len(r)}.")
        return out

    def view(self, x: Any, path: str) -> dict[str, Any]:
        if not isinstance(x, dict) or not isinstance(x.get("kind"), str):
            raise self.wrong(path, "must be an object with a “kind”.", "ha de ser un objecte amb un «kind».")
        read = getattr(self, f"_{x['kind']}", None) if x["kind"] in KINDS else None
        if not read:  # Of a newer producer: the interface leaves it out.
            try:
                if len(json.dumps(x, allow_nan=False)) > 1_000_000:
                    raise self.wrong(path, "is too large.", "és massa gran.")
            except (TypeError, ValueError):
                raise self.wrong(path, "cannot be written as JSON.", "no es pot escriure com a JSON.") from None
            return x
        self.table(x, path, ("kind", "title", *KINDS[x["kind"]][0]), KINDS[x["kind"]][1])
        out = {"kind": x["kind"], **read({k: v for k, v in x.items() if v is not None}, path)}
        for k in ("title", "x_label", "y_label"):
            if x.get(k) is not None:
                out[k] = self.text(x[k], f"{path}.{k}")
        if x.get("threshold") is not None:
            out["threshold"] = self.number(x["threshold"], f"{path}.threshold")
        return out

    def _table(self, x: dict[str, Any], path: str) -> dict[str, Any]:
        def cell(v: Any, p: str) -> Any:
            return self.number(v, p, True) if v is None or isinstance(v, (int, float)) else self.text(v, p)

        columns = self.items(x["columns"], f"{path}.columns", self.text, 20, 1)
        return {"columns": columns, "rows": self.square(x["rows"], f"{path}.rows", 500, len(columns), cell)}

    def _lines(self, x: dict[str, Any], path: str) -> dict[str, Any]:
        out: dict[str, Any] = {"series": self.series(x["series"], f"{path}.series", "y", 5000, False)}
        if "x" in x:
            out["x"] = self.numbers(x["x"], f"{path}.x", 5000)
            if len(out["x"]) != len(out["series"][0]["y"]):
                raise self.wrong(f"{path}.x", "must be as long as each series.", "ha de ser tan llarga com cada sèrie.")
        return out

    def _distribution(self, x: dict[str, Any], path: str) -> dict[str, Any]:
        edges = self.numbers(x["edges"], f"{path}.edges", 201, 2)
        if any(a >= b for a, b in zip(edges, edges[1:])):
            raise self.wrong(f"{path}.edges", "must go up.", "han d'anar de menys a més.")
        series = self.series(x["series"], f"{path}.series", "counts", 200, True)
        if len(series[0]["counts"]) != len(edges) - 1:
            raise self.wrong(f"{path}.series[0].counts", f"must have {len(edges) - 1} items, one less than “edges”.",
                             f"ha de tenir {len(edges) - 1} elements, un menys que «edges».")
        return {"edges": edges, "series": series}

    def _confusion(self, x: dict[str, Any], path: str) -> dict[str, Any]:
        labels = self.items(x["labels"], f"{path}.labels", self.text, 50, 1)
        counts = self.square(x["counts"], f"{path}.counts", 50, len(labels), self.count)
        if len(counts) != len(labels):
            raise self.wrong(f"{path}.counts", f"must have {len(labels)} rows.", f"ha de tenir {len(labels)} files.")
        return {"labels": labels, "counts": counts}

    def _boundary(self, x: dict[str, Any], path: str) -> dict[str, Any]:
        grid = self.items(x["grid"], f"{path}.grid", lambda v, p: self.numbers(v, p, 200, 2), 200, 2)
        out: dict[str, Any] = {"grid": self.square(grid, f"{path}.grid", 200, len(grid[0]), self.number)}
        if ("bounds" in x) != ("points" in x):
            raise self.wrong(path, "needs both “bounds” and “points”, or neither.", "necessita «bounds» i «points», o cap dels dos.")
        if "points" in x:
            out["bounds"] = self.numbers(x["bounds"], f"{path}.bounds", 4, 4)
            if out["bounds"][0] >= out["bounds"][2] or out["bounds"][1] >= out["bounds"][3]:
                raise self.wrong(f"{path}.bounds", "must be [x0, y0, x1, y1], with x0 < x1 and y0 < y1.",
                                 "ha de ser [x0, y0, x1, y1], amb x0 < x1 i y0 < y1.")
            p = self.table(x["points"], f"{path}.points", ("x", "y"), ("x", "y"))
            out["points"] = {"x": self.items(p["x"], f"{path}.points.x", lambda v, q: self.numbers(v, q, 2, 2), MAX_EXAMPLES),
                             "y": self.items(p["y"], f"{path}.points.y", self.count, MAX_EXAMPLES)}
            if len(out["points"]["x"]) != len(out["points"]["y"]):
                raise self.wrong(f"{path}.points", "must have as many “x” as “y”.", "ha de tenir tantes «x» com «y».")
        return out


# The keys of each kind of view, besides `kind` and `title`, and those that cannot be missing.
KINDS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "table": (("columns", "rows"), ("columns", "rows")),
    "lines": (("x", "series", "threshold", "x_label", "y_label"), ("series",)),
    "distribution": (("edges", "series", "threshold", "x_label", "y_label"), ("edges", "series")),
    "confusion": (("labels", "counts"), ("labels", "counts")),
    "boundary": (("grid", "bounds", "points"), ("grid",)),
}


def check_result(raw: Any, metrics: list[dict[str, Any]] | None = None, where: Where = HERE) -> dict[str, Any]:
    """A result from outside, clean and without its `format`, or a Problem that names the field. With `metrics`, the
    definitions that were declared, it must have those and no other."""
    c = _Check(where)
    c.table(raw, "", ("format", "metrics", "examples", "views"), ("metrics",))
    if raw.get("format", FORMAT) != FORMAT:
        raise c.wrong("format", f"must be {FORMAT}: another version is not known here.", f"ha de ser {FORMAT}: aquí no se'n coneix cap altra versió.")
    if not isinstance(raw["metrics"], dict) or not 1 <= len(raw["metrics"]) <= MAX_METRICS:
        raise c.wrong("metrics", f"must be an object with 1 to {MAX_METRICS} figures.", f"ha de ser un objecte amb entre 1 i {MAX_METRICS} xifres.")
    known = None if metrics is None else [m["id"] for m in metrics if m["id"] != BROKEN]
    for k, v in raw["metrics"].items():
        if not isinstance(k, str) or not _ID.fullmatch(k) or k == BROKEN:
            raise c.wrong("metrics", f"cannot have one called “{k}”.", f"no en pot tenir cap que es digui «{k}».")
        if known is not None and k not in known:
            en, ca = near(k, known)
            raise c.wrong(f"metrics.{k}", f"was not declared.{en}", f"no s'havia declarat.{ca}")
        c.number(v, f"metrics.{k}")
    for k in known or ():
        if k not in raw["metrics"]:
            raise c.wrong(f"metrics.{k}", "is missing, although it was declared.", "hi falta, tot i que s'havia declarat.")
    out: dict[str, Any] = {"metrics": dict(raw["metrics"])}
    if raw.get("examples") is not None:
        out["examples"] = c.items(raw["examples"], "examples", c.example, MAX_EXAMPLES)
        if len({x["id"] for x in out["examples"]}) < len(out["examples"]):
            raise c.wrong("examples", "has the same “id” more than once.", "té el mateix «id» més d'una vegada.")
    if raw.get("views") is not None:
        out["views"] = c.items(raw["views"], "views", c.view, MAX_VIEWS)
    return out


def check_metrics(raw: Any, where: Where = HERE) -> list[dict[str, Any]]:
    """Definitions of metrics from outside, with every key."""
    c = _Check(where)
    keys = ("id", "label", "unit", "better", "min", "max", "integer", "example")

    def one(x: Any, path: str) -> dict[str, Any]:
        c.table(x, path, keys, ("id",))
        if not isinstance(x["id"], str) or not _ID.fullmatch(x["id"]) or x["id"] == BROKEN:
            raise c.wrong(f"{path}.id", "must be a word of up to 40 letters, digits, _, - or dots, and not “broken”.",
                          "ha de ser una paraula de fins a 40 lletres, xifres, _, - o punts, i no pot ser «broken».")
        if x.get("better", "max") not in ("max", "min"):
            raise c.wrong(f"{path}.better", "must be “max” or “min”.", "ha de ser «max» o «min».")
        if type(x.get("integer", False)) is not bool:
            raise c.wrong(f"{path}.integer", "must be true or false.", "ha de ser true o false.")
        return {"id": x["id"], "label": c.text(x["id"] if x.get("label") is None else x["label"], f"{path}.label"),
                "unit": c.text(x.get("unit") or "", f"{path}.unit"), "better": x.get("better", "max"),
                **{k: c.number(x.get(k), f"{path}.{k}", True) for k in ("min", "max")}, "integer": x.get("integer", False),
                "example": c.number(x.get("example"), f"{path}.example", True)}

    out = c.items(raw, "metrics", one, MAX_METRICS, 1)
    if len({m["id"] for m in out}) < len(out):
        raise c.wrong("metrics", "has the same “id” more than once.", "té el mateix «id» més d'una vegada.")
    return out


def spoken(x: Any) -> Any:
    """A text of a definition in the language of the request."""
    return tr(x["en"], x["ca"]) if isinstance(x, dict) else x


def told(metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The definitions in the language of the request."""
    return [{**m, "label": spoken(m["label"]), "unit": spoken(m["unit"])} for m in metrics]
