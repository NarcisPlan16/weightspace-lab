"""Queries and trials an LLM can make before proposing: read weights, look at neurons and try statements.
It only ever sees exploration points, and every answer is text of limited length."""
from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from .adapters import Adapter
from .compact import compact
from .edits import LIMITS, Limits, Op, State, apply_ops, parse_statement, size, statement
from .i18n import speak
from .maps import differs, largest
from .problem import Problem
from .results import score
from .store import drain

MAX_OUTPUT = 8000
MAX_VALUES = 2048
MAX_NEURONS = 20
MAX_POINTS = 8
MAX_DETAIL = 64  # Above this, activations are summarised.
SAMPLE = 12  # Changed weights listed by `try`.
NAMES = 40  # Layers or parameters listed in an error, where there may be hundreds.
LISTED = 20  # Statements and changed parameters listed by `try`, to leave room for the results.

Finalize = Callable[[list[Op]], State]


def _bad(text: str) -> Problem:
    return Problem(text, text, 422)  # Only the LLM reads these, in English.


def _num(x: float) -> str:
    return f"{x:.4g}"


def _whole(x: Any) -> bool:
    return type(x) is int


class Tools:
    """The tools on one model. `finalize(ops)` gives the weights to measure: the caller uses it to keep what the user
    set by hand or discarded. `read`, `stats` and the neuron tools look at `finalize([])`, and `try` compares with it."""

    def __init__(self, adapter: Adapter, base: State, finalize: Finalize | None = None, limits: Limits = LIMITS):
        self.adapter, self.base, self.limits = adapter, base, limits
        self.telling = getattr(adapter, "telling", False)  # It is not drawn on a plane, so it has examples and not points.
        self.one, self.arg = ("example", "examples") if self.telling else ("point", "points")
        self.finalize = finalize or (lambda ops: apply_ops(base, ops))
        self.state = self.finalize([])
        self._before: dict[str, Any] | None = None
        span = "[first, end], end left out, from 0. All if omitted."
        rest = ({"rest": "Parameters of more than two dimensions: one range for each dimension from the third on, as a list of "
                         "[first, end]. All if omitted."} if any(t.dim() > 2 for t in self.state.values()) else {})
        self._tools: dict[str, tuple[Callable[..., str], str, dict[str, str]]] = {
            "read": (self._read, f"Current values of a parameter or part of it, at most {MAX_VALUES} values.",
                     {"param": "Parameter name, such as the weight or bias of a layer.",
                      "rows": f"Rows (for a vector, positions): {span}", "cols": f"Columns of a matrix: {span}", **rest}),
            "stats": (self._stats, "Mean, standard deviation, percentiles and largest row norms.",
                      {"target": "A parameter name, or the identifier of a layer or block of the model."}),
        }
        if adapter.can.inspect:
            wrong = "wrong (or worst) exploration examples" if self.telling else "misclassified exploration points"
            influence = ("`error_influence` is the gradient of the loss with respect to each activation times the activation, "
                         f"summed over the {wrong}: a first-order estimate of what scaling that activation would do (positive: "
                         "making it smaller should lower the loss). It is not a measurement; check with `try`.")
            by = "\"error_influence\" (hidden layers only) or \"norm\" (of incoming weights)."
            self.loss = getattr(adapter, "has_loss", True)
            if not self.loss:
                influence, by = "By the norm of their incoming weights.", "\"norm\"."
            self._tools["top_neurons"] = (
                self._top, f"The neurons of a layer that stand out. {influence}",
                {"layer": "Layer identifier.", "by": by, "n": f"How many, at most {MAX_NEURONS}. 10 if omitted."})
            self._tools["activations"] = (
                self._activations_of if self.telling else self._activations,
                f"Values of the neurons of a layer on some exploration {self.arg}. "
                f"Layers of more than {MAX_DETAIL} neurons are summarised.",
                {"layer": "Layer identifier.", self.arg: f"Up to {MAX_POINTS} indices of exploration {self.arg}, from 0."})
        tried = (f"and measures the result on the exploration {self.arg}: weights changed, a sample of values before and after, "
                 f"metrics, {self.arg} fixed and broken{' or whose error changed most' if self.telling else ''}." if adapter.can.measure else
                 "to tell what they change: how many weights and a sample of values before and after. Nothing is measured.")
        self._tools["try"] = (
            self._try, f"Applies statements to the current weights without keeping them, {tried} "
            "Check that the values have the order of magnitude you meant.",
            {"statements": "List of statements such as `name[0:3, 2] *= 0.5`, `name[1] = -35` or `name[0:2] += [1, 2]`. "
                           "Each call starts again from the current weights."})

    def known(self, result: dict[str, Any]) -> None:
        """The measurement of the current weights, where someone already has it."""
        self._before = result

    @property
    def _part(self) -> dict[str, str]:
        """Asked before each measurement: the files of a model may change while it is open."""
        if hasattr(self.adapter, "prepare"):
            self.adapter.prepare()
        return {"part": "explore"} if self.adapter.can.halves else {}  # Without halves there are no points to hide.

    def available(self) -> list[dict[str, Any]]:
        return [{"name": k, "description": d, "args": dict(a)} for k, (_, d, a) in self._tools.items()]

    def run(self, name: str, args: dict[str, Any]) -> str:
        """The answer to one query. A bad one returns the error as text."""
        try:
            with speak("en"):
                if not isinstance(name, str) or name not in self._tools:
                    raise _bad(f"There is no tool “{name}”. Tools: {', '.join(self._tools)}.")
                call, _, known = self._tools[name]
                if not isinstance(args, dict) or set(args) - set(known):
                    raise _bad(f"The arguments of {name} are: {', '.join(known)}.")
                missing = [k for k, p in inspect.signature(call).parameters.items() if p.default is p.empty and k not in args]
                if missing:
                    raise _bad(f"{name} needs: {', '.join(missing)}.")
                out = call(**args)
        except Problem as e:
            out = f"Error: {e.told or e.en}"
        except Exception as e:  # The conversation goes on; the detail could carry anything, so only the kind is told.
            out = f"Error: the query failed ({type(e).__name__})."
        return out if len(out) <= MAX_OUTPUT else out[:MAX_OUTPUT - 20] + "\n… (cut)"

    # ---- weights

    def _names(self, names: Any) -> str:
        names = list(names)
        return ", ".join(names if not self.telling or len(names) <= NAMES else [*names[:NAMES], "…"])

    def _param(self, name: Any) -> torch.Tensor:
        if not isinstance(name, str) or name not in self.state:
            raise _bad(f"There is no parameter “{name}”. Parameters: {self._names(self.state)}.")
        return self.state[name]

    def _read(self, param: str, rows: list[int] | None = None, cols: list[int] | None = None,
              rest: list[list[int]] | None = None) -> str:
        t = self._param(param)
        if not t.dim():
            return compact(param, t)
        if cols is not None and t.dim() == 1:
            raise _bad(f"{param} is a vector: it has no cols.")
        if rest is not None and not (isinstance(rest, list) and len(rest) == len(t.shape[2:])):
            raise _bad(f"`rest` has one range for each dimension from the third on, and {param} has shape {list(t.shape)}.")

        def span(v: Any, length: int) -> list[int]:
            if v is None:
                return [0, length]
            if not (isinstance(v, list) and len(v) == 2 and all(map(_whole, v)) and 0 <= v[0] < v[1] <= length):
                raise _bad(f"A range is [first, end] with 0 <= first < end <= {length}.")
            return v

        spans = [span(v, n) for v, n in zip((rows, cols, *(rest or [None] * len(t.shape[2:]))), t.shape)]
        count = int(np.prod([b - a for a, b in spans]))
        if count > MAX_VALUES:
            raise _bad(f"That is {count} values and the maximum is {MAX_VALUES}. Ask for a smaller range.")

        cut = False
        while True:
            where = ", ".join(f"{label} {a}:{b}" for label, (a, b) in zip(("rows", "cols"), spans))
            if len(spans) > 2:
                where += f", rest [{', '.join(f'{a}:{b}' for a, b in spans[2:])}]"
            out = f"{where} of {param}, shape {list(t.shape)}\n" + compact(param, t[tuple(slice(*s) for s in spans)])
            if cut:
                out += f"\nOnly {where} fit in one answer. Ask for the rest separately."
            if len(out) <= MAX_OUTPUT:
                return out
            # Whole rows while there are several; within one row, fewer values.
            axis = next((i for i, (a, b) in enumerate(spans) if b - a > 1), 0)
            a, b = spans[axis]
            spans[axis] = [a, a + max(1, (b - a) * (MAX_OUTPUT - 200) // len(out))]
            cut = True

    def _figures(self, values: np.ndarray) -> str:
        finite = values[np.isfinite(values)]
        if len(finite) < values.size:
            return f"{values.size - len(finite)} values are not finite" + (f"; the others: {self._figures(finite)}" if len(finite) else "")
        p = np.percentile(values, [0, 25, 50, 75, 100])
        marks = ", ".join(f"{q}% {_num(v)}" for q, v in zip((0, 25, 50, 75, 100), p))
        return f"{values.size} values, mean {_num(values.mean())}, std {_num(values.std())}, percentiles {marks}"

    def _stats(self, target: str) -> str:
        if target in self.state:
            names = [target]
        else:
            layers = {x["id"]: x for x in self.adapter.structure()["layers"]}

            def find(nodes: list[dict[str, Any]]) -> dict[str, Any] | None:
                for n in nodes:
                    found = n if n["id"] == target else find(n.get("children", []))
                    if found:
                        return found
                return None

            def inside(n: dict[str, Any]) -> list[str]:
                if "layer" in n:
                    return [p["name"] for p in layers[n["layer"]]["params"]]
                return [p for c in n["children"] for p in inside(c)]

            node = find(self.adapter.structure()["tree"])
            if not node:
                raise _bad(f"There is no parameter, layer or block “{target}”.")
            names = inside(node)
        arrays = {k: self.state[k].detach().double().numpy() for k in names}
        lines = []
        if len(arrays) > 1:
            lines.append(f"{target} as a whole: {self._figures(np.concatenate([a.ravel() for a in arrays.values()]))}")
        for name, a in arrays.items():
            lines.append(f"{name} (shape {list(a.shape)}): {self._figures(a)}")
            if a.ndim == 2:
                norms = np.linalg.norm(a, axis=1)
                top = np.argsort(-norms)[:5]
                lines.append("  largest row norms: " + ", ".join(f"row {i}: {_num(norms[i])}" for i in top))
            elif a.ndim > 2:
                norms = np.linalg.norm(a.reshape(len(a), -1), axis=1)
                top = np.argsort(-norms)[:5]
                lines.append("  largest norms by position of the first dimension: " + ", ".join(f"{i}: {_num(norms[i])}" for i in top))
        return "\n".join(lines)

    # ---- neurons

    def _layer(self, layer: Any) -> dict[str, Any]:
        layers = {x["id"]: x for x in self.adapter.structure()["layers"]}
        if not isinstance(layer, str) or layer not in layers:
            raise _bad(f"There is no layer “{layer}”. Layers: {self._names(layers)}.")
        return layers[layer]

    def _top(self, layer: str, by: str, n: int = 10) -> str:
        info = self._layer(layer)
        if not (_whole(n) and 1 <= n <= MAX_NEURONS):
            raise _bad(f"n goes from 1 to {MAX_NEURONS}.")
        if by == "norm":
            incoming = next((p["name"] for p in info["params"] if p["role"] == "weight" and len(p["shape"]) >= 2), None)
            if not incoming:
                raise _bad(f"{layer} has no matrix of incoming weights.")
            values = self.state[incoming].detach().double().flatten(1).norm(dim=1)
            channels = " (a neuron is an output channel)" if self.state[incoming].dim() > 2 else ""
            title = f"Neurons of {layer}{channels} with the largest norm of incoming weights:"
        elif by == "error_influence" and self.loss:
            values = self.adapter.influence(self.state, layer)
            title = f"Neurons of {layer} by error influence (first-order estimate, largest size first):"
        else:
            raise _bad("`by` is \"error_influence\" or \"norm\"." if self.loss else "`by` is \"norm\".")
        top = values.abs().argsort(descending=True)[:n].tolist()
        return "\n".join([title, *(f"neuron {i}: {_num(float(values[i]))}" for i in top)])

    def _activations_of(self, layer: str, examples: list[int]) -> str:
        return self._activations(layer, examples)

    def _activations(self, layer: str, points: list[int]) -> str:
        info = self._layer(layer)
        x, labels = self.adapter.exploration()
        if not (isinstance(points, list) and 1 <= len(points) <= MAX_POINTS
                and all(_whole(i) and 0 <= i < len(labels) for i in points)):
            raise _bad(f"`{self.arg}` is a list of 1 to {MAX_POINTS} indices from 0 to {len(labels) - 1}.")
        values = self.adapter.activations(self.state, layer, x[points])
        units = values.shape[1]
        lines = [f"Activations of {layer}, {units} neurons."]
        if self.telling and any(p["role"] == "weight" and len(p["shape"]) > 2 for p in info["params"]):
            lines.append("A neuron is an output channel: each value is its mean over the positions.")
        for i, v in zip(points, values.double()):
            if units <= MAX_DETAIL:
                lines.append(f"{self.one} {i}{' ' if labels[i] else ''}{labels[i]}: {' '.join(map(_num, v.tolist()))}")
                continue
            top = v.abs().argsort(descending=True)[:8].tolist()
            lines.append(f"{self.one} {i}{' ' if labels[i] else ''}{labels[i]}: mean {_num(float(v.mean()))}, std {_num(float(v.std()))}, "
                         f"min {_num(float(v.min()))}, max {_num(float(v.max()))}; largest: "
                         + ", ".join(f"neuron {j} {_num(float(v[j]))}" for j in top))
        return "\n".join(lines)

    # ---- trials

    def _measure(self, state: State) -> dict[str, Any]:
        return drain(self.adapter.evaluate(state, "val", **self._part))

    def _try(self, statements: list[str]) -> str:
        most = self.limits.statements
        if not (isinstance(statements, list) and statements and (most is None or len(statements) <= most)):
            raise _bad(f"`statements` is a list of 1 to {most} statements." if most else "`statements` is a list of statements.")
        locked = getattr(self.adapter, "locked", ())
        ops = [parse_statement(s, self.base, n, self.limits, locked) for n, s in enumerate(statements, 1)]
        asked = apply_ops(self.base, ops, self.limits)
        after = self.finalize(ops)
        lines = ["Statements tried (not kept):",
                 *(f"{n}. {statement(op, self.base)[:120]} ({size(op)} weight{'s' if size(op) > 1 else ''})" for n, op in enumerate(ops[:LISTED], 1))]
        if len(ops) > LISTED:
            lines.append(f"… and {len(ops) - LISTED} more statements.")

        total, kept, groups, changed = 0, 0, [], []
        for name, old in self.state.items():
            new = after[name]
            if new is old and asked[name] is self.base[name]:
                continue
            moved = differs(new, old)
            kept += int((differs(asked[name], self.base[name]) & differs(asked[name], new)).sum())
            count = int(moved.sum())
            if not count:
                continue
            total += count
            a, b = old[moved].double(), new[moved].double()
            groups.append(f"{name}: {count} changed, largest |value| {_num(float(a.abs().max()))} -> {_num(float(b.abs().max()))} "
                          f"among them (largest in the whole parameter before: {_num(largest(old))})")
            # The biggest jumps first: a slip of magnitude is among them.
            where = moved.reshape(-1).nonzero()[:, 0]
            for k in (b - a).abs().argsort(descending=True)[:SAMPLE].tolist():
                index = [int(i) for i in torch.unravel_index(where[k], moved.shape)]
                changed.append((abs(float(b[k] - a[k])), f"{name}{index}: {_num(float(a[k]))} -> {_num(float(b[k]))}"))
        lines.append(f"Weights changed: {total}")
        if kept:
            lines.append(f"{kept} weight{'s' if kept > 1 else ''} kept at the user's value, whatever the statements say.")
        lines += groups[:LISTED // 2]
        if changed:
            lines.append("Sample, largest changes first:")
            lines += [text for _, text in sorted(changed, key=lambda c: -c[0])[:SAMPLE]]

        if not self.adapter.can.measure:
            return "\n".join([*lines, "Nothing is measured: the effect of these statements on the network is not known."])
        if self._before is None:
            self._before = self._measure(self.state)
        before, result = self._before, self._measure(after)
        if self.telling:  # The effect already lists every metric.
            effect = self.adapter.llm_effect(before, result)
            if any(self.state[k] is not self.base[k] for k in self.base):  # With what was set by hand.
                effect = effect.replace("with the starting weights -> with the patch", "before these statements -> after them", 1)
            return "\n".join([*lines, effect])
        lines.append("Exploration metrics, before -> after:" if self._part else "Validation metrics, before -> after:")
        lines += [f"{m['id']}: {_num(score(m['id'], before, before))} -> "
                  f"{_num(score(m['id'], before, result))}" for m in self.adapter.metrics()]
        lines.append(self.adapter.llm_effect(before, result))
        return "\n".join(lines)
