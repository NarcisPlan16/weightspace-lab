"""What a protocol can know of a round: the network, how the earlier attempts went and the tools. Never the test data and, with
queries and trials, never the confirmation half of validation."""
from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from functools import cached_property
from typing import Any

from .adapters import State
from .compact import compact, estimate_tokens, weight_tokens
from .edits import LIMITS, Limits, covers, split, statement
from .i18n import LANGUAGES, lang, speak
from .llm import too_large
from .problem import Problem
from .results import score
from .store import Workspace, drain, resolve
from .telling import LARGE, layer_lines
from .tools import Tools

HISTORY = 20
STATS = 40  # With more parameters than this, their figures are not sent without being asked.
LOOKED = 12  # With more layers than this, the influence of their neurons is not worked out without being asked.
LISTED = 12  # Changes and statements detailed on each history line.
INFLUENTIAL = 20  # Neurons listed when the network is too large to send every weight.

Changes = list[dict[str, Any]]


def place(c: dict[str, Any]) -> tuple:
    return (c["param"], *c["index"])


def num(x: float) -> str:
    return f"{x:.6g}"


def manual(items: Changes) -> Changes:
    return [c for c in items if c["author"] == "manual"]


def listed(changes: Changes, ops: Changes = (), state: State | None = None) -> str:
    items = [statement(o, state) for o in ops] + [f"{c['param']}{c['index']} = {num(c['after'])}" for c in changes[:LISTED]]
    more = len(ops) + len(changes) - LISTED
    return ", ".join(items[:LISTED]) + (f" and {more} more" if more > 0 else "")


def as_told(layer: dict[str, Any]) -> dict[str, Any]:
    """A layer as protocols in Python have always read it: the number of weights, and its weight and bias by name."""
    return {**{k: v for k, v in layer.items() if k != "size"}, "params": layer["size"], **{p["role"]: p["name"] for p in layer["params"]}}


def measure_part(w: Workspace, state: State, part: str, tick: Callable[[float], None] | None = None) -> dict[str, Any]:
    """The result on one half of validation. A model that does not split it is measured on all of it, and one that cannot
    be measured gives an empty one."""
    if not w.adapter.can.measure:
        return {}
    if hasattr(w.adapter, "prepare"):
        w.adapter.prepare()  # Its files may have changed, and only running tells again whether there are halves.
    return drain(w.adapter.evaluate(state, "val", **({"part": part} if w.adapter.can.halves else {})), tick)


def measure_half(w: Workspace, vid: str, state: State, part: str, tick: Callable[[float], None] | None = None) -> dict[str, Any]:
    """As `measure_part`, for a version. Where measuring takes its time it is kept in memory, and not repeated each round."""
    if not (w.adapter.can.measure and w.adapter.can.on_demand):
        return measure_part(w, state, part, tick)
    w.adapter.prepare()
    key = vid, part, json.dumps(w.adapter.measured_with)
    if key not in w.halves:
        w.halves[key] = measure_part(w, state, part, tick)
    return w.halves[key]


def with_hand(state: State, ops: Changes, fixed_ops: Changes, fixed: Changes, excluded: Changes) -> State:
    """What a trial gives: the statements, keeping what was set by hand or discarded, as `admit` would."""
    ops, changes = split([{**o, "author": "llm"} for o in ops])
    changes = [{**c, "before": float(state[c["param"]][tuple(c["index"])])} for c in changes]
    skip = {place(c) for c in [*fixed, *excluded]}
    kept = [c for c in changes if place(c) not in skip and not any(covers(o, c["param"], c["index"]) for o in fixed_ops)]
    return resolve(state, [*ops, *fixed_ops], [*kept, *fixed], excluded)


def tools_for(w: Workspace, base: str, start: dict[str, Any] | None, excluded: Changes, limits: Limits = LIMITS) -> Tools:
    state = w.state(base)
    fixed_ops, fixed = manual((start or {}).get("ops", [])), manual((start or {}).get("changes", []))
    return Tools(w.adapter, state, lambda ops: with_hand(state, ops, fixed_ops, fixed, excluded), limits)


class Context:
    """One round. `best` and `last` are evaluations: {"changes", "val"} and, if any, "ops". `judge` states the criteria.
    With `budget` (queries, trials and threshold) the LLM only gets exploration results, and the weights only if they are at
    most `threshold` tokens. `room` is the context of the model, if the weights have to fit in it. The fields are texts in
    English, each with its own heading. A model that cannot be measured has no results to tell."""

    def __init__(self, w: Workspace, base: str, goal: str, *, best: dict[str, Any] | None = None, last: dict[str, Any] | None = None,
                 excluded: Changes = (), history: list[dict[str, Any]] = (), error: Problem | None = None,
                 judge: Callable[[dict[str, Any]], str] | None = None, criteria: str = "", budget: dict[str, int] | None = None,
                 max_statements: int | None = None, limits: Limits = LIMITS, check: Callable[[], None] = lambda: None,
                 room: int | None = None):
        self.w, self.base, self.goal, self.budget, self.max_statements, self.limits = w, base, goal, budget, max_statements, limits
        self.excluded, self._error, self._judge, self._criteria, self.check = list(excluded), error, judge, criteria, check
        self._start, self._earlier = best, (best, last, list(history)[-HISTORY:])
        self.language, self.room, self.measured = LANGUAGES[lang()], room, w.adapter.can.measure
        self.weights: State = w.state(base)
        self.tools_on = budget is not None
        self.left = {"queries": budget["queries"], "trials": budget["trials"]} if budget else {"queries": 0, "trials": 0}
        self.most = sum(self.left.values())
        self.telling = getattr(w.adapter, "telling", False)
        self._task_told = False
        self.messages: list[dict[str, str]] = []
        self.steps = 0
        self.last = False  # The next reply has to be a proposal.
        self.calls: list[tuple[str, str, str]] = []  # Name, arguments and answer of the tools used on the present reply.

    # What was measured, as the LLM may see it.

    @cached_property
    def _ref(self) -> dict[str, Any]:
        if self.budget or not self.measured:
            return measure_half(self.w, self.base, self.weights, "explore", self._tick)
        return self.w.val(self.base, self._tick)

    @property
    def _split(self) -> bool:
        """Whether `_ref` has examples that must not be told: all of validation, of a model that has halves."""
        return self.telling and self.measured and not self.budget and self.w.adapter.can.halves

    @cached_property
    def _ref_detail(self) -> dict[str, Any]:
        return measure_half(self.w, self.base, self.weights, "explore", self._tick) if self._split else self._ref

    def _detail(self, e: dict[str, Any]) -> dict[str, Any]:
        """A patch on the exploration half, kept with it. Not under "explore", which decides criteria."""
        if not self._split:
            return e["val"]
        return self._explored(e)

    def _explored(self, e: dict[str, Any]) -> dict[str, Any]:
        if "detail" not in e or e["detail"].get("measured_with") != self._ref_detail.get("measured_with"):
            state = resolve(self.weights, e.get("ops", []), e["changes"], e.get("excluded", []))
            e["detail"] = measure_part(self.w, state, "explore", self._tick)
        return e["detail"]

    def _effect(self, e: dict[str, Any]) -> str:
        more = [(self._ref_detail, self._detail(e))] if self._split else []
        return self.w.adapter.llm_effect(self._ref, e["val"], *more)

    def _tick(self, progress: float) -> None:
        self.check()

    @cached_property
    def _seen(self) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[dict[str, Any]]]:
        def seen(e: dict[str, Any]) -> dict[str, Any]:
            val = e.get("explore") or self._explored(e)
            return {**e, "val": val, "explore": val}

        best, last, history = self._earlier
        return (best and seen(best), last and seen(last), [seen(e) for e in history]) if self.budget else self._earlier

    # The tools.

    @cached_property
    def tools(self) -> Tools:
        tools = tools_for(self.w, self.base, self._start, self.excluded, self.limits)
        made = self._start or {}
        # The starting weights are already measured on this half: a first trial need not do it again.
        if self.telling and self.budget and self.measured and not manual([*made.get("changes", []), *made.get("ops", [])]):
            tools.known(self._ref)
        return tools

    def _charge(self, kind: str) -> bool:
        self.left[kind] -= (some := self.left[kind] > 0)
        return some

    def spent(self) -> bool:
        """After the present reply only a proposal is left."""
        return not any(self.left.values()) or self.steps + 1 >= self.most

    def query(self, tool: str, args: Any) -> str:
        """The answer of a tool as text. An error is also an answer. It counts in the budget."""
        kind = "trials" if tool == "try" else "queries"
        if not self._charge(kind):
            result = f"Error: you have no {kind} left."
        elif not isinstance(args, dict):
            result = "Error: \"args\" must be a JSON object written in a string."
        else:
            result = self.tools.run(tool, args)
        self.calls.append((str(tool), json.dumps(args, ensure_ascii=False) if args is not None else "", result))
        return result

    def trial(self, statements: list[str]) -> str:
        """Applies the statements to the starting weights and measures the result, without keeping it."""
        return self.query("try", {"statements": statements})

    def refuse(self, text: str, args: str = "") -> str:
        """An answer to a reply that asks for nothing that can be done. It counts as a query."""
        text = text if self._charge("queries") else "Error: you have no queries left."
        self.calls.append(("", args, text))
        return text

    # The fields.

    def field(self, name: str, **options: Any) -> str:
        make = FIELDS.get(name)
        if not make:
            raise Problem(f"There is no field “{name}”.", f"No hi ha cap camp «{name}».", 422)
        with speak("en"):
            return make(self, **options)

    def _task(self) -> str:
        self._task_told = True
        text = self.w.adapter.llm_task()
        return text.replace("lines are not listed.", "lines are not listed: ask with stats.") if self.telling and self.tools_on else text

    def _weights(self, digits: int = 3, only: str = "") -> str:
        # A value takes more than a token, so too many are known without writing them, which can take minutes.
        if self.budget and not only and 1 <= digits <= 9 and sum(t.numel() for t in self.weights.values()) > self.budget["threshold"]:
            return self._overview()
        if not self.budget and self.room:
            # Writing tens of millions of values takes minutes, only to be rejected for not fitting.
            sent = {k: t for k, t in self.weights.items() if not only or k in only.split(",")}
            if sum(t.numel() for t in sent.values()) > self.room:
                raise too_large(weight_tokens(sent), self.room)
        text = self._matrices(digits, only)
        return self._overview() if self.budget and estimate_tokens(text) > self.budget["threshold"] else text

    def _matrices(self, digits: int, only: str) -> str:
        names = [n for n in only.split(",") if n] or list(self.weights)
        if wrong := [n for n in names if n not in self.weights]:
            raise Problem(f"There is no parameter “{wrong[0]}”.", f"No existeix cap paràmetre «{wrong[0]}».", 422)
        if not 1 <= digits <= 9:
            raise Problem("“digits” goes from 1 to 9.", "«digits» va d'1 a 9.", 422)
        return "\n".join(["Current weights, as integers with one scale per matrix (value = integer × scale):",
                          *(compact(n, self.weights[n], digits) for n in names)])

    def _overview(self) -> str:
        """The network in figures, for when its weights are too many to send."""
        found = self.w.adapter.structure()
        order = "from input to output" if found["flow"] == "series" else "in the order of the file (it is not known how they connect)"

        def line(x: dict[str, Any]) -> str:
            sizes = (", ".join(f"{p['role']} {p['shape']}" for p in x["params"]) if x["inputs"] is None else
                     f"{x['inputs']} -> {x['outputs']}")
            return f"- {x['id']}: {x['type']} {sizes}" + (f", {x['activation']}" if x["activation"] else "")

        layers, stats = [f"Layers, {order}:", *map(line, found["layers"])], self._stats
        if self.telling:  # The task has already listed them, and many are told by blocks.
            layers = [] if self._task_told else [f"Layers, {order}:", *layer_lines(found)]
            if len(self.weights) > STATS:
                stats = lambda: "Ask with stats for the figures of a parameter, layer or block."
        if self.tools_on:
            layers = [x.replace("lines are not listed.", "lines are not listed: ask with stats.") for x in layers]
        return "\n".join(["The weights are too many to send them all: query what you need.", *layers,
                          stats(), *([found] if (found := self._influential()) else [])])

    def _stats(self) -> str:
        tools = Tools(self.w.adapter, self.weights)
        return "\n".join(["Each parameter:", *(tools.run("stats", {"target": n}) for n in self.weights)])

    def _influential(self, n: int = INFLUENTIAL) -> str:
        """Always over the exploration points. Empty in a model that cannot tell."""
        if not (self.w.adapter.can.inspect and getattr(self.w.adapter, "has_loss", True)):
            return ""
        found = []
        layers = self.w.adapter.structure()["layers"]
        for x in layers[:-1] if not self.telling or len(layers) <= LOOKED else []:
            try:
                values = self.w.adapter.influence(self.weights, x["id"])
            except Problem:
                continue
            found += [(abs(v), x["id"], i, v) for i, v in enumerate(values.tolist())]
        if not found:
            return ""
        which = "wrong (or worst) exploration examples" if self.telling else "misclassified exploration points"
        return "\n".join([f"Most influential neurons on the {which} (first-order estimate):",
                          *(f"- {layer} neuron {i}: {num(v)}" for _, layer, i, v in sorted(found, reverse=True)[:n])])

    def _examples(self) -> str:
        return self.w.adapter.llm_examples(self._ref, *([self._ref_detail] if self._split else []))

    def _shown(self, title: str, e: dict[str, Any], values: bool = False) -> str:
        by = lambda c: " (made by hand)" if c["author"] == "manual" else ""
        ops = e.get("ops", [])
        lines = [statement(o, self.weights) + by(o) for o in ops]
        lines += [f"{c['param']}{c['index']}: {num(c['before'])} -> {num(c['after'])}{by(c)}" for c in e["changes"]]
        if values and (new := dict.fromkeys(o["param"] for o in ops if o["op"] == "matrix")):
            # A matrix is not described by a statement: it is told whole, as the patch leaves it.
            after = resolve(self.weights, ops, e["changes"], e.get("excluded", []))
            text = "\n".join(["With the patch, as integers with one scale per matrix:", *(compact(n, after[n]) for n in new)])
            if not self.budget or estimate_tokens(text) <= self.budget["threshold"]:
                lines.append(text)
        return "\n".join([title, *lines, self._effect(e),
                          *([f"Criteria: {self._judge(e)}."] if self._judge else [])])

    def _best(self) -> str:
        best = self._seen[0]
        if not best:
            return ""
        title = "Evaluated patch" if self.measured else "Patch"
        text = self._shown(f"{title} you must start from, on top of the weights above:", best, True)
        if manual([*best["changes"], *best.get("ops", [])]):
            text += "\n\nChanges made by hand are kept as they are. Do not propose another value for those weights."
        return text

    def _last(self) -> str:
        return self._shown("Last attempt, which did not improve the result:", self._seen[1]) if self._seen[1] else ""

    def _discarded(self) -> str:
        return ("The user discarded changes to these weights. Do not touch them: "
                + ", ".join(f"{c['param']}{c['index']}" for c in self.excluded)) if self.excluded else ""

    def _history(self, rounds: int = HISTORY) -> str:
        past = self._seen[2][-rounds:] if rounds > 0 else []
        def line(e: dict[str, Any]) -> str:
            found = f"changes: {listed(e['changes'], e.get('ops', []), self.weights)}"
            if not self.measured:
                return f"- {found}"
            judged = f"; {self._judge(e)}" if self._judge else ""
            return f"- {self.w.adapter.llm_line(self._ref, e['val'])}{judged}; {found}"

        title = "Results of earlier rounds:" if self.measured else "Patches of earlier rounds (nothing was measured):"
        return "\n".join([title, *map(line, past)]) if past else ""

    def _said(self) -> str:
        return f"Your last reply was not valid: {self._error.told or self._error.message}" if self._error else ""

    def _goal(self) -> str:
        return f"User's goal: {self.goal}"

    def _tools(self) -> str:
        if not self.tools_on:
            return ""
        return "\n".join(f"- {t['name']}: {t['description']} Arguments: {json.dumps(t['args'])}" for t in self.tools.available())

    # The same as data, for a protocol in Python.

    def data(self) -> dict[str, Any]:
        def scores(e: dict[str, Any]) -> dict[str, float]:
            """A version saved long ago may not have every metric."""
            out = {}
            for m in a.metrics():
                try:
                    out[m["id"]] = score(m["id"], self._ref, e)
                except KeyError:
                    continue
            return out

        with speak("en"):
            a, (best, last, history) = self.w.adapter, self._seen

            def told(e: dict[str, Any] | None) -> dict[str, Any] | None:
                return e and {"statements": [statement(o, self.weights) for o in e.get("ops", [])],
                              "changes": [{k: c[k] for k in ("param", "index", "before", "after", "author")} for c in e["changes"]],
                              "metrics": scores(e["val"]),
                              "effect": self._effect(e)}

            examples = getattr(a, "llm_data", None)
            data = {"goal": self.goal, "language": self.language, "criteria": self._criteria, "error": self._error.told or self._error.message if self._error else "",
                    "layers": [as_told(x) for x in a.structure()["layers"]], "metrics": scores(self._ref),
                    "examples": examples(self._ref_detail if self._split else self._ref) if examples else [], "best": told(best), "previous": told(last),
                    "history": [told(e) for e in history], "discarded": [{"param": c["param"], "index": c["index"]} for c in self.excluded],
                    "max_statements": self.max_statements, "tools": self.tools.available() if self.tools_on else [],
                    "left": self.left, "last": self.last, "messages": self.messages}
            # Apart, so that the data of the 2D MLP stays as it has always been (see `child.Context`).
            card = getattr(a, "card", None)
            data["more"] = {"task": card and {k: getattr(card, k) for k in ("name", "task", "description", "inputs")},
                            "metric_info": [{k: m[k] for k in ("id", "label", "unit", "better", "min", "max")} for m in a.metrics()],
                            "blocks": a.structure()["tree"] if len(data["layers"]) > LARGE else None}
            return data


FIELDS: dict[str, Callable[..., str]] = {
    "task": Context._task, "weights": Context._weights, "stats": Context._stats, "influential": Context._influential,
    "examples": Context._examples, "best": Context._best, "last": Context._last, "discarded": Context._discarded,
    "history": Context._history, "error": Context._said, "criteria": lambda c: c._criteria, "goal": Context._goal,
    "tools": Context._tools, "language": lambda c: c.language,
    "max_statements": lambda c: "any number of" if c.max_statements is None else str(c.max_statements)}


def options_of(name: str) -> dict[str, inspect.Parameter]:
    return dict(list(inspect.signature(FIELDS[name]).parameters.items())[1:])
