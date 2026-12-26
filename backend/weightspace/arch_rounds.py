"""Architecture rounds: the LLM proposes a network, it is trained, and it proposes again knowing how it went."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .architecture import Layers, Size, check, describe, edits, operations, signature
from .i18n import both, speak, tr
from .llm import Reply, Task, architecture_task
from .problem import Problem
from .rounds import HISTORY, Late, Run
from .store import Workspace
from .training import tied  # noqa: F401  Also imported from here.

Trained = dict[str, Any]


def arch_brief(w: Workspace, objective: str, reference: Trained, goal: str, *, base_known: bool = True,
               best: Trained | None = None, last: Trained | None = None, history: list[Trained] = (),
               error: Problem | None = None, judge: Callable[[Trained], str] | None = None) -> str:
    """The text the LLM gets, in English. With `base_known` false it is not told the architecture it is compared with."""
    with speak("en"):
        return _arch_brief(w, objective, reference, goal, base_known, best, last, history, error, judge)


def _arch_brief(w, objective, reference, goal, base_known, best, last, history, error, judge) -> str:
    a = w.adapter
    known = base_known or objective == "improve"
    parts = [a.arch_context()]

    def show(title: str, t: Trained, ref: Trained | None = None, known: bool = True) -> None:
        parts.append("\n".join([title, a.arch_effect(t, ref, known), *([f"Criteria: {judge(t)}."] if judge else [])]))

    if objective == "improve":
        if best:
            show("Architecture you must start from:", best, reference)
            parts.append(f"Reference it is compared with: {a.arch_line(reference)}.")
        else:
            show("Architecture you must start from, which is also the reference it is compared with:", reference)
    else:
        show("Base architecture. Use it as a reference, but you may move as far from it as you like:" if known
             else "Result to beat, from an architecture we do not tell you so that you design freely:", reference, None, known)
        if best:
            show("Your proposal to improve on:", best, reference)
    if last:
        show("Last attempt, which did not improve the result:", last, reference)
    if history:
        parts.append("\n".join(["Architectures already tried:",
                                *(f"- {a.arch_line(t)}" + (f"; {judge(t)}" if judge else "") for t in history[-HISTORY:])]))
    if error:
        parts.append(f"Your last reply was not valid: {error.message}")
    if goal:
        parts.append(f"User's goal: {goal}")
    return "\n\n".join(parts)


def simplest(nets: list[Trained], value: Callable[[Trained], float], tie: Callable[[Trained, Trained], bool]) -> Trained:
    """The smallest of those tied with the best value. Always compared with that one: otherwise, tie after tie,
    a clearly worse network would end up chosen."""
    top = max(nets, key=lambda t: (value(t), -t["params"], -len(t["layers"])))
    return min((t for t in nets if t is top or tie(t, top)), key=lambda t: (t["params"], len(t["layers"]), -value(t)))


def arch_measured(t: Trained, figures: dict[str, Any], recipe: dict[str, Any]) -> dict[str, Any]:
    """What the proposal log keeps of a trained architecture."""
    return {"layers": [{"units": x["units"], "activation": x["activation"]} for x in t["layers"]],
            **{k: t[k] for k in ("params", "low", "high")}, **figures, "recipe": recipe}


def accept(layers: Layers, size: Size, start: Layers, max_edits: int | None, tried: list[Layers]) -> tuple[Layers, int]:
    """Validates a proposal. Returns the architecture and the number of edits from `start`."""
    layers = check(layers, size)
    if signature(layers) in {signature(x) for x in tried}:
        raise Problem(*both(lambda: tr(f"The architecture {describe(layers)} has already been tried.",
                                       f"L'arquitectura {describe(layers)} ja s'ha provat.")), 422)
    n = edits(start, layers)
    if max_edits is not None and n > max_edits:
        raise Problem(*both(lambda: tr(f"It has {n} edits from {describe(start)} and the maximum is {max_edits}.",
                                       f"Té {n} canvis respecte de {describe(start)} i el màxim és {max_edits}.")), 422)
    return layers, n


class ArchRun(Run):
    """The same iteration, but each round trains an architecture. `ref` and `best` are trained architectures."""

    mode = "architecture"

    def metrics(self) -> list[dict[str, Any]]:
        return self.w.adapter.arch_metrics()

    def setup(self) -> None:
        s = self.spec
        self.ref = s["reference"]
        self.best = s["start"] or self.ref
        self.improve = s["objective"] == "improve"
        self.tried: list[Layers] = [*s["tried"], *([s["start"]["layers"]] if s["start"] else []), *([self.ref["layers"]] if s["known"] else [])]
        self.evals_before = list(s["history"])

    def task(self) -> Task:
        return architecture_task(self.spec["size"], self.spec["max_edits"] if self.improve else None)

    def compose(self, goal: str) -> str:
        self.opening = arch_brief(self.w, self.spec["objective"], self.ref, goal, base_known=self.spec["known"],
                          best=None if self.best is self.ref else self.best, last=self.last,
                          history=[*self.evals_before, *self.evals], error=self.error, judge=self.judge)
        return self.opening

    def converse(self, first: dict[str, Any]) -> Reply | None:
        return self.send(self.again(first))

    def read(self, reply: Reply) -> dict[str, Any]:
        return reply.architecture()

    def attempt(self, out: dict[str, Any]) -> dict[str, Any]:
        s = self.spec
        layers, n = accept(out["layers"], s["size"], self.best["layers"], s["max_edits"] if self.improve else None, self.tried)
        self.tried.append(layers)
        steps = self.w.adapter.train(layers, s["recipe"])
        while True:
            try:
                next(steps)
            except StopIteration as end:
                self.check()
                # `layers` carries the LLM's reasons again.
                return {**end.value, "layers": layers, "edits": n}
            self.check()
            left = self.remaining()
            if left is not None and left <= 0:
                raise Late

    def store(self, e: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        shown = self.keep(e, self.best_id)
        return shown["id"], {"trained": {**shown, "edits": e["edits"]}}

    def result(self, e: dict[str, Any]) -> dict[str, Any]:
        return arch_measured(e, self.w.adapter.brief(e["val"]), self.spec["recipe"].model_dump())

    def measure(self, metric: str, e: dict[str, Any]) -> float:
        cut = lambda size: 100 * (1 - size(e) / size(self.ref))
        match metric:
            case "params":
                return e["params"]
            case "params_cut":
                return cut(lambda t: t["params"])
            case "ops_cut":
                return cut(lambda t: operations(t["layers"]))
            case "drop":
                # The mean over seeds, so the margin does not depend on the luck of a single network.
                mean = lambda t: 100 * sum(r["correct"] for r in t["runs"]) / len(t["runs"]) / t["val"]["total"]
                return max(0.0, round(mean(self.ref) - mean(e), 6))
        return super().measure(metric, e)

    def judge(self, e: dict[str, Any]) -> str:
        if e is not self.ref or self.spec["known"]:
            return super().judge(e)
        # The size would hint at the architecture we do not want to disclose.
        value = lambda c, s: "" if c["id"] == "params" else f": {s['value']:.4g} {c['unit']}".rstrip()
        return "; ".join(c["label"] + value(c, s) + (" (met)" if s["ok"] else " (not met)")
                         for c, s in zip(self.criteria, self.scores(e)))

    def choose(self, e: dict[str, Any]) -> dict[str, Any]:
        nets = [self.ref, *([self.spec["start"]] if self.spec["start"] else []), *self.evals]

        def met(t: Trained) -> tuple[int, bool]:
            main, *rest = self.scores(t)
            return sum(s["ok"] for s in rest), main["ok"]

        most = max(map(met, nets))
        return simplest([t for t in nets if met(t) == most], lambda t: self.rank(t)[1],
                        lambda a, b: self.w.adapter.tied(a, b, self.criteria[0]["id"]))

    def view(self, since: int = 0) -> dict[str, Any]:
        return {**super().view(since), **({} if since else self.spec["shown"])}
