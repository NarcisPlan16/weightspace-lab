"""Rondes d'arquitectura: l'LLM proposa una xarxa, s'entrena i torna a proposar sabent com ha anat."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .architecture import Layers, Size, check, describe, edits, operations, signature
from .llm import Reply, Task, architecture_task
from .problem import Problem
from .rounds import HISTORY, Late, Run
from .store import Workspace
from .training import sign_test, verdict

Trained = dict[str, Any]
SIZES = ("params", "params_cut", "ops_cut")  # Mesures exactes: no depenen de les llavors.


def arch_brief(w: Workspace, objective: str, reference: Trained, goal: str, *, base_known: bool = True,
               best: Trained | None = None, last: Trained | None = None, history: list[Trained] = (), error: str = "",
               judge: Callable[[Trained], str] | None = None) -> str:
    """El text que rep l'LLM. Amb `base_known` fals, no se li diu quina és l'arquitectura de comparació."""
    a = w.adapter
    known = base_known or objective == "improve"
    parts = [a.arch_context()]

    def show(title: str, t: Trained, ref: Trained | None = None, known: bool = True) -> None:
        parts.append("\n".join([title, a.arch_effect(t, ref, known), *([f"Criteris: {judge(t)}."] if judge else [])]))

    if objective == "improve":
        if best:
            show("Arquitectura de la qual has de partir:", best, reference)
            parts.append(f"Referència amb què es compara: {a.arch_line(reference)}.")
        else:
            show("Arquitectura de la qual has de partir, que també és la referència amb què es compara:", reference)
    else:
        show("Arquitectura de base. Fes-la servir com a referència, però te'n pots allunyar tant com vulguis:" if known
             else "Resultat que cal superar, d'una arquitectura que no et diem perquè dissenyis amb llibertat:", reference, None, known)
        if best:
            show("La teva proposta a millorar:", best, reference)
    if last:
        show("Últim intent, que no ha millorat el resultat:", last, reference)
    if history:
        parts.append("\n".join(["Arquitectures ja provades:",
                                *(f"- {a.arch_line(t)}" + (f"; {judge(t)}" if judge else "") for t in history[-HISTORY:])]))
    if error:
        parts.append(f"La teva última resposta no era vàlida: {error}")
    if goal:
        parts.append(f"Objectiu de l'usuari: {goal}")
    return "\n\n".join(parts)


def tied(a: Trained, b: Trained, metric: str, y: list[int]) -> bool:
    """Si la diferència pot ser atzar: el veredicte dels encerts i, si la mètrica principal en mira una altra cosa, també això.
    La mida no té atzar: si és la mètrica principal, mana."""
    if metric in SIZES:
        return False
    if verdict(a, b, y)["kind"] != "tie":
        return False
    if metric == "loss":
        x, z = ([r["loss"] for r in t["runs"]] for t in (a, b))
        return min(x) <= max(z) and min(z) <= max(x)
    if metric.startswith("recall"):
        side = int(metric[-1])
        pairs = [(p == t, q == t) for p, q, t in zip(a["val"]["pred"], b["val"]["pred"], y) if t == side]
        return sign_test(pairs.count((True, False)), pairs.count((False, True))) >= 0.05
    return True


def simplest(nets: list[Trained], value: Callable[[Trained], float], tie: Callable[[Trained, Trained], bool]) -> Trained:
    """La més petita de les que empaten amb la de millor valor. Sempre es compara amb aquesta: si no, d'empat en empat
    s'acabaria triant una xarxa clarament pitjor."""
    top = max(nets, key=lambda t: (value(t), -t["params"], -len(t["layers"])))
    return min((t for t in nets if t is top or tie(t, top)), key=lambda t: (t["params"], len(t["layers"]), -value(t)))


def arch_measured(t: Trained, recipe: dict[str, Any]) -> dict[str, Any]:
    """El que el registre de propostes guarda d'una arquitectura entrenada."""
    return {"layers": [{"units": x["units"], "activation": x["activation"]} for x in t["layers"]],
            **{k: t[k] for k in ("params", "low", "high")}, **{k: t["val"][k] for k in ("correct", "total", "loss")}, "recipe": recipe}


def accept(layers: Layers, size: Size, start: Layers, max_edits: int | None, tried: list[Layers]) -> tuple[Layers, int]:
    """Valida una proposta. Retorna l'arquitectura i els canvis respecte de `start`."""
    layers = check(layers, size)
    if signature(layers) in {signature(x) for x in tried}:
        raise Problem(f"L'arquitectura {describe(layers)} ja s'ha provat.", 422)
    n = edits(start, layers)
    if max_edits is not None and n > max_edits:
        raise Problem(f"Té {n} canvis respecte de {describe(start)} i el màxim és {max_edits}.", 422)
    return layers, n


class ArchRun(Run):
    """La mateixa iteració, però cada ronda entrena una arquitectura. `ref` i `best` són arquitectures entrenades."""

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
        return arch_brief(self.w, self.spec["objective"], self.ref, goal, base_known=self.spec["known"],
                          best=None if self.best is self.ref else self.best, last=self.last,
                          history=[*self.evals_before, *self.evals], error=self.error, judge=self.judge)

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
                # `layers` torna a portar els motius de l'LLM.
                return {**end.value, "layers": layers, "edits": n}
            self.check()
            left = self.remaining()
            if left is not None and left <= 0:
                raise Late

    def store(self, e: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        shown = self.keep(e, self.best_id)
        return shown["id"], {"trained": {**shown, "edits": e["edits"]}}

    def result(self, e: dict[str, Any]) -> dict[str, Any]:
        return arch_measured(e, self.spec["recipe"].model_dump())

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
                # La mitjana de les llavors, perquè el marge no depengui de la sort d'una sola xarxa.
                mean = lambda t: 100 * sum(r["correct"] for r in t["runs"]) / len(t["runs"]) / t["val"]["total"]
                return max(0.0, round(mean(self.ref) - mean(e), 6))
        return super().measure(metric, e)

    def judge(self, e: dict[str, Any]) -> str:
        if e is not self.ref or self.spec["known"]:
            return super().judge(e)
        # La mida donaria una pista de l'arquitectura que no se li vol dir.
        value = lambda c, s: "" if c["id"] == "params" else f": {s['value']:.4g} {c['unit']}".rstrip()
        return "; ".join(c["label"] + value(c, s) + (" (es compleix)" if s["ok"] else " (no es compleix)")
                         for c, s in zip(self.criteria, self.scores(e)))

    def choose(self, e: dict[str, Any]) -> dict[str, Any]:
        y = self.w.adapter.points()["val"]["y"]
        nets = [self.ref, *([self.spec["start"]] if self.spec["start"] else []), *self.evals]

        def met(t: Trained) -> tuple[int, bool]:
            main, *rest = self.scores(t)
            return sum(s["ok"] for s in rest), main["ok"]

        most = max(map(met, nets))
        return simplest([t for t in nets if met(t) == most], lambda t: self.rank(t)[1],
                        lambda a, b: tied(a, b, self.criteria[0]["id"], y))

    def view(self, since: int = 0) -> dict[str, Any]:
        return {**super().view(since), **({} if since else self.spec["shown"])}
