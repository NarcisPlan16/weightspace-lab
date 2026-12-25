"""Rounds: proposing again knowing the effect of the previous patch, by hand or automatically up to a target."""
from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from contextvars import copy_context
from typing import Any

from .i18n import both, speak, tr
from .llm import LLM, MAX_TOKENS, Failure, Reply, Task, weights_task
from .store import Problem, Workspace, apply, check_changes, drain

HISTORY = 20
LISTED = 12  # Changes detailed on each history line.
PAUSE = 5  # Seconds before retrying a failed request. Doubles with each consecutive error, up to a minute.
MIN_TOKENS = 4000  # Below this, the reply would almost always be cut off.

Changes = list[dict[str, Any]]


class Halt(Exception):
    """The run was stopped while a reply was arriving."""


def place(c: dict[str, Any]) -> tuple:
    return (c["param"], *c["index"])


def num(x: float) -> str:
    return f"{x:.6g}"


def patch_key(changes: Changes) -> frozenset:
    """What tells one patch from another, with the 4 decimals the LLM sees."""
    return frozenset((place(c), round(c["after"], 4)) for c in changes if round(c["after"], 4) != round(c["before"], 4))


def combine(proposed: Changes, fixed: Changes, excluded: Changes) -> Changes:
    """The set that would be evaluated: without hand-made or discarded weights, plus the hand-made ones."""
    skip = {place(c) for c in [*fixed, *excluded]}
    return [*(c for c in proposed if place(c) not in skip), *fixed]


def check_new(changes: Changes, tried: list[Changes]) -> None:
    key = patch_key(changes)
    if not key:
        raise Problem("The proposal changes no weight.", "La proposta no canvia cap pes.", 422)
    if key in map(patch_key, tried):
        raise Problem("These changes have already been tried.", "Aquests canvis ja s'han provat.", 422)


def listed(changes: Changes) -> str:
    more = f" and {len(changes) - LISTED} more" if len(changes) > LISTED else ""
    return ", ".join(f"{c['param']}{c['index']} = {num(c['after'])}" for c in changes[:LISTED]) + more


def measured(changes: Changes, val: dict[str, Any]) -> dict[str, Any]:
    """What the proposal log keeps of an evaluated patch. Always in the same order, so none is repeated."""
    return {"changes": [{k: c[k] for k in ("param", "index", "before", "after", "author")} for c in sorted(changes, key=place)],
            **{k: val[k] for k in ("correct", "total", "loss")}}


def brief(w: Workspace, base: str, goal: str, best: dict[str, Any] | None = None, last: dict[str, Any] | None = None,
          excluded: Changes = (), history: list[dict[str, Any]] = (), error: Problem | None = None,
          judge: Callable[[dict[str, Any]], str] | None = None) -> str:
    """The text the LLM gets, in English. `best` and `last` are evaluations: {"changes", "val"}. `judge` states the criteria."""
    with speak("en"):
        return _brief(w, base, goal, best, last, excluded, history, error, judge)


def _brief(w, base, goal, best, last, excluded, history, error, judge) -> str:
    ref = w.version(base)["evaluation"]["val"]
    parts = [w.adapter.llm_context(w.state(base), ref)]

    def show(title: str, e: dict[str, Any]) -> None:
        lines = [f"{c['param']}{c['index']}: {num(c['before'])} -> {num(c['after'])}"
                 + (" (made by hand)" if c["author"] == "manual" else "") for c in e["changes"]]
        parts.append("\n".join([title, *lines, w.adapter.llm_effect(ref, e["val"]),
                                *([f"Criteria: {judge(e)}."] if judge else [])]))

    if best:
        show("Evaluated patch you must start from, on top of the weights above:", best)
        if any(c["author"] == "manual" for c in best["changes"]):
            parts.append("Changes made by hand are kept as they are. Do not propose another value for those weights.")
    if last:
        show("Last attempt, which did not improve the result:", last)
    if excluded:
        parts.append("The user discarded changes to these weights. Do not touch them: "
                     + ", ".join(f"{c['param']}{c['index']}" for c in excluded))
    if history:
        parts.append("\n".join(["Results of earlier rounds:",
                                *(f"- {w.adapter.llm_line(ref, e['val'])}" + (f"; {judge(e)}" if judge else "")
                                  + f"; changes: {listed(e['changes'])}" for e in history[-HISTORY:])]))
    if error:
        parts.append(f"Your last reply was not valid: {error.message}")
    parts.append(f"User's goal: {goal}")
    return "\n\n".join(parts)


class Late(Exception):
    """Time ran out while working on a round."""


class Run:
    """Iterates unattended up to the target or until a limit trips. This one proposes patches; `ArchRun`, architectures."""

    mode = "weights"

    def __init__(self, w: Workspace, llm: LLM, spec: dict[str, Any], keep: Callable[[dict[str, Any], str | None], str],
                 record: Callable[..., dict[str, Any]]):
        self.id, self.w, self.llm, self.spec = uuid.uuid4().hex, w, llm, spec
        self.keep, self.record = keep, record
        known = {m["id"]: m for m in self.metrics()}
        ids = [c["metric"] for c in spec["criteria"]]
        if any(i not in known for i in ids):
            raise Problem("This model does not have that metric.", "Aquest model no té aquesta mètrica.", 422)
        if len(set(ids)) < len(ids):
            raise Problem("Each metric can only appear once.", "Cada mètrica només pot sortir una vegada.", 422)
        self.wanted = [(c["metric"], c["target"]) for c in spec["criteria"]]
        for c in self.criteria:
            if not c["min"] <= c["target"] <= c["max"] or (c["integer"] and c["target"] % 1):
                raise Problem(*both(lambda: tr(
                    f"The value of “{self.named(c['id'])}” must be {'an integer ' if c['integer'] else ''}between {c['min']} and {c['max']}.",
                    f"El valor de «{self.named(c['id'])}» ha de ser {'un enter ' if c['integer'] else ''}entre {c['min']} i {c['max']}.")), 422)
        limits, price = spec["limits"], spec["price"]
        if limits["rounds"] is None and limits["seconds"] is None and limits["usd"] is None:
            raise Problem("Set at least a limit on rounds, time or cost.", "Posa com a mínim un límit de rondes, de temps o de cost.", 422)
        spec["aim"] = "; ".join(self.aim(c) for c in self.criteria)
        # The language of whoever started the run: it decides how the LLM explains itself.
        self.context = copy_context()
        self.ref: dict[str, Any]
        self.best: dict[str, Any]
        self.setup()
        self.last: dict[str, Any] | None = None
        self.error: Problem | None = None
        self.evals: list[dict[str, Any]] = []
        self.rounds: list[dict[str, Any]] = []
        self.marks: dict[int, tuple[str, int]] = {}  # Where each result of `evals` is.
        self.best_n: int | None = None
        self.best_id: str | None = None
        self.risk = 0.0  # Maximum cost of interrupted replies, which the API does not report.
        self.warning = ""
        self.tokens = {"input": 0, "output": 0}
        self.status, self.reason, self.message = "running", None, ""
        self.start = self.end = time.monotonic()
        self.lock, self.halt = threading.Lock(), threading.Event()
        if self.done(self.best):
            raise Problem("The starting point already meets every criterion. Make them stricter or add one.",
                          "El punt de partida ja compleix tots els criteris. Fes-los més exigents o afegeix-ne algun.", 422)
        if limits["usd"] is not None and not price:
            raise Problem("Limiting the cost requires the model's prices.", "Per limitar el cost calen els preus del model.", 422)
        self.first = self.request()
        if not self.first:
            raise Problem("The cost limit does not cover even one round. Raise it or choose a cheaper model.",
                          "El límit de cost no arriba ni per a una ronda. Apuja'l o tria un model més barat.", 422)

    @property
    def criteria(self) -> list[dict[str, Any]]:
        """Labels and units in the language of whoever is asking now."""
        known = {m["id"]: m for m in self.metrics()}
        return [{**known[i], "target": target} for i, target in self.wanted]

    def named(self, metric: str) -> str:
        return next(m["label"] for m in self.metrics() if m["id"] == metric)

    # What changes with the thing being proposed.

    def metrics(self) -> list[dict[str, Any]]:
        return self.w.adapter.metrics()

    def setup(self) -> None:
        """Sets `ref`, what results are compared with, and `best`, the starting point."""
        s = self.spec
        # Measured again: versions saved long ago may not have every metric.
        self.ref = {"changes": [], "val": drain(self.w.adapter.evaluate(self.w.state(s["base"]), "val"))}
        self.best = s["start"] or self.ref
        self.fixed = [c for c in self.best["changes"] if c["author"] == "manual"]
        self.tried: list[Changes] = [self.best["changes"], *(e["changes"] for e in s["history"])]

    def task(self) -> Task:
        return weights_task(self.spec["max_changes"])

    def compose(self, goal: str) -> str:
        s = self.spec
        return brief(self.w, s["base"], goal, self.best if self.best["changes"] else None, self.last,
                     s["excluded"], [*s["history"], *self.evals], self.error, self.judge)

    def read(self, reply: Reply) -> dict[str, Any]:
        return reply.proposal(self.spec["max_changes"])

    def attempt(self, out: dict[str, Any]) -> dict[str, Any]:
        """Validates the proposal and measures it. The result always has `val`."""
        state = self.w.state(self.spec["base"])
        proposed = [{**c, "author": "llm", "proposed": None} for c in check_changes(state, out["changes"])]
        changes = combine(proposed, self.fixed, self.spec["excluded"])
        if len(changes) == len(self.fixed):
            raise Problem("Every change was to a hand-made or discarded weight.", "Tots els canvis eren en pesos fets a mà o descartats.")
        check_new(changes, self.tried)
        self.tried.append(changes)
        return {"changes": changes, "val": drain(self.w.adapter.evaluate(apply(state, changes), "val"))}

    def store(self, e: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Keeps the result. Returns its identifier and the fields the interface will see."""
        key = self.keep(e, self.best_id)
        return key, {"changes": e["changes"], "val": e["val"], "evaluation": key}

    def result(self, e: dict[str, Any]) -> dict[str, Any]:
        """This round's measurement for the log."""
        return measured(e["changes"], e["val"])

    def measure(self, metric: str, e: dict[str, Any]) -> float:
        return self.w.adapter.score(metric, self.ref["val"], e["val"])

    def choose(self, e: dict[str, Any]) -> dict[str, Any]:
        """The best after a new round: this one, the previous best or an earlier one."""
        return e if self.rank(e) > self.rank(self.best) else self.best

    # What is shared.

    def remaining(self) -> float | None:
        most = self.spec["limits"]["seconds"]
        return None if most is None else most - (time.monotonic() - self.start)

    @staticmethod
    def aim(c: dict[str, Any]) -> str:
        return f"{c['label']} {'≥' if c['better'] == 'max' else '≤'} {c['target']:g} {c['unit']}".rstrip()

    def scores(self, e: dict[str, Any]) -> list[dict[str, Any]]:
        """The value of each criterion and whether it is met, in the order they were defined."""
        out = []
        for c in self.criteria:
            v = self.measure(c["id"], e)
            out.append({"id": c["id"], "value": v, "ok": v >= c["target"] if c["better"] == "max" else v <= c["target"]})
        return out

    def done(self, e: dict[str, Any]) -> bool:
        return all(s["ok"] for s in self.scores(e))

    def rank(self, e: dict[str, Any]) -> tuple[float, ...]:
        """First, how many conditions are met; on a tie, the main metric."""
        main, *rest = self.scores(e)
        return sum(s["ok"] for s in rest), main["value"] if self.criteria[0]["better"] == "max" else -main["value"]

    def judge(self, e: dict[str, Any]) -> str:
        """For the LLM, so it is called while speaking English."""
        return "; ".join(f"{c['label']}: {s['value']:.4g} {c['unit']}".rstrip() + (" (met)" if s["ok"] else " (not met)")
                         for c, s in zip(self.criteria, self.scores(e)))

    @property
    def cost(self) -> float | None:
        p = self.spec["price"]
        if not p or (self.rounds and not any(self.tokens.values())):
            return None
        return (self.tokens["input"] * p["input"] + self.tokens["output"] * p["output"]) / 1e6

    def request(self) -> tuple[str, dict[str, Any]] | None:
        """The next request, or None if the worst possible round would exceed the cost limit."""
        s = self.spec
        with speak("en"):
            main, *rest = [self.aim(c) for c in self.criteria]
            goal = f"reach {main}" + (f", while also meeting: {'; '.join(rest)}" if rest else "") + ". Do not rely on any single point."
            goal += f" So far, the best one has {self.judge(self.best)}."
            if s["goal"]:
                goal += f" Hint: {s['goal']}"
            text = self.compose(goal)
        task = self.context.copy().run(self.task)
        cap = s["max_tokens"] or (MAX_TOKENS if s["provider"]["kind"] == "claude" else None)
        body = self.llm.body(s["provider"], s["model"], text, cap, s["effort"], task=task)
        usd, price = s["limits"]["usd"], s["price"]
        if usd is None:
            return text, body
        # Counts 2 characters per token, on the high side, because digits use many.
        left = usd - (self.cost or 0) - self.risk - len(str(body)) / 2 * price["input"] / 1e6
        room = int(left * 1e6 / price["output"]) if price["output"] else (cap or MAX_TOKENS) if left > 0 else 0
        if room < min(MIN_TOKENS, cap or MIN_TOKENS):
            return None
        return text, self.llm.body(s["provider"], s["model"], text, min(cap, room) if cap else None, s["effort"], task=task)

    def finish(self, reason: str, en: str, ca: str) -> None:
        with self.lock:
            if self.status == "running":
                self.status, self.reason, self.message, self.end = "done", reason, tr(en, ca), time.monotonic()
                self.warning = ""
                self.halt.set()

    def stop(self) -> None:
        self.finish("stopped", "Stopped by hand.", "Aturat a mà.")

    def check(self) -> None:
        if self.status != "running":
            raise Halt

    def launch(self) -> None:
        def work() -> None:
            try:
                self.loop()
            except Halt:
                pass
            except Problem as e:
                self.finish("error", e.en, e.ca)
            except Exception as e:
                self.finish("error", f"Unexpected error: {type(e).__name__}.", f"Error inesperat: {type(e).__name__}.")

        self.start = time.monotonic()
        threading.Thread(target=copy_context().run, args=(work,), name=f"run-{self.id}", daemon=True).start()

    def loop(self) -> None:
        s, limits = self.spec, self.spec["limits"]
        stalled = invalid = errors = 0
        nxt = self.first
        while self.status == "running":
            left = self.remaining()
            if limits["rounds"] is not None and len(self.rounds) >= limits["rounds"]:
                return self.finish("rounds", f"The maximum number of rounds was reached ({limits['rounds']}).",
                                   f"S'ha arribat al màxim de rondes ({limits['rounds']}).")
            if left is not None and left <= 0:
                return self.finish("time", "Time ran out.", "S'ha acabat el temps.")
            if limits["stalled"] is not None and stalled >= limits["stalled"]:
                return self.finish("stalled", f"Rounds in a row without improvement: {stalled}.",
                                   f"Rondes seguides sense millorar: {stalled}.")
            if limits["invalid"] is not None and invalid >= limits["invalid"]:
                return self.finish("invalid", f"Invalid proposals in a row: {invalid}.", f"Propostes no vàlides seguides: {invalid}.")
            if limits["usd"] is not None and self.rounds and self.cost is None:
                return self.finish("cost", "The provider does not report tokens, so the cost cannot be controlled.",
                                   "El proveïdor no informa dels tokens i no es pot controlar el cost.")
            nxt = nxt or self.request()
            if not nxt:
                return self.finish("cost", "Another round could exceed the cost limit.",
                                   "Una altra ronda podria superar el límit de cost.")
            (text, body), nxt = nxt, None
            waits = [x for x in (limits["wait"], left) if x is not None]
            try:
                reply = self.llm.ask(s["provider"], body, min(waits, default=None), self.check)
            except Failure as x:
                if left is not None and time.monotonic() - self.start >= limits["seconds"]:
                    return self.finish("time", "Time ran out while the LLM was replying.", "S'ha acabat el temps mentre l'LLM responia.")
                errors += 1
                if not x.retry or (limits["errors"] is not None and errors >= limits["errors"]):
                    raise
                cap = body.get("max_tokens") or body.get("max_completion_tokens")
                if x.charged and s["price"] and cap:
                    self.risk += (len(str(body)) / 2 * s["price"]["input"] + cap * s["price"]["output"]) / 1e6
                pause = min(60, PAUSE * 2 ** min(errors - 1, 10))
                said = x.message.rstrip(".")
                self.warning = tr(f"{said}. Errors in a row: {errors}. Retrying in {pause:g} s.",
                                  f"{said}. Errors seguits: {errors}. Es torna a provar d'aquí a {pause:g} s.")
                self.halt.wait(pause if left is None else max(0, min(pause, limits["seconds"] - (time.monotonic() - self.start))))
                continue
            if self.status != "running":
                return
            errors, self.warning = 0, ""
            for k, v in (reply.usage or {}).items():
                self.tokens[k] += v
            entry = {"n": len(self.rounds) + 1, "error": None, "changes": [], "evaluation": None, "val": None, "trained": None, "scores": None}
            summary, e = "", None
            try:
                out = self.read(reply)
                summary = out["summary"]
                e = self.attempt(out)
            except Late:
                self.record(s, text, reply.text, summary, tr("Time ran out.", "S'ha acabat el temps."))
                return self.finish("time", "Time ran out while the last proposal was being measured.",
                                   "S'ha acabat el temps mentre es mesurava l'última proposta.")
            except Problem as x:
                entry["error"], self.error = x.message, x
                invalid, stalled = invalid + 1, stalled + 1
            entry["proposal"] = self.record(s, text, reply.text, summary, entry["error"], [self.result(e)] if e else [])
            if e:
                key, shown = self.store(e)
                entry.update(shown, scores=self.scores(e))
                self.error, invalid = None, 0
                self.evals.append(e)
                self.marks[id(e)] = key, entry["n"]
                best = self.choose(e)
                self.last = None if best is e else e
                stalled = stalled + 1 if best is self.best else 0
                self.best = best
                self.best_id, self.best_n = self.marks.get(id(best), (None, None))
            self.rounds.append(entry)
            if e and self.done(e):
                return self.finish("target", f"Round {entry['n']} meets every criterion on validation.",
                                   f"La ronda {entry['n']} compleix tots els criteris a validació.")

    def view(self, since: int = 0) -> dict[str, Any]:
        s = self.spec
        end = time.monotonic() if self.status == "running" else self.end
        return {"id": self.id, "mode": self.mode, "base": s["base"], "status": self.status, "reason": self.reason, "message": self.message,
                "warning": self.warning, "criteria": [{**c, **v} for c, v in zip(self.criteria, self.scores(self.best))], "limits": s["limits"], "model": s["model"],
                "provider": s["provider"]["label"], "chain": s["chain"], "total": len(self.rounds), "best": self.best_n,
                "tokens": dict(self.tokens), "cost": self.cost,
                "elapsed": round(end - self.start, 1), "rounds": self.rounds[since:]}
