"""Rounds: proposing again knowing the effect of the previous patch, by hand or automatically up to a target."""
from __future__ import annotations

import hashlib
import threading
import time
import uuid
from collections.abc import Callable
from contextvars import copy_context
from typing import Any

import torch

from .adapters import State
from .context import Changes, Context, manual, measure_half, measure_part, place
from .edits import covers
from .i18n import both, speak, tr
from .llm import CACHE_WRITE, LLM, MAX_TOKENS, Failure, Reply, Task, check_fits
from .matrices import refs_of
from .protocol import Request, converse, read_proposal
from .remote import Lost
from .results import score, summary, told
from .store import Problem, Workspace, drain, resolve

PAUSE = 5  # Seconds before retrying a failed request. Doubles with each consecutive error, up to a minute.
MIN_TOKENS = 4000  # Below this, the reply would almost always be cut off.


class Halt(Exception):
    """The run was stopped while a reply was arriving."""


def patch_key(base: State, new: State) -> str:
    """A fingerprint of the result: the parameters a patch changes, with the 4 decimals the LLM sees.
    Empty if it changes none, so the same patch written in another way has the same one."""
    digest, touched = hashlib.sha256(), False
    for name in sorted(base):
        if new[name] is base[name]:
            continue
        # What is not finite gets a whole number of its own, apart from the rest.
        a, b = (torch.round(t[name].double() * 1e4).nan_to_num(nan=9e18, posinf=8e18, neginf=-8e18).long() for t in (base, new))
        if not torch.equal(a, b):
            touched = True
            digest.update(name.encode("utf-8", "replace") + b"\0" + b.numpy().tobytes())
    return digest.hexdigest() if touched else ""


def key_of(base: State, e: dict[str, Any]) -> str:
    """The fingerprint of an evaluation."""
    return patch_key(base, resolve(base, e.get("ops", []), e["changes"], e.get("excluded", [])))


def check_new(key: str, tried: list[str]) -> None:
    if not key:
        raise Problem("The proposal changes no weight.", "La proposta no canvia cap pes.", 422)
    if key in tried:
        raise Problem("These changes have already been tried.", "Aquests canvis ja s'han provat.", 422)


def admit(state: State, ops: Changes, changes: Changes, fixed_ops: Changes, fixed: Changes, excluded: Changes,
          tried: list[str]) -> tuple[Changes, Changes]:
    """The operations and changes to evaluate, from the LLM's proposal: without what would replace something
    done by hand or discarded, and with what was done by hand. Raises a Problem if it is not worth evaluating."""
    skip = {place(c) for c in [*fixed, *excluded]}
    kept = [c for c in changes if place(c) not in skip and not any(covers(o, c["param"], c["index"]) for o in fixed_ops)]
    if not ops and not kept:
        raise Problem("Every change was to a hand-made or discarded weight.", "Tots els canvis eren en pesos fets a mà o descartats.")
    ops, changes = [*ops, *fixed_ops], [*kept, *fixed]
    check_new(patch_key(state, resolve(state, ops, changes, excluded)), tried)
    return ops, changes


def measured(changes: Changes, figures: dict[str, Any], ops: Changes = ()) -> dict[str, Any]:
    """What the proposal log keeps of an evaluated patch. Always in the same order, so none is repeated."""
    return {"changes": [{k: c[k] for k in ("param", "index", "before", "after", "author")} for c in sorted(changes, key=place)],
            **({"ops": [{k: o[k] for k in ("param", "rows", "cols", "rest", "op", "value", "ref", "author") if k in o} for o in ops]} if ops else {}),
            **figures}


def parts_of(w: Workspace, state: State, tick: Callable[[float], None] | None = None) -> dict[str, dict[str, Any]]:
    return {part: measure_part(w, state, part, tick) for part in ("explore", "confirm")}


def figures(e: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The figures of each half of validation, for the interface."""
    return {p: summary(e[p]) for p in ("explore", "confirm")}


class Late(Exception):
    """Time ran out while working on a round."""


class Changed(Problem):
    """The network or the evaluation is not the one the run started with."""


class Run:
    """Iterates unattended, proposing patches, up to the target or until a limit trips."""

    mode = "weights"

    def __init__(self, w: Workspace, llm: LLM, spec: dict[str, Any], keep: Callable[[dict[str, Any], str | None], str],
                 record: Callable[..., dict[str, Any]]):
        self.id, self.w, self.llm, self.spec = uuid.uuid4().hex, w, llm, spec
        self.keep, self.record = keep, record
        self._definitions = w.adapter.definitions() if hasattr(w.adapter, "definitions") else []
        known = {m["id"]: m for m in self.metrics()}
        ids = [c["metric"] for c in spec["criteria"]]
        if any(i not in known for i in ids):
            raise Problem("This model does not have that metric.", "Aquest model no té aquesta mètrica.", 422)
        if len(set(ids)) < len(ids):
            raise Problem("Each metric can only appear once.", "Cada mètrica només pot sortir una vegada.", 422)
        self.wanted = [(c["metric"], c["target"]) for c in spec["criteria"]]
        for c in self.criteria:
            low, high, target = c["min"], c["max"], c["target"]  # None: no limit.
            if (low is not None and target < low) or (high is not None and target > high) or (c["integer"] and target % 1):
                raise Problem(*both(lambda: self.wrong_target(c)), 422)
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
        self.billed = 0.0  # Input tokens as billed: cached ones count more or less than one.
        self.errors = 0
        self.steps: list[dict[str, Any]] = []  # Queries and trials of the round in progress.
        self.warning = ""
        self.tokens = {"input": 0, "output": 0}
        self.status, self.reason, self.message = "running", None, ""
        self.opening: str | list[dict[str, str]] = ""  # What the first request of the round says.
        self.start = self.end = time.monotonic()
        self.launched = False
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

    def wrong_target(self, c: dict[str, Any]) -> str:
        low, high, name, whole = c["min"], c["max"], self.named(c["id"]), c["integer"]
        en, ca = "an integer" if whole else "", "un enter" if whole else ""
        if low is not None and high is not None:
            en, ca = f"{en} between {low} and {high}", f"{ca} entre {low} i {high}"
        elif low is not None:
            en, ca = f"{en}, at least {low}" if whole else f"at least {low}", f"{ca}, com a mínim {low}" if whole else f"com a mínim {low}"
        elif high is not None:
            en, ca = f"{en}, at most {high}" if whole else f"at most {high}", f"{ca}, com a màxim {high}" if whole else f"com a màxim {high}"
        return tr(f"The value of “{name}” must be {en.strip()}.", f"El valor de «{name}» ha de ser {ca.strip()}.")

    @property
    def criteria(self) -> list[dict[str, Any]]:
        """Labels and units in the language of whoever is asking now."""
        known = {m["id"]: m for m in self.metrics()}
        return [{**known[i], "target": target} for i, target in self.wanted]

    def named(self, metric: str) -> str:
        return next(m["label"] for m in self.metrics() if m["id"] == metric)

    def metrics(self) -> list[dict[str, Any]]:
        live = self.w.adapter.metrics()
        # With those of the start: the files may change meanwhile, and the adapter then knows none until it runs again.
        have = {m["id"] for m in live}
        return [*live, *told([m for m in self._definitions if m["id"] not in have])]

    def _same(self, e: dict[str, Any]) -> None:
        if any(e[k].get("measured_with") != self.ref["val"].get("measured_with") for k in ("val", "explore", "confirm") if k in e):
            raise Changed("The network or the evaluation changed during the iteration, so the results cannot be compared. Start it again.",
                          "La xarxa o l'avaluació han canviat durant la iteració, i els resultats no es poden comparar. Torna-la a començar.",
                          409)

    def setup(self) -> None:
        """Sets `ref`, what results are compared with, and `best`, the starting point."""
        s = self.spec
        # Measured again: versions saved long ago may not have every metric.
        state = self.w.state(s["base"])
        # A slow one is not measured while the preview waits, nor twice with the same.
        if self.w.adapter.can.on_demand:
            if not (val := self.w.evaluation(s["base"]).get("val")):
                raise Problem("This version is not measured yet. Measure it first, and then start the automatic iteration.",
                              "Aquesta versió encara no s'ha mesurat. Mesura-la primer i després comença la iteració automàtica.", 409)
        else:
            val = drain(self.w.adapter.evaluate(state, "val"))
        self.ref = {"changes": [], "val": val}
        self.best = s["start"] or self.ref
        if s.get("tools"):
            self.ref.update({p: measure_half(self.w, s["base"], state, p) for p in ("explore", "confirm")})  # Kept for the next one.
            if self.best is not self.ref:
                new = resolve(state, self.best.get("ops", []), self.best["changes"], self.best.get("excluded", []))
                self.best = {**self.best, **parts_of(self.w, new)}
        self.fixed, self.fixed_ops = manual(self.best["changes"]), manual(self.best.get("ops", []))
        self.tried = [key_of(state, e) for e in (self.best, *s["history"])]

    def task(self) -> Task:
        return self.asked.task(bool(self.spec.get("tools")))

    def compose(self, goal: str) -> str:
        s = self.spec
        best = self.best if self.best["changes"] or self.best.get("ops") else None

        def ask() -> tuple[Context, Request]:
            with speak("en"):
                criteria = "; ".join(self.aim(c) for c in self.criteria)
            ctx = Context(self.w, s["base"], goal, best=best, last=self.last, excluded=s["excluded"], history=[*s["history"], *self.evals],
                          error=self.error, judge=self.judge, criteria=criteria, budget=s.get("tools"), max_statements=s["max_changes"],
                          limits=s["protocol"].limits, check=self.on_time)
            return ctx, s["protocol"].request(ctx)

        self.ctx, self.asked = self.context.copy().run(ask)
        s["system"] = self.asked.system
        self.opening = self.asked.messages if s.get("tools") or len(self.asked.messages) > 1 else self.asked.text
        return self.asked.text

    def read(self, reply: Reply) -> dict[str, Any]:
        out = reply.proposal()
        return {"summary": out.summary, "proposal": out}

    def attempt(self, out: dict[str, Any]) -> dict[str, Any]:
        """Validates the proposal and measures it. The result always has `val`."""
        s = self.spec
        state, excluded = self.w.state(s["base"]), s["excluded"]
        found = read_proposal(state, out["proposal"], s["protocol"].limits, self.w.drafts, s["max_changes"], self.w.name,
                              getattr(self.w.adapter, "locked", ()))
        ops, changes = admit(state, *found, self.fixed_ops, self.fixed, excluded, self.tried)
        e = {"changes": changes, "ops": ops, "excluded": excluded}
        self.tried.append(key_of(state, e))
        self.guard(self.best, self.last, e)
        new = resolve(state, ops, changes, excluded)
        # A slow measurement does not have to end for the run to be stopped or be out of time.
        tick = (lambda _: self.on_time()) if self.w.adapter.can.on_demand else None
        e = {**e, "val": drain(self.w.adapter.evaluate(new, "val"), tick),
             **(parts_of(self.w, new, tick) if self.spec.get("tools") else {})}
        self._same(e)
        return e

    def guard(self, *es: dict[str, Any] | None) -> None:
        """The matrices of these rounds are not deleted to free space, until the next iteration on this model."""
        try:
            self.w.drafts.hold(f"run {self.w.name}", {r for e in es if e for r in refs_of(e.get("ops", []))})
        except Problem:
            pass  # They are protected, although not after a restart.

    def store(self, e: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Keeps the result. Returns its identifier and the fields the interface will see."""
        key = self.keep(e, self.best_id)
        return key, {"changes": e["changes"], "ops": e["ops"], "val": e["val"], "evaluation": key,
                     **({"parts": figures(e)} if "confirm" in e else {})}

    def result(self, e: dict[str, Any]) -> dict[str, Any]:
        """This round's measurement for the log."""
        halves = {p: summary(e[p]) for p in ("explore", "confirm") if p in e}
        return measured(e["changes"], {**summary(e["val"]), **halves}, e["ops"])

    def measure(self, metric: str, e: dict[str, Any], half: str = "confirm") -> float:
        """With tools, criteria are decided on the half of validation the LLM never sees."""
        key = half if half in e else "val"
        try:
            return score(metric, self.ref[key], e[key])
        except KeyError:  # Such as the hits of a class that has no example in one half.
            raise Problem(f"The metric “{self.named(metric)}” cannot be computed on half of validation. Choose another one, "
                          "or iterate without “Can query and try”.",
                          f"La mètrica «{self.named(metric)}» no es pot calcular en una meitat de la validació. Tria'n una altra, "
                          "o itera sense «Pot consultar i provar».", 422) from None

    def choose(self, e: dict[str, Any]) -> dict[str, Any]:
        """The best after a new round: this one, the previous best or an earlier one."""
        return e if self.rank(e) > self.rank(self.best) else self.best

    def remaining(self) -> float | None:
        most = self.spec["limits"]["seconds"]
        return None if most is None else most - (time.monotonic() - self.start)

    @staticmethod
    def aim(c: dict[str, Any]) -> str:
        return f"{c['label']} {'≥' if c['better'] == 'max' else '≤'} {c['target']:g} {c['unit']}".rstrip()

    def scores(self, e: dict[str, Any], **half: str) -> list[dict[str, Any]]:
        """The value of each criterion and whether it is met, in the order they were defined."""
        out = []
        for c in self.criteria:
            v = self.measure(c["id"], e, **half)
            out.append({"id": c["id"], "value": v, "ok": v >= c["target"] if c["better"] == "max" else v <= c["target"]})
        return out

    def done(self, e: dict[str, Any]) -> bool:
        return all(s["ok"] for s in self.scores(e))

    def rank(self, e: dict[str, Any]) -> tuple[float, ...]:
        """First, how many conditions are met; on a tie, the main metric."""
        main, *rest = self.scores(e)
        return sum(s["ok"] for s in rest), main["value"] if self.criteria[0]["better"] == "max" else -main["value"]

    def judge(self, e: dict[str, Any]) -> str:
        """For the LLM, so it is called while speaking English. With tools it only states exploration figures."""
        half = {"half": "explore"} if "explore" in e else {}
        return "; ".join(f"{c['label']}: {s['value']:.4g} {c['unit']}".rstrip() + (" (met)" if s["ok"] else " (not met)")
                         for c, s in zip(self.criteria, self.scores(e, **half)))

    @property
    def cost(self) -> float | None:
        p = self.spec["price"]
        if not p or (self.rounds and not any(self.tokens.values())):
            return None
        return (self.billed * p["input"] + self.tokens["output"] * p["output"]) / 1e6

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
        body = self.fit(self.opening)
        return body and (text, body)

    def fit(self, user: str | list[dict[str, str]]) -> dict[str, Any] | None:
        """The body of a request, or None if the worst possible reply would exceed the cost limit."""
        s = self.spec
        task = self.context.copy().run(self.task)
        if s.get("context"):
            check_fits(task, user if isinstance(user, str) else "".join(m["content"] for m in user), s["context"])
        cap = s["max_tokens"] or (MAX_TOKENS if s["provider"]["kind"] == "claude" else None)
        body = self.llm.body(s["provider"], s["model"], user, cap, s["effort"], task=task)
        usd, price = s["limits"]["usd"], s["price"]
        if usd is None:
            return body
        left = usd - (self.cost or 0) - self.risk - self.input_cost(body)
        room = int(left * 1e6 / price["output"]) if price["output"] else (cap or MAX_TOKENS) if left > 0 else 0
        if room < min(MIN_TOKENS, cap or MIN_TOKENS):
            return None
        return self.llm.body(s["provider"], s["model"], user, min(cap, room) if cap else None, s["effort"], task=task)

    def again(self, body: dict[str, Any]) -> Callable[[], dict[str, Any] | None]:
        """For a request already built: a repetition is built again, as a failed one may have cost something."""
        ready = [body]
        return lambda: ready.pop() if ready else self.fit(self.opening)

    def input_cost(self, body: dict[str, Any]) -> float:
        """On the high side: 2 characters per token, because digits use many, and everything written to the cache."""
        write = CACHE_WRITE if "cache_control" in body else 1
        return len(str(body)) / 2 * self.spec["price"]["input"] * write / 1e6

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

    def on_time(self) -> None:
        """For the protocol's code, which may take long."""
        self.check()
        if self.launched and (left := self.remaining()) is not None and left <= 0:
            raise Late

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

        self.start, self.launched = time.monotonic(), True
        threading.Thread(target=copy_context().run, args=(work,), name=f"run-{self.id}", daemon=True).start()

    def loop(self) -> None:
        s, limits = self.spec, self.spec["limits"]
        stalled = invalid = 0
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
            try:
                nxt = nxt or self.request()
            except Late:
                return self.finish("time", "Time ran out.", "S'ha acabat el temps.")
            if not nxt:
                return self.finish("cost", "Another round could exceed the cost limit.",
                                   "Una altra ronda podria superar el límit de cost.")
            (text, body), nxt = nxt, None
            self.steps = []
            reply = self.converse(body)
            if reply is None:
                return
            entry = {"n": len(self.rounds) + 1, "error": None, "changes": [], "ops": [], "evaluation": None, "val": None, "scores": None}
            summary, e = "", None
            try:
                out = self.read(reply)
                summary = out["summary"]
                e = self.attempt(out)
            except Late:
                self.record(s, text, reply.text, summary, tr("Time ran out.", "S'ha acabat el temps."), steps=self.steps)
                return self.finish("time", "Time ran out while the last proposal was being measured.",
                                   "S'ha acabat el temps mentre es mesurava l'última proposta.")
            except Changed as x:  # The reply is paid for.
                self.record(s, text, reply.text, summary, x.message, steps=self.steps)
                raise
            except Halt:  # The reply is paid for.
                self.record(s, text, reply.text, summary, tr("Stopped by hand.", "Aturat a mà."), steps=self.steps)
                raise
            except Problem as x:
                if isinstance(x, Lost) and x.status in (503, 504):  # Without the server no proposal can be measured: asking again only costs.
                    self.record(s, text, reply.text, summary, x.message, steps=self.steps)
                    raise
                entry["error"], self.error = x.message, x
                invalid, stalled = invalid + 1, stalled + 1
            entry["proposal"] = self.record(s, text, reply.text, summary, entry["error"], [self.result(e)] if e else [],
                                            steps=self.steps)
            if e:
                key, shown = self.store(e)
                entry.update(shown, scores=self.scores(e))
                self.error, invalid = None, 0
                self.evals.append(e)
                self.marks[id(e)] = key, entry["n"]
                best = self.choose(e)
                last = None if best is e else e
                stalled = stalled + 1 if best is self.best else 0
                self.best = best
                self.last = last
                self.guard(best, last)
                self.best_id, self.best_n = self.marks.get(id(best), (None, None))
            self.rounds.append(entry)
            if e and self.done(e):
                return self.finish("target", f"Round {entry['n']} meets every criterion on validation.",
                                   f"La ronda {entry['n']} compleix tots els criteris a validació.")

    def converse(self, first: dict[str, Any]) -> Reply | None:
        """A whole round. None if the run ended in the middle of it."""
        ready, said = [first], [""]

        class Ended(Exception):
            pass

        def ask(messages: list[dict[str, str]]) -> Reply:
            reply = self.send(self.again(ready.pop()) if ready else lambda: self.fit(messages))
            if reply is None:
                raise Ended
            said.append(reply.text)
            return reply

        try:
            return converse(self.spec["protocol"], self.ctx, self.asked, ask, self.steps.append)
        except Ended:
            return None
        except Late:
            # The reply is paid for: it is kept even if there was no time to read it.
            self.record(self.spec, self.asked.text, said[-1], "", tr("Time ran out.", "S'ha acabat el temps."), steps=self.steps)
            self.finish("time", "Time ran out while the protocol was reading the reply.",
                        "S'ha acabat el temps mentre el protocol llegia la resposta.")
            return None

    def send(self, make: Callable[[], dict[str, Any] | None]) -> Reply | None:
        """Sends one request, repeating it after errors that are worth it, and counts its tokens.
        None if a limit ended the run first."""
        s, limits = self.spec, self.spec["limits"]
        while self.status == "running":
            left = self.remaining()
            if left is not None and left <= 0:
                self.finish("time", "Time ran out.", "S'ha acabat el temps.")
                return None
            body = make()
            if not body:
                self.finish("cost", "Another request could exceed the cost limit.",
                            "Una altra petició podria superar el límit de cost.")
                return None
            waits = [x for x in (limits["wait"], left) if x is not None]
            try:
                reply = self.llm.ask(s["provider"], body, min(waits, default=None), self.check)
            except Failure as x:
                if left is not None and time.monotonic() - self.start >= limits["seconds"]:
                    self.finish("time", "Time ran out while the LLM was replying.", "S'ha acabat el temps mentre l'LLM responia.")
                    return None
                self.errors += 1
                if not x.retry or (limits["errors"] is not None and self.errors >= limits["errors"]):
                    raise
                cap = body.get("max_tokens") or body.get("max_completion_tokens")
                if x.charged and s["price"] and cap:
                    self.risk += self.input_cost(body) + cap * s["price"]["output"] / 1e6
                pause = min(60, PAUSE * 2 ** min(self.errors - 1, 10))
                said = x.message.rstrip(".")
                self.warning = tr(f"{said}. Errors in a row: {self.errors}. Retrying in {pause:g} s.",
                                  f"{said}. Errors seguits: {self.errors}. Es torna a provar d'aquí a {pause:g} s.")
                self.halt.wait(pause if left is None else max(0, min(pause, limits["seconds"] - (time.monotonic() - self.start))))
                continue
            if self.status != "running":
                return None
            self.errors, self.warning = 0, ""
            usage = reply.usage or {}
            for k in self.tokens:
                self.tokens[k] += usage.get(k, 0)
            self.billed += usage.get("billed", usage.get("input", 0))
            return reply
        return None

    def view(self, since: int = 0) -> dict[str, Any]:
        s = self.spec
        end = time.monotonic() if self.status == "running" else self.end
        return {"id": self.id, "mode": self.mode, "base": s["base"], "status": self.status, "reason": self.reason, "message": self.message,
                "warning": self.warning, "criteria": [{**c, **v} for c, v in zip(self.criteria, self.scores(self.best))], "limits": s["limits"], "model": s["model"],
                "provider": s["provider"]["label"], "chain": s["chain"], "total": len(self.rounds), "best": self.best_n,
                "tokens": dict(self.tokens), "cost": self.cost, "excluded": s.get("excluded", []),
                "elapsed": round(end - self.start, 1), "rounds": self.rounds[since:],
                "tools": s.get("tools"), "steps": list(self.steps) if self.status == "running" else []}
