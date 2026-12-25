"""Rondes: tornar a proposar sabent l'efecte del pegat anterior, a mà o automàticament fins a una fita."""
from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

from .llm import LLM, MAX_TOKENS
from .store import Problem, Workspace, apply, check_changes, drain

STALL, INVALID, HISTORY = 5, 2, 20
MIN_TOKENS = 4000  # Per sota d'això, la resposta sortiria tallada gairebé sempre.

Changes = list[dict[str, Any]]


def place(c: dict[str, Any]) -> tuple:
    return (c["param"], *c["index"])


def num(x: float) -> str:
    return f"{x:.6g}"


def brief(w: Workspace, base: str, goal: str, best: dict[str, Any] | None = None, last: dict[str, Any] | None = None,
          excluded: Changes = (), history: list[dict[str, Any]] = (), error: str = "") -> str:
    """El text que rep l'LLM. `best` i `last` són avaluacions: {"changes", "val"}."""
    ref = w.version(base)["evaluation"]["val"]
    parts = [w.adapter.llm_context(w.state(base), ref)]

    def show(title: str, e: dict[str, Any]) -> None:
        lines = [f"{c['param']}{c['index']}: {num(c['before'])} -> {num(c['after'])}"
                 + (" (fet a mà)" if c["author"] == "manual" else "") for c in e["changes"]]
        parts.append("\n".join([title, *lines, w.adapter.llm_effect(ref, e["val"])]))

    if best:
        show("Pegat avaluat del qual has de partir, sobre els pesos de dalt:", best)
        if any(c["author"] == "manual" for c in best["changes"]):
            parts.append("Els canvis fets a mà es mantenen tal com són. No proposis cap altre valor per a aquests pesos.")
    if last:
        show("Últim intent, que no ha millorat el resultat:", last)
    if excluded:
        parts.append("L'usuari ha descartat canvis en aquests pesos. No els toquis: "
                     + ", ".join(f"{c['param']}{c['index']}" for c in excluded))
    if history:
        parts.append("\n".join(["Resultat de les rondes anteriors:",
                                *(f"- {w.adapter.llm_line(ref, e['val'])}" for e in history[-HISTORY:])]))
    if error:
        parts.append(f"La teva última resposta no era vàlida: {error}")
    parts.append(f"Objectiu de l'usuari: {goal}")
    return "\n\n".join(parts)


class Run:
    """Itera sense intervenció fins a la fita o fins que salta un límit."""

    def __init__(self, w: Workspace, llm: LLM, spec: dict[str, Any], keep: Callable[[dict[str, Any]], str],
                 record: Callable[..., dict[str, Any]]):
        self.id, self.w, self.llm, self.spec = uuid.uuid4().hex, w, llm, spec
        self.keep, self.record = keep, record
        self.metric = next((m for m in w.adapter.metrics() if m["id"] == spec["metric"]), None)
        if not self.metric:
            raise Problem("Aquest model no té aquesta mètrica.", 422)
        self.ref = {"changes": [], "val": w.version(spec["base"])["evaluation"]["val"]}
        self.best = spec["start"] or self.ref
        self.fixed = [c for c in self.best["changes"] if c["author"] == "manual"]
        self.skip = {place(c) for c in [*self.fixed, *spec["excluded"]]}
        self.last: dict[str, Any] | None = None
        self.error = ""
        self.evals: list[dict[str, Any]] = []
        self.rounds: list[dict[str, Any]] = []
        self.best_n: int | None = None
        self.tokens = {"input": 0, "output": 0}
        self.status, self.reason, self.message = "running", None, ""
        self.start = self.end = time.monotonic()
        self.lock = threading.Lock()
        if self.score(self.best) >= spec["target"]:
            raise Problem(f"El punt de partida ja compleix la fita ({self.score(self.best):.1f} %). Posa'n una de més alta.", 422)
        limits, price = spec["limits"], spec["price"]
        if limits["usd"] is not None and not price:
            raise Problem("Per limitar el cost calen els preus del model.", 422)
        self.first = self.request()
        if not self.first:
            raise Problem("El límit de cost no arriba ni per a una ronda. Apuja'l o tria un model més barat.", 422)

    def score(self, e: dict[str, Any]) -> float:
        return self.w.adapter.score(self.spec["metric"], e["val"])

    @property
    def cost(self) -> float | None:
        p = self.spec["price"]
        if not p or (self.rounds and not any(self.tokens.values())):
            return None
        return (self.tokens["input"] * p["input"] + self.tokens["output"] * p["output"]) / 1e6

    def request(self) -> tuple[str, dict[str, Any]] | None:
        """La petició següent, o None si la pitjor ronda possible superaria el límit de cost."""
        s = self.spec
        goal = f"arribar a {self.metric['label'].lower()} ≥ {s['target']:g} %, sense dependre de cap punt concret."
        if s["goal"]:
            goal += f" Indicació: {s['goal']}"
        text = brief(self.w, s["base"], goal, self.best if self.best["changes"] else None, self.last,
                     s["excluded"], self.evals, self.error)
        body = self.llm.body(s["provider"], s["model"], text)
        usd, price = s["limits"]["usd"], s["price"]
        if usd is None:
            return text, body
        # Compta 2 caràcters per token, a l'alça, perquè les xifres en gasten molts.
        left = usd - (self.cost or 0) - len(str(body)) / 2 * price["input"] / 1e6
        room = int(left * 1e6 / price["output"]) if price["output"] else MAX_TOKENS if left > 0 else 0
        if room < MIN_TOKENS:
            return None
        return text, self.llm.body(s["provider"], s["model"], text, min(MAX_TOKENS, room))

    def finish(self, reason: str, message: str) -> None:
        with self.lock:
            if self.status == "running":
                self.status, self.reason, self.message, self.end = "done", reason, message, time.monotonic()

    def stop(self) -> None:
        self.finish("stopped", "Aturat a mà.")

    def launch(self) -> None:
        def work() -> None:
            try:
                self.loop()
            except Problem as e:
                self.finish("error", e.message)
            except Exception as e:
                self.finish("error", f"Error inesperat: {type(e).__name__}.")

        self.start = time.monotonic()
        threading.Thread(target=work, daemon=True).start()

    def loop(self) -> None:
        s, limits = self.spec, self.spec["limits"]
        stalled = invalid = 0
        while self.status == "running":
            left = None if limits["seconds"] is None else limits["seconds"] - (time.monotonic() - self.start)
            if len(self.rounds) >= limits["rounds"]:
                return self.finish("rounds", f"S'ha arribat al màxim de rondes ({limits['rounds']}).")
            if left is not None and left <= 0:
                return self.finish("time", "S'ha acabat el temps.")
            if stalled >= STALL:
                return self.finish("stalled", f"{STALL} rondes seguides sense millorar.")
            if invalid >= INVALID:
                return self.finish("invalid", f"{INVALID} propostes no vàlides seguides.")
            if limits["usd"] is not None and self.rounds and self.cost is None:
                return self.finish("cost", "El proveïdor no informa dels tokens i no es pot controlar el cost.")
            nxt = self.request() if self.rounds else self.first
            if not nxt:
                return self.finish("cost", "Una altra ronda podria superar el límit de cost.")
            text, body = nxt
            try:
                reply = self.llm.ask(s["provider"], body, min(300, left) if left is not None else 300)
            except Problem:
                if left is not None and time.monotonic() - self.start >= limits["seconds"]:
                    return self.finish("time", "S'ha acabat el temps mentre l'LLM responia.")
                raise
            if self.status != "running":
                return
            for k, v in (reply.usage or {}).items():
                self.tokens[k] += v
            entry = {"n": len(self.rounds) + 1, "error": None, "changes": [], "evaluation": None, "val": None, "score": None}
            summary, e = "", None
            try:
                out = reply.proposal()
                summary = out["summary"]
                state = self.w.state(s["base"])
                changes = [{**c, "author": "llm", "proposed": None} for c in check_changes(state, out["changes"])
                           if place(c) not in self.skip]
                if not changes:
                    raise Problem("Tots els canvis eren en pesos fets a mà o descartats.")
                changes += self.fixed
                e = {"changes": changes, "val": drain(self.w.adapter.evaluate(apply(state, changes), "val"))}
            except Problem as x:
                entry["error"] = self.error = x.message
                invalid, stalled = invalid + 1, stalled + 1
            entry["proposal"] = self.record(s, text, summary)
            if e:
                entry.update(changes=e["changes"], val=e["val"], score=self.score(e), evaluation=self.keep(e))
                self.error, invalid = "", 0
                self.evals.append(e)
                if self.score(e) > self.score(self.best):
                    self.best, self.best_n, self.last, stalled = e, entry["n"], None, 0
                else:
                    self.last, stalled = e, stalled + 1
            self.rounds.append(entry)
            if self.score(self.best) >= s["target"]:
                return self.finish("target", f"Fita assolida: {self.score(self.best):.1f} % a validació.".replace(".", ",", 1))

    def view(self, since: int = 0) -> dict[str, Any]:
        s = self.spec
        end = time.monotonic() if self.status == "running" else self.end
        return {"id": self.id, "base": s["base"], "status": self.status, "reason": self.reason, "message": self.message,
                "metric": self.metric["label"], "target": s["target"], "limits": s["limits"], "model": s["model"],
                "provider": s["provider"]["label"], "chain": s["chain"], "total": len(self.rounds), "best": self.best_n,
                "score": self.score(self.best), "tokens": dict(self.tokens), "cost": self.cost,
                "elapsed": round(end - self.start, 1), "rounds": self.rounds[since:]}
