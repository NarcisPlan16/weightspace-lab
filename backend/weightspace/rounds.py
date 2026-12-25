"""Rondes: tornar a proposar sabent l'efecte de la millora anterior, a mà o automàticament fins a una fita."""
from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

from .llm import LLM, MAX_TOKENS, Failure, Reply, Task, weights_task
from .store import Problem, Workspace, apply, check_changes, drain

HISTORY = 20
LISTED = 12  # Canvis que es detallen a cada línia de l'historial.
PAUSE = 5  # Segons abans de repetir una petició fallida. Es dobla a cada error seguit, fins a un minut.
MIN_TOKENS = 4000  # Per sota d'això, la resposta sortiria tallada gairebé sempre.

Changes = list[dict[str, Any]]


class Halt(Exception):
    """L'execució s'ha aturat mentre arribava una resposta."""


def place(c: dict[str, Any]) -> tuple:
    return (c["param"], *c["index"])


def num(x: float) -> str:
    return f"{x:.6g}"


def patch_key(changes: Changes) -> frozenset:
    """El que distingeix una millora d'una altra, amb els 4 decimals que veu l'LLM."""
    return frozenset((place(c), round(c["after"], 4)) for c in changes if round(c["after"], 4) != round(c["before"], 4))


def combine(proposed: Changes, fixed: Changes, excluded: Changes) -> Changes:
    """El conjunt que s'avaluaria: sense els pesos fets a mà o descartats, i amb els fets a mà."""
    skip = {place(c) for c in [*fixed, *excluded]}
    return [*(c for c in proposed if place(c) not in skip), *fixed]


def check_new(changes: Changes, tried: list[Changes]) -> None:
    key = patch_key(changes)
    if not key:
        raise Problem("La proposta no canvia cap pes.", 422)
    if key in map(patch_key, tried):
        raise Problem("Aquests canvis ja s'han provat.", 422)


def listed(changes: Changes) -> str:
    more = f" i {len(changes) - LISTED} més" if len(changes) > LISTED else ""
    return ", ".join(f"{c['param']}{c['index']} = {num(c['after'])}" for c in changes[:LISTED]) + more


def measured(changes: Changes, val: dict[str, Any]) -> dict[str, Any]:
    """El que el registre de propostes guarda d'una millora avaluada. Sempre en el mateix ordre, per no repetir-ne cap."""
    return {"changes": [{k: c[k] for k in ("param", "index", "before", "after", "author")} for c in sorted(changes, key=place)],
            **{k: val[k] for k in ("correct", "total", "loss")}}


def brief(w: Workspace, base: str, goal: str, best: dict[str, Any] | None = None, last: dict[str, Any] | None = None,
          excluded: Changes = (), history: list[dict[str, Any]] = (), error: str = "",
          judge: Callable[[dict[str, Any]], str] | None = None) -> str:
    """El text que rep l'LLM. `best` i `last` són avaluacions: {"changes", "val"}. `judge` en diu els criteris."""
    ref = w.version(base)["evaluation"]["val"]
    parts = [w.adapter.llm_context(w.state(base), ref)]

    def show(title: str, e: dict[str, Any]) -> None:
        lines = [f"{c['param']}{c['index']}: {num(c['before'])} -> {num(c['after'])}"
                 + (" (fet a mà)" if c["author"] == "manual" else "") for c in e["changes"]]
        parts.append("\n".join([title, *lines, w.adapter.llm_effect(ref, e["val"]),
                                *([f"Criteris: {judge(e)}."] if judge else [])]))

    if best:
        show("Millora avaluada de la qual has de partir, sobre els pesos de dalt:", best)
        if any(c["author"] == "manual" for c in best["changes"]):
            parts.append("Els canvis fets a mà es mantenen tal com són. No proposis cap altre valor per a aquests pesos.")
    if last:
        show("Últim intent, que no ha millorat el resultat:", last)
    if excluded:
        parts.append("L'usuari ha descartat canvis en aquests pesos. No els toquis: "
                     + ", ".join(f"{c['param']}{c['index']}" for c in excluded))
    if history:
        parts.append("\n".join(["Resultat de les rondes anteriors:",
                                *(f"- {w.adapter.llm_line(ref, e['val'])}" + (f"; {judge(e)}" if judge else "")
                                  + f"; canvis: {listed(e['changes'])}" for e in history[-HISTORY:])]))
    if error:
        parts.append(f"La teva última resposta no era vàlida: {error}")
    parts.append(f"Objectiu de l'usuari: {goal}")
    return "\n\n".join(parts)


class Late(Exception):
    """S'ha acabat el temps mentre es treballava en una ronda."""


class Run:
    """Itera sense intervenció fins a la fita o fins que salta un límit. Aquesta proposa millores; `ArchRun`, arquitectures."""

    mode = "weights"

    def __init__(self, w: Workspace, llm: LLM, spec: dict[str, Any], keep: Callable[[dict[str, Any], str | None], str],
                 record: Callable[..., dict[str, Any]]):
        self.id, self.w, self.llm, self.spec = uuid.uuid4().hex, w, llm, spec
        self.keep, self.record = keep, record
        known = {m["id"]: m for m in self.metrics()}
        ids = [c["metric"] for c in spec["criteria"]]
        if any(i not in known for i in ids):
            raise Problem("Aquest model no té aquesta mètrica.", 422)
        if len(set(ids)) < len(ids):
            raise Problem("Cada mètrica només pot sortir una vegada.", 422)
        self.criteria = [{**known[c["metric"]], "target": c["target"]} for c in spec["criteria"]]
        for c in self.criteria:
            if not c["min"] <= c["target"] <= c["max"] or (c["integer"] and c["target"] % 1):
                raise Problem(f"El valor de «{c['label']}» ha de ser {'un enter ' if c['integer'] else ''}entre {c['min']} i {c['max']}.", 422)
        limits, price = spec["limits"], spec["price"]
        if limits["rounds"] is None and limits["seconds"] is None and limits["usd"] is None:
            raise Problem("Posa com a mínim un límit de rondes, de temps o de cost.", 422)
        spec["aim"] = "; ".join(self.aim(c) for c in self.criteria)
        self.ref: dict[str, Any]
        self.best: dict[str, Any]
        self.setup()
        self.last: dict[str, Any] | None = None
        self.error = ""
        self.evals: list[dict[str, Any]] = []
        self.rounds: list[dict[str, Any]] = []
        self.marks: dict[int, tuple[str, int]] = {}  # On és cada resultat de `evals`.
        self.best_n: int | None = None
        self.best_id: str | None = None
        self.risk = 0.0  # Cost màxim de les respostes interrompudes, que l'API no informa.
        self.warning = ""
        self.tokens = {"input": 0, "output": 0}
        self.status, self.reason, self.message = "running", None, ""
        self.start = self.end = time.monotonic()
        self.lock, self.halt = threading.Lock(), threading.Event()
        if self.done(self.best):
            raise Problem("El punt de partida ja compleix tots els criteris. Fes-los més exigents o afegeix-ne algun.", 422)
        if limits["usd"] is not None and not price:
            raise Problem("Per limitar el cost calen els preus del model.", 422)
        self.first = self.request()
        if not self.first:
            raise Problem("El límit de cost no arriba ni per a una ronda. Apuja'l o tria un model més barat.", 422)

    # El que canvia segons què es proposa.

    def metrics(self) -> list[dict[str, Any]]:
        return self.w.adapter.metrics()

    def setup(self) -> None:
        """Defineix `ref`, amb què es compara, i `best`, el punt de partida."""
        s = self.spec
        # Es torna a mesurar: les versions desades fa temps poden no tenir totes les mètriques.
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
        """Valida la proposta i la mesura. El resultat porta sempre `val`."""
        state = self.w.state(self.spec["base"])
        proposed = [{**c, "author": "llm", "proposed": None} for c in check_changes(state, out["changes"])]
        changes = combine(proposed, self.fixed, self.spec["excluded"])
        if len(changes) == len(self.fixed):
            raise Problem("Tots els canvis eren en pesos fets a mà o descartats.")
        check_new(changes, self.tried)
        self.tried.append(changes)
        return {"changes": changes, "val": drain(self.w.adapter.evaluate(apply(state, changes), "val"))}

    def store(self, e: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Guarda el resultat. Retorna l'identificador i els camps que veurà la interfície."""
        key = self.keep(e, self.best_id)
        return key, {"changes": e["changes"], "val": e["val"], "evaluation": key}

    def result(self, e: dict[str, Any]) -> dict[str, Any]:
        """La mesura d'aquesta ronda per al registre."""
        return measured(e["changes"], e["val"])

    def measure(self, metric: str, e: dict[str, Any]) -> float:
        return self.w.adapter.score(metric, self.ref["val"], e["val"])

    def choose(self, e: dict[str, Any]) -> dict[str, Any]:
        """La millor després d'una ronda nova. Pot ser aquesta, la que ja ho era o una d'anterior."""
        return e if self.rank(e) > self.rank(self.best) else self.best

    # El que és comú.

    def remaining(self) -> float | None:
        most = self.spec["limits"]["seconds"]
        return None if most is None else most - (time.monotonic() - self.start)

    @staticmethod
    def aim(c: dict[str, Any]) -> str:
        return f"{c['label']} {'≥' if c['better'] == 'max' else '≤'} {c['target']:g} {c['unit']}".rstrip()

    def scores(self, e: dict[str, Any]) -> list[dict[str, Any]]:
        """El valor de cada criteri i si es compleix, en l'ordre en què s'han definit."""
        out = []
        for c in self.criteria:
            v = self.measure(c["id"], e)
            out.append({"id": c["id"], "value": v, "ok": v >= c["target"] if c["better"] == "max" else v <= c["target"]})
        return out

    def done(self, e: dict[str, Any]) -> bool:
        return all(s["ok"] for s in self.scores(e))

    def rank(self, e: dict[str, Any]) -> tuple[float, ...]:
        """Primer, quantes condicions compleix; si empaten, la mètrica principal."""
        main, *rest = self.scores(e)
        return sum(s["ok"] for s in rest), main["value"] if self.criteria[0]["better"] == "max" else -main["value"]

    def judge(self, e: dict[str, Any]) -> str:
        return "; ".join(f"{c['label']}: {s['value']:.4g} {c['unit']}".rstrip() + (" (es compleix)" if s["ok"] else " (no es compleix)")
                         for c, s in zip(self.criteria, self.scores(e)))

    @property
    def cost(self) -> float | None:
        p = self.spec["price"]
        if not p or (self.rounds and not any(self.tokens.values())):
            return None
        return (self.tokens["input"] * p["input"] + self.tokens["output"] * p["output"]) / 1e6

    def request(self) -> tuple[str, dict[str, Any]] | None:
        """La petició següent, o None si la pitjor ronda possible superaria el límit de cost."""
        s = self.spec
        main, *rest = [self.aim(c) for c in self.criteria]
        goal = f"arribar a {main}" + (f", complint també: {'; '.join(rest)}" if rest else "") + ". No depenguis de cap punt concret."
        goal += f" Ara, el millor punt té {self.judge(self.best)}."
        if s["goal"]:
            goal += f" Indicació: {s['goal']}"
        text, task = self.compose(goal), self.task()
        cap = s["max_tokens"] or (MAX_TOKENS if s["provider"]["kind"] == "claude" else None)
        body = self.llm.body(s["provider"], s["model"], text, cap, s["effort"], task=task)
        usd, price = s["limits"]["usd"], s["price"]
        if usd is None:
            return text, body
        # Compta 2 caràcters per token, a l'alça, perquè les xifres en gasten molts.
        left = usd - (self.cost or 0) - self.risk - len(str(body)) / 2 * price["input"] / 1e6
        room = int(left * 1e6 / price["output"]) if price["output"] else (cap or MAX_TOKENS) if left > 0 else 0
        if room < min(MIN_TOKENS, cap or MIN_TOKENS):
            return None
        return text, self.llm.body(s["provider"], s["model"], text, min(cap, room) if cap else None, s["effort"], task=task)

    def finish(self, reason: str, message: str) -> None:
        with self.lock:
            if self.status == "running":
                self.status, self.reason, self.message, self.end = "done", reason, message, time.monotonic()
                self.warning = ""
                self.halt.set()

    def stop(self) -> None:
        self.finish("stopped", "Aturat a mà.")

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
                self.finish("error", e.message)
            except Exception as e:
                self.finish("error", f"Error inesperat: {type(e).__name__}.")

        self.start = time.monotonic()
        threading.Thread(target=work, name=f"iteració-{self.id}", daemon=True).start()

    def loop(self) -> None:
        s, limits = self.spec, self.spec["limits"]
        stalled = invalid = errors = 0
        nxt = self.first
        while self.status == "running":
            left = self.remaining()
            if limits["rounds"] is not None and len(self.rounds) >= limits["rounds"]:
                return self.finish("rounds", f"S'ha arribat al màxim de rondes ({limits['rounds']}).")
            if left is not None and left <= 0:
                return self.finish("time", "S'ha acabat el temps.")
            if limits["stalled"] is not None and stalled >= limits["stalled"]:
                return self.finish("stalled", f"Rondes seguides sense millorar: {stalled}.")
            if limits["invalid"] is not None and invalid >= limits["invalid"]:
                return self.finish("invalid", f"Propostes no vàlides seguides: {invalid}.")
            if limits["usd"] is not None and self.rounds and self.cost is None:
                return self.finish("cost", "El proveïdor no informa dels tokens i no es pot controlar el cost.")
            nxt = nxt or self.request()
            if not nxt:
                return self.finish("cost", "Una altra ronda podria superar el límit de cost.")
            (text, body), nxt = nxt, None
            waits = [x for x in (limits["wait"], left) if x is not None]
            try:
                reply = self.llm.ask(s["provider"], body, min(waits, default=None), self.check)
            except Failure as x:
                if left is not None and time.monotonic() - self.start >= limits["seconds"]:
                    return self.finish("time", "S'ha acabat el temps mentre l'LLM responia.")
                errors += 1
                if not x.retry or (limits["errors"] is not None and errors >= limits["errors"]):
                    raise
                cap = body.get("max_tokens") or body.get("max_completion_tokens")
                if x.charged and s["price"] and cap:
                    self.risk += (len(str(body)) / 2 * s["price"]["input"] + cap * s["price"]["output"]) / 1e6
                pause = min(60, PAUSE * 2 ** min(errors - 1, 10))
                self.warning = f"{x.message.rstrip('.')}. Errors seguits: {errors}. Es torna a provar d'aquí a {pause:g} s."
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
                self.record(s, text, reply.text, summary, "S'ha acabat el temps.")
                return self.finish("time", "S'ha acabat el temps mentre es mesurava l'última proposta.")
            except Problem as x:
                entry["error"] = self.error = x.message
                invalid, stalled = invalid + 1, stalled + 1
            entry["proposal"] = self.record(s, text, reply.text, summary, entry["error"], [self.result(e)] if e else [])
            if e:
                key, shown = self.store(e)
                entry.update(shown, scores=self.scores(e))
                self.error, invalid = "", 0
                self.evals.append(e)
                self.marks[id(e)] = key, entry["n"]
                best = self.choose(e)
                self.last = None if best is e else e
                stalled = stalled + 1 if best is self.best else 0
                self.best = best
                self.best_id, self.best_n = self.marks.get(id(best), (None, None))
            self.rounds.append(entry)
            if e and self.done(e):
                return self.finish("target", f"La ronda {entry['n']} compleix tots els criteris a validació.")

    def view(self, since: int = 0) -> dict[str, Any]:
        s = self.spec
        end = time.monotonic() if self.status == "running" else self.end
        return {"id": self.id, "mode": self.mode, "base": s["base"], "status": self.status, "reason": self.reason, "message": self.message,
                "warning": self.warning, "criteria": [{**c, **v} for c, v in zip(self.criteria, self.scores(self.best))], "limits": s["limits"], "model": s["model"],
                "provider": s["provider"]["label"], "chain": s["chain"], "total": len(self.rounds), "best": self.best_n,
                "tokens": dict(self.tokens), "cost": self.cost,
                "elapsed": round(end - self.start, 1), "rounds": self.rounds[since:]}
