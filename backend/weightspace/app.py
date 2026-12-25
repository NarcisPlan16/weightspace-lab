from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from .adapters import train_example
from .jobs import Job, Jobs
from .llm import LLM, MAX_CHANGES, MAX_PARAMS, is_local, load_providers
from .rounds import Run, brief
from .store import ORIGINAL, Problem, Workspace, apply, check_changes

ROOT = Path(__file__).resolve().parents[2]
WINDOW = 32


class Change(BaseModel):
    param: str
    index: list[int]
    after: float
    author: Literal["llm", "manual"]
    proposed: float | None = None
    reason: str = Field("", max_length=300)


class EvaluateIn(BaseModel):
    base: str
    changes: list[Change] = Field(max_length=MAX_PARAMS)


class SaveIn(BaseModel):
    evaluation: str
    name: str = Field("", max_length=80)
    proposals: list[str] = Field(default_factory=list, max_length=200)


class Price(BaseModel):
    input: float = Field(ge=0, le=10000)
    output: float = Field(ge=0, le=10000)


class Limits(BaseModel):
    """Cada control d'aturada. None vol dir sense límit."""
    rounds: int | None = Field(10, ge=1, le=1_000_000)
    seconds: float | None = Field(None, gt=0, le=86400)
    usd: float | None = Field(None, gt=0, le=1000)
    stalled: int | None = Field(None, ge=1, le=1_000_000)
    invalid: int | None = Field(2, ge=1, le=1_000_000)
    errors: int | None = Field(1, ge=1, le=1_000_000)
    wait: float | None = Field(300, gt=0, le=86400)


class Criterion(BaseModel):
    metric: str
    target: float = Field(allow_inf_nan=False)


class AutoIn(BaseModel):
    criteria: list[Criterion] = Field(min_length=1, max_length=20)  # El primer és el principal.
    limits: Limits
    price: Price | None = None
    chain: list[str] = Field(default_factory=list, max_length=200)


class PreviewIn(BaseModel):
    provider: str
    model: str = Field(min_length=1, max_length=200)
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    max_tokens: int | None = Field(None, ge=1, le=10_000_000)
    max_changes: int = Field(MAX_CHANGES, ge=1, le=MAX_PARAMS)
    base: str
    goal: str = Field("", max_length=2000)
    evaluation: str | None = None
    excluded: list[Change] = Field(default_factory=list, max_length=MAX_PARAMS)
    history: list[str] = Field(default_factory=list, max_length=50)
    auto: AutoIn | None = None


class Recent(OrderedDict):
    def put(self, value: Any, keep: int = 100) -> str:
        key = uuid.uuid4().hex
        self[key] = value
        while len(self) > keep:
            self.popitem(last=False)
        return key


def create_app(data: Path | None = None, llm: LLM | None = None) -> FastAPI:
    data = data or Path(os.environ.get("WEIGHTSPACE_DATA", ROOT / "data"))
    models = data / "models"
    llm = llm or LLM(load_providers(ROOT / "llm.json"), secrets=ROOT / ".secrets")
    app = FastAPI(title="WeightSpace Lab")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
    jobs, spaces = Jobs(), {}
    runs: dict[str, Run] = {}
    starting = threading.Lock()
    evaluations, previews = Recent(), Recent()
    proposals = data / "proposals"

    @app.exception_handler(Problem)
    async def problem(_: Request, e: Problem):
        return JSONResponse({"error": e.message}, e.status)

    def space(name: str) -> Workspace:
        if name not in spaces:
            path = {p.stem: p for p in models.glob("*.pt")}.get(name)
            if not path:
                raise Problem(f"No s'ha trobat el model «{name}».", 404)
            try:
                spaces[name] = Workspace(path, data / "versions")
            except Problem:
                raise
            except Exception:
                raise Problem(f"No s'ha pogut llegir «{path.name}». Ha de ser un MLP 2D de WeightSpace Lab.", 422)
        return spaces[name]

    @app.get("/api/models")
    def list_models():
        return sorted(p.stem for p in models.glob("*.pt"))

    @app.post("/api/models/example")
    def make_example():
        path = models / "mlp-2d.pt"
        if not path.exists():
            train_example(path)
        return {"name": path.stem}

    @app.get("/api/models/{name}")
    def model(name: str):
        w = space(name)
        return {"name": name, "sha256": w.sha, "structure": w.adapter.structure(),
                "points": w.adapter.points(), "bounds": w.adapter.bounds,
                "metrics": w.adapter.metrics(), "versions": list(w.versions.values())}

    @app.get("/api/models/{name}/versions/{vid}/params/{param}")
    def param(name: str, vid: str, param: str, row: int = 0, col: int = 0):
        state = space(name).state(vid)
        if param not in state:
            raise Problem(f"No existeix cap paràmetre «{param}».", 404)
        t = state[param]
        if t.dim() == 1:
            t = t.unsqueeze(1)
        row, col = max(0, min(row, t.shape[0] - 1)), max(0, min(col, t.shape[1] - 1))
        return {"shape": list(t.shape), "row": row, "col": col, "window": WINDOW,
                "max": float(t.abs().max()), "values": t[row:row + WINDOW, col:col + WINDOW].tolist()}

    @app.get("/api/models/{name}/versions/{vid}/export")
    def export(name: str, vid: str):
        w = space(name)
        w.version(vid)
        fd, tmp = tempfile.mkstemp(suffix=".pt")
        os.close(fd)
        w.export(vid, Path(tmp))
        return FileResponse(tmp, filename=f"{name}-{vid}.pt", background=BackgroundTask(os.unlink, tmp))

    @app.post("/api/models/{name}/evaluate")
    def evaluate(name: str, body: EvaluateIn):
        w = space(name)
        base = w.state(body.base)
        changes = check_changes(base, [c.model_dump() for c in body.changes])
        if not changes:
            raise Problem("Marca com a mínim un canvi per avaluar-lo.")

        def work(job: Job):
            steps = w.adapter.evaluate(apply(base, changes), "val")
            while True:
                try:
                    job.tick(next(steps))
                except StopIteration as end:
                    result = end.value
                    break
            eid = evaluations.put({"model": name, "base": body.base, "changes": changes, "val": result})
            return {"evaluation": eid, "val": result}

        return jobs.start(work).view()

    @app.post("/api/models/{name}/versions")
    def save(name: str, body: SaveIn):
        e = evaluations.get(body.evaluation)
        if not e or e["model"] != name:
            raise Problem("Aquesta avaluació ja no és a la memòria. Torna a avaluar el pegat per desar-lo.", 409)
        files = [proposals / f"{p}.json" for p in body.proposals if re.fullmatch(r"[0-9a-f]{32}", p)]
        used = [json.loads(f.read_text("utf-8")) for f in files if f.exists()]
        used = [p for p in used if p["model_name"] == name]
        v = space(name).save(e["base"], e["changes"], body.name, e["val"], used)
        del evaluations[body.evaluation]
        return v

    @app.get("/api/llm")
    def providers():
        return [llm.status(p) for p in llm.providers.values()]

    @app.post("/api/models/{name}/preview")
    def preview(name: str, body: PreviewIn):
        w, p = space(name), llm.get(body.provider)
        if w.adapter.structure()["params"] > MAX_PARAMS:
            raise Problem(f"El model té massa pesos per enviar-los tots (màxim {MAX_PARAMS}).", 422)
        goal = body.goal.strip()
        if not goal and not body.auto:
            raise Problem("Escriu què vols que intenti l'LLM.", 422)

        def evaluation(eid: str) -> dict[str, Any] | None:
            e = evaluations.get(eid)
            return e if e and e["model"] == name and e["base"] == body.base else None

        start = evaluation(body.evaluation) if body.evaluation else None
        if body.evaluation and not start:
            raise Problem("Aquesta avaluació ja no és a la memòria. Torna a avaluar el pegat i demana la ronda.", 409)
        excluded = check_changes(w.state(body.base), [c.model_dump() for c in body.excluded])
        common = {"name": name, "base": body.base, "provider": p, "model": body.model, "effort": body.effort, "goal": goal,
                  "max_tokens": body.max_tokens, "max_changes": body.max_changes}
        view = {"local": is_local(p["base_url"]), "url": p["base_url"]}
        if body.auto:
            idle(name)
            spec = {**common, **body.auto.model_dump(), "start": start, "excluded": excluded}

            def keep(e: dict[str, Any], best: str | None) -> str:
                # Una execució llarga no ha de fer caducar l'avaluació del millor pegat.
                if best in evaluations:
                    evaluations.move_to_end(best)
                return evaluations.put({"model": name, "base": body.base, **e})

            run = Run(w, llm, spec, keep, record)
            return {**view, "id": previews.put({"run": run}), "request": run.first[1]}
        history = [e for h in body.history if (e := evaluation(h))]
        text = brief(w, body.base, goal, start, None, excluded, history)
        request = llm.body(p, body.model, text, body.max_tokens, body.effort, body.max_changes)
        return {**view, "id": previews.put({**common, "body": request, "text": text}), "request": request}

    def idle(name: str) -> None:
        if name in runs and runs[name].status == "running":
            raise Problem("Ja hi ha una iteració automàtica en marxa amb aquest model. Atura-la abans.", 409)

    def record(spec: dict[str, Any], text: str, summary: str) -> dict[str, Any]:
        """Desa què s'ha enviat i a qui, perquè la versió ho pugui citar."""
        fita = f"Criteris automàtics: {spec['aim']}. " if "aim" in spec else ""
        r = {"model_name": spec["name"], "provider": spec["provider"]["label"], "model": spec["model"],
             "effort": spec["effort"], "url": spec["provider"]["base_url"], "goal": (fita + spec["goal"]).strip(), "summary": summary,
             "sent": text, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        rid = uuid.uuid4().hex
        proposals.mkdir(parents=True, exist_ok=True)
        (proposals / f"{rid}.json").write_text(json.dumps(r, ensure_ascii=False), "utf-8")
        return {**r, "id": rid}

    def take(pid: str, auto: bool) -> dict[str, Any]:
        if pid not in previews or ("run" in previews[pid]) != auto:
            raise Problem("Aquesta petició ja s'ha enviat o ha caducat. Torna-la a preparar.", 409)
        return previews.pop(pid)

    @app.post("/api/previews/{pid}/send")
    def send(pid: str):
        pre = take(pid, auto=False)
        state = space(pre["name"]).state(pre["base"])

        def work(job: Job):
            out = llm.ask(pre["provider"], pre["body"], check=lambda: job.tick(job.progress)).proposal(pre["max_changes"])
            job.tick(0.9)
            try:
                changes = check_changes(state, out["changes"])
            except Problem as e:
                raise Problem(f"Proposta no vàlida. {e.message} No s'ha afegit res al pegat.")
            return {**record(pre, pre["text"], out["summary"]), "changes": changes}

        return jobs.start(work).view()

    @app.post("/api/previews/{pid}/start")
    def start_run(pid: str):
        run = take(pid, auto=True)["run"]
        name = run.spec["name"]
        with starting:
            idle(name)
            runs[name] = run
            run.launch()
        return run.view()

    @app.get("/api/models/{name}/run")
    def last_run(name: str):
        return runs[name].view() if name in runs else None

    def find(rid: str) -> Run:
        for run in runs.values():
            if run.id == rid:
                return run
        raise Problem("Aquesta iteració ja no existeix. Potser s'ha reiniciat el backend.", 404)

    @app.get("/api/runs/{rid}")
    def view_run(rid: str, since: int = 0):
        return find(rid).view(max(0, since))

    @app.post("/api/runs/{rid}/stop")
    def stop_run(rid: str):
        run = find(rid)
        run.stop()
        return run.view(len(run.rounds))

    @app.get("/api/jobs/{jid}")
    def job(jid: str):
        return jobs.get(jid).view()

    @app.post("/api/jobs/{jid}/cancel")
    def cancel(jid: str):
        return jobs.cancel(jid).view()

    dist = ROOT / "frontend" / "dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True))
    return app


__all__ = ["create_app", "ORIGINAL"]
