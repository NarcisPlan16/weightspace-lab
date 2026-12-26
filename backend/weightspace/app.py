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

from . import __version__
from .adapters import Inspectable, Trainable, train_example
from .arch_rounds import ArchRun, accept, arch_brief, arch_measured
from .architecture import CEILING, Size, check, params, signature
from .compact import compact, estimate_tokens
from .edits import MAX_LIST, MAX_STATEMENTS
from .i18n import Localize, speak, tr
from .i18n import lang as current
from .jobs import Job, Jobs
from .llm import (CONTEXT, LLM, MAX_CHANGES, MAX_PARAMS, architecture_task, check_fits, clean, is_local, load_providers,
                  tools_task, weights_task)
from .maps import differences, summarise
from .rounds import Run, admit, brief, figures, key_of, manual, measured, read_edits, tools_for
from .session import converse
from .store import ORIGINAL, Problem, Workspace, check_changes, check_ops, drain, resolve, save_model
from .training import Recipe

ROOT = Path(__file__).resolve().parents[2]
WINDOW = 32
FREE = Size(layers=None, units=None, params=CEILING)
MAX_REPLY = 200_000  # Characters of the literal reply that are kept.


class Change(BaseModel):
    param: str
    index: list[int]
    after: float
    author: Literal["llm", "manual"]
    proposed: float | None = None
    reason: str = Field("", max_length=300)


class Op(BaseModel):
    """A change by blocks. `edits.check_op` checks the ranges and the value against the model."""
    param: str
    rows: list[int]
    cols: list[int] | None = None
    op: Literal["set", "mul", "add"]
    value: float | list[float] = Field(union_mode="left_to_right")
    author: Literal["llm", "manual"]
    reason: str = Field("", max_length=300)


class Patch(BaseModel):
    base: str
    changes: list[Change] = Field(max_length=MAX_PARAMS)
    ops: list[Op] = Field(default_factory=list, max_length=MAX_STATEMENTS)
    excluded: list[Change] = Field(default_factory=list, max_length=MAX_PARAMS)  # Discarded: no operation touches them.


class EvaluateIn(Patch):
    proposal: str | None = None


class DiffIn(Patch):
    against: str


class SaveIn(BaseModel):
    evaluation: str
    name: str = Field("", max_length=80)
    proposals: list[str] = Field(default_factory=list, max_length=200)


class Price(BaseModel):
    input: float = Field(ge=0, le=10000)
    output: float = Field(ge=0, le=10000)


class Limits(BaseModel):
    """Each stop control. None means no limit."""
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
    criteria: list[Criterion] = Field(min_length=1, max_length=20)  # The first one is the main one.
    limits: Limits
    price: Price | None = None
    chain: list[str] = Field(default_factory=list, max_length=200)


RawLayers = list[dict[str, Any]]


class TrainIn(BaseModel):
    layers: RawLayers = Field(max_length=1000)
    size: Size = Field(default_factory=Size)
    recipe: Recipe = Field(default_factory=Recipe)
    reference: str | None = None
    proposal: str | None = None


class BaseArch(BaseModel):
    label: str = Field(max_length=80)
    layers: RawLayers = Field(max_length=1000)


class ArchIn(BaseModel):
    objective: Literal["improve", "new"]
    base: BaseArch | None = None
    size: Size = Field(default_factory=Size)
    recipe: Recipe = Field(default_factory=Recipe)
    max_edits: int | None = Field(2, ge=1, le=1000)
    reference: str
    start: str | None = None
    history: list[str] = Field(default_factory=list, max_length=50)
    tried: list[RawLayers] = Field(default_factory=list, max_length=500)


class ArchSaveIn(BaseModel):
    trained: str
    reference: str
    version: str
    name: str = Field(max_length=200)
    objective: Literal["improve", "new"] = "improve"
    base: BaseArch | None = None
    proposals: list[str] = Field(default_factory=list, max_length=200)


class ToolsIn(BaseModel):
    """The budget of a round in which the LLM can query and try. Above `threshold` tokens the weights are not all sent."""
    queries: int = Field(20, ge=0, le=100)
    trials: int = Field(5, ge=0, le=50)
    threshold: int = Field(50_000, ge=1, le=100_000_000)


class PreviewIn(BaseModel):
    mode: Literal["weights", "architecture"] = "weights"
    arch: ArchIn | None = None
    provider: str
    model: str = Field(min_length=1, max_length=200)
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    max_tokens: int | None = Field(None, ge=1, le=10_000_000)
    max_changes: int = Field(MAX_CHANGES, ge=1, le=MAX_STATEMENTS)
    context: int = Field(CONTEXT, ge=1, le=100_000_000)  # The model's, in tokens.
    tools: ToolsIn | None = None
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
    app = FastAPI(title="WeightSpace Lab", version=__version__)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
    app.add_middleware(Localize)
    jobs, spaces = Jobs(), {}
    runs: dict[str, Run] = {}
    starting, saving, recording = threading.Lock(), threading.Lock(), threading.Lock()
    evaluations, previews, nets = Recent(), Recent(), Recent()
    LOST = ("This training is no longer in the backend's memory. Train the architecture again.",
            "Aquest entrenament ja no és a la memòria del backend. Torna a entrenar l'arquitectura.")
    proposals = data / "proposals"

    @app.exception_handler(Problem)
    async def problem(_: Request, e: Problem):
        return JSONResponse({"error": e.message}, e.status)

    def space(name: str) -> Workspace:
        if name not in spaces:
            path = {p.stem: p for p in models.glob("*.pt")}.get(name)
            if not path:
                raise Problem(f"Model “{name}” was not found.", f"No s'ha trobat el model «{name}».", 404)
            try:
                spaces[name] = Workspace(path, data / "versions")
            except Problem:
                raise
            except Exception:
                raise Problem(f"“{path.name}” could not be read. It must be a model saved by WeightSpace Lab.",
                              f"No s'ha pogut llegir «{path.name}». Ha de ser un model desat per WeightSpace Lab.", 422)
        return spaces[name]

    def trainable(w: Workspace) -> Trainable:
        if not isinstance(w.adapter, Trainable):
            raise Problem("This family of models does not support architecture proposals.",
                          "Aquesta família de models no admet propostes d'arquitectura.", 422)
        return w.adapter

    @app.get("/api/version")
    def version():
        return {"version": __version__}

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
        a = w.adapter
        arch = a if isinstance(a, Trainable) else None
        return {"name": name, "sha256": w.sha, "family": a.family, "trainable": arch is not None, "structure": a.structure(),
                "layers": arch.layers if arch else [], "origin": a.origin,
                "arch_metrics": arch.arch_metrics() if arch else [], **a.view(),
                "weight_tokens": estimate_tokens("\n".join(compact(k, t) for k, t in a.state.items())),
                "metrics": a.metrics(), "versions": [shown(v) for v in w.versions.values()]}

    def shown(v: dict[str, Any]) -> dict[str, Any]:
        # The original is not a saved file: its name follows the language.
        return v if v["id"] != ORIGINAL else {**v, "name": "Original"}

    @app.get("/api/models/{name}/versions/{vid}/params/{param}")
    def param(name: str, vid: str, param: str, row: int = 0, col: int = 0):
        state = space(name).state(vid)
        if param not in state:
            raise Problem(f"There is no parameter “{param}”.", f"No existeix cap paràmetre «{param}».", 404)
        t = state[param]
        if t.dim() == 1:
            t = t.unsqueeze(1)
        row, col = max(0, min(row, t.shape[0] - 1)), max(0, min(col, t.shape[1] - 1))
        return {"shape": list(t.shape), "row": row, "col": col, "window": WINDOW,
                "max": float(t.abs().max()), "values": t[row:row + WINDOW, col:col + WINDOW].tolist()}

    @app.get("/api/models/{name}/versions/{vid}/params/{param}/map")
    def param_map(name: str, vid: str, param: str, rows: int = 32, cols: int = 32):
        state = space(name).state(vid)
        if param not in state:
            raise Problem(f"There is no parameter “{param}”.", f"No existeix cap paràmetre «{param}».", 404)
        if not (1 <= rows <= 64 and 1 <= cols <= 64):
            raise Problem("A map has between 1 and 64 rows and columns.", "Un mapa té entre 1 i 64 files i columnes.", 422)
        return summarise(state[param], rows, cols)

    @app.get("/api/models/{name}/versions/{vid}/export")
    def export(name: str, vid: str, lang: Literal["en", "ca"] | None = None):
        w = space(name)
        w.version(vid)
        fd, tmp = tempfile.mkstemp(suffix=".pt")
        os.close(fd)
        # A download link cannot set headers, so the language of the note comes in the address.
        with speak(lang or current()):
            w.export(vid, Path(tmp))
        return FileResponse(tmp, filename=f"{name}-{vid}.pt", background=BackgroundTask(os.unlink, tmp))

    def patched(w: Workspace, body: Patch):
        """The base, the validated operations, changes and discarded weights, and the resulting weights."""
        base = w.state(body.base)
        ops = check_ops(base, [o.model_dump() for o in body.ops])
        changes, excluded = (check_changes(base, [c.model_dump() for c in x]) for x in (body.changes, body.excluded))
        return base, ops, changes, excluded, resolve(base, ops, changes, excluded)

    @app.post("/api/models/{name}/diff")
    def diff(name: str, body: DiffIn):
        w = space(name)
        state, against = patched(w, body)[-1], w.state(body.against)
        found = {k: differences(against[k], v) for k, v in state.items() if v.dim() in (1, 2)}
        return {"params": {k: v for k, v in found.items() if v["count"]}}

    @app.post("/api/models/{name}/evaluate")
    def evaluate(name: str, body: EvaluateIn):
        w = space(name)
        _, ops, changes, excluded, state = patched(w, body)
        halves = isinstance(w.adapter, Inspectable)
        if not changes and not ops:
            raise Problem("Select at least one change to evaluate it.", "Marca com a mínim un canvi per avaluar-lo.")

        def work(job: Job):
            steps = w.adapter.evaluate(state, "val")
            while True:
                try:
                    job.tick(next(steps))
                except StopIteration as end:
                    result = end.value
                    break
            add_result(body.proposal, name, measured(changes, w.adapter.brief(result), ops))
            eid = evaluations.put({"model": name, "base": body.base, "changes": changes, "ops": ops, "excluded": excluded,
                                   "val": result})
            return {"evaluation": eid, "val": result,
                    **({"parts": figures({p: drain(w.adapter.evaluate(state, "val", part=p)) for p in ("explore", "confirm")})}
                       if halves else {})}

        return jobs.start(work).view()

    @app.post("/api/models/{name}/versions")
    def save(name: str, body: SaveIn):
        e = evaluations.get(body.evaluation)
        if not e or e["model"] != name:
            raise Problem("This evaluation is no longer in memory. Evaluate the patch again to save it.",
                          "Aquesta avaluació ja no és a la memòria. Torna a avaluar la millora per desar-la.", 409)
        v = space(name).save(e["base"], e["changes"], body.name, e["val"], cited(name, body.proposals),
                             e.get("ops", []), e.get("excluded", []))
        del evaluations[body.evaluation]
        return v

    def proposal_file(pid: str) -> Path | None:
        f = proposals / f"{pid}.json"
        return f if re.fullmatch(r"[0-9a-f]{32}", pid) and f.exists() else None

    def cited(name: str, ids: list[str]) -> list[dict[str, Any]]:
        used = [json.loads(f.read_text("utf-8")) for p in ids if (f := proposal_file(p))]
        return [p for p in used if p["model_name"] == name]

    # Trained architectures: they live in memory until they are saved as a model.

    def net(tid: str, name: str, recipe: Recipe | None = None) -> dict[str, Any]:
        t = nets.get(tid)
        if not t or t["model"] != name:
            raise Problem(*LOST, 409)
        if recipe and t["recipe"] != recipe.model_dump():
            raise Problem("The reference was trained with another configuration. Train it again.",
                          "La referència es va entrenar amb una altra configuració. Torna-la a entrenar.", 409)
        nets.move_to_end(tid)
        return t

    def show_net(tid: str, ref: dict[str, Any] | None = None) -> dict[str, Any]:
        t = nets[tid]
        out = {k: t[k] for k in ("layers", "params", "runs", "low", "high", "median", "val", "recipe")}
        adapter = trainable(space(t["model"]))
        return {"id": tid, **out, "loss": t["val"]["loss"], "verdict": adapter.verdict(t, ref) if ref else None}

    @app.post("/api/models/{name}/train")
    def train(name: str, body: TrainIn):
        w = space(name)
        adapter = trainable(w)
        layers = check(body.layers, body.size)
        if body.reference:
            net(body.reference, name, body.recipe)
        recipe, sig = body.recipe.model_dump(), signature(layers)

        def work(job: Job):
            tid = next((k for k, t in list(nets.items()) if t["model"] == name and t["recipe"] == recipe
                        and signature(t["layers"]) == sig), None)
            if not tid:
                steps = adapter.train(layers, body.recipe)
                while True:
                    try:
                        job.tick(next(steps))
                    except StopIteration as end:
                        result = end.value
                        break
                tid = nets.put({"model": name, "recipe": recipe, **result, "layers": layers})
            add_result(body.proposal, name, arch_measured(nets[tid], adapter.brief(nets[tid]["val"]), recipe))
            return show_net(tid, net(body.reference, name) if body.reference else None)

        return jobs.start(work).view()

    @app.post("/api/models/{name}/architectures")
    def save_architecture(name: str, body: ArchSaveIn):
        w = space(name)
        adapter = trainable(w)
        t, ref = net(body.trained, name), net(body.reference, name)
        if t["recipe"] != ref["recipe"]:
            raise Problem("The proposal and the reference were trained with different configurations.",
                          "La proposta i la referència s'han entrenat amb configuracions diferents.", 409)
        def figures(result: dict[str, Any]) -> dict[str, Any]:
            kept = adapter.brief(result)  # A model's origin keeps them in the order of the result.
            return {**{k: kept[k] for k in result if k in kept}, **kept}

        side = lambda x: {**{k: x[k] for k in ("layers", "params", "runs", "low", "high", "median")},
                          "val": figures(x["val"]), "test": figures(adapter.test_of(x))}
        origin = {"model": name, "model_sha256": w.sha, "version": body.version, "version_name": w.version(body.version)["name"],
                  "objective": body.objective, "base": body.base.model_dump() if body.base else None, "recipe": t["recipe"],
                  **side(t), "reference": side(ref), "verdict": adapter.verdict(t, ref),
                  "proposals": cited(name, body.proposals), "app_version": __version__, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        note = tr(f"Architecture trained from scratch starting from “{name}”. The median seed of {len(t['runs'])} is shown.",
                  f"Arquitectura entrenada des de zero a partir de «{name}». Es mostra la llavor mediana de {len(t['runs'])}.")
        blob = adapter.with_network(t["layers"], t["state"], note, origin)
        with saving:
            made = save_model(models, data / "versions", body.name, blob)
            # A deleted model with the same name may still be in memory.
            spaces.pop(made, None)
            runs.pop(made, None)
            return {"name": made}

    @app.get("/api/llm")
    def providers():
        return [llm.status(p) for p in llm.providers.values()]

    @app.post("/api/models/{name}/preview")
    def preview(name: str, body: PreviewIn):
        w, p = space(name), llm.get(body.provider)
        if body.mode == "architecture":
            return preview_architecture(w, p, name, body)
        goal = body.goal.strip()
        if not goal and not body.auto:
            raise Problem("Write what you want the LLM to try.", "Escriu què vols que intenti l'LLM.", 422)

        def evaluation(eid: str) -> dict[str, Any] | None:
            e = evaluations.get(eid)
            return e if e and e["model"] == name and e["base"] == body.base else None

        start = evaluation(body.evaluation) if body.evaluation else None
        if body.evaluation and not start:
            raise Problem("This evaluation is no longer in memory. Evaluate the patch again and ask for the round.",
                          "Aquesta avaluació ja no és a la memòria. Torna a avaluar la millora i demana la ronda.", 409)
        excluded = check_changes(w.state(body.base), [c.model_dump() for c in body.excluded])
        tools = body.tools.model_dump() if body.tools else None
        common = {"mode": body.mode, "name": name, "base": body.base, "provider": p, "model": body.model, "effort": body.effort, "goal": goal,
                  "max_tokens": body.max_tokens, "max_changes": body.max_changes,
                  "context": body.context, "tools": tools}
        view = {"local": is_local(p["base_url"]), "url": p["base_url"]}
        history = [e for h in body.history if (e := evaluation(h))]
        if body.auto:
            idle(name)
            spec = {**common, **body.auto.model_dump(), "start": start, "excluded": excluded, "history": history}

            def keep(e: dict[str, Any], best: str | None) -> str:
                # A long run must not let the best round's evaluation expire.
                if best in evaluations:
                    evaluations.move_to_end(best)
                return evaluations.put({"model": name, "base": body.base, **e})

            run = Run(w, llm, spec, keep, record)
            return {**view, "id": previews.put({"run": run}), "request": run.first[1]}
        text = brief(w, body.base, goal, start, None, excluded, history, tools=tools)
        task = (tools_task(body.max_changes, tools_for(w, body.base, start, excluded).available(), tools["queries"], tools["trials"])
                if tools else weights_task(body.max_changes))
        check_fits(task, text, body.context)
        user = [{"role": "user", "content": text}] if tools else text
        request = llm.body(p, body.model, user, body.max_tokens, body.effort, task=task)
        base = w.state(body.base)
        pre = {**common, "body": request, "task": task, "text": text, "start": start, "excluded": excluded,
               "tried": [key_of(base, e) for e in ([start] if start else []) + history]}
        return {**view, "id": previews.put(pre), "request": request}

    def preview_architecture(w: Workspace, p: dict[str, Any], name: str, body: PreviewIn):
        trainable(w)
        a = body.arch
        if not a:
            raise Problem("The architecture data is missing.", "Falten les dades de l'arquitectura.", 422)
        w.version(body.base)
        if body.auto:
            idle(name)
        ref = net(a.reference, name, a.recipe)
        if a.base and signature(check(a.base.layers, a.size)) != signature(ref["layers"]):
            raise Problem("The trained reference is not the chosen base. Train it again.",
                          "La referència entrenada no és la base triada. Torna-la a entrenar.", 409)
        start = net(a.start, name, a.recipe) if a.start else None
        known = a.objective == "improve" or a.base is not None
        limit = a.max_edits if a.objective == "improve" else None
        task = architecture_task(a.size, limit)
        goal = body.goal.strip()
        past = [nets[h] for h in a.history if h in nets and nets[h]["model"] == name and nets[h]["recipe"] == ref["recipe"]]
        earlier = [check(x, FREE) for x in a.tried]
        view = {"local": is_local(p["base_url"]), "url": p["base_url"]}
        if body.auto:
            def keep(t: dict[str, Any], best: str | None) -> dict[str, Any]:
                for k in (a.reference, best):
                    if k in nets:
                        nets.move_to_end(k)
                return show_net(nets.put({**t, "model": name, "recipe": ref["recipe"]}), ref)

            spec = {"mode": body.mode, "name": name, "base": body.base, "provider": p, "model": body.model, "effort": body.effort, "goal": goal,
                    "max_tokens": body.max_tokens, **body.auto.model_dump(), "objective": a.objective, "known": known,
                    "reference": ref, "start": start, "history": past, "tried": earlier, "size": a.size, "recipe": a.recipe,
                    "max_edits": a.max_edits, "shown": {"reference": show_net(a.reference), "objective": a.objective,
                                                        "base_arch": a.base.model_dump() if a.base else None}}
            run = ArchRun(w, llm, spec, keep, record)
            return {**view, "id": previews.put({"run": run}), "request": run.first[1]}
        text = arch_brief(w, a.objective, ref, goal, base_known=known, best=start, history=past)
        request = llm.body(p, body.model, text, body.max_tokens, body.effort, task=task)
        origin = (start or ref)["layers"]
        tried = [*([start["layers"]] if start else []), *([ref["layers"]] if known else []), *earlier]
        pre = {"mode": body.mode, "name": name, "base": body.base, "provider": p, "model": body.model, "effort": body.effort, "goal": goal,
               "objective": a.objective, "body": request, "text": text,
               "accept": lambda layers: accept(layers, a.size, origin, limit, tried)}
        return {**view, "id": previews.put(pre), "request": request}

    def idle(name: str) -> None:
        if name in runs and runs[name].status == "running":
            raise Problem("An automatic iteration is already running on this model. Stop it first.",
                          "Ja hi ha una iteració automàtica en marxa amb aquest model. Atura-la abans.", 409)

    def record(spec: dict[str, Any], text: str, reply: str, summary: str = "", error: str | None = None,
               results: list[dict[str, Any]] = (), steps: list[dict[str, Any]] = ()) -> dict[str, Any]:
        """Saves what was sent, to whom, what came back and what was measured. Returns the record without the reply."""
        aim = tr(f"Automatic criteria: {spec.get('aim')}. ", f"Criteris automàtics: {spec.get('aim')}. ") if "aim" in spec else ""
        r = {"app_version": __version__, "model_name": spec["name"], "provider": spec["provider"]["label"], "model": spec["model"],
             "effort": spec["effort"], "url": spec["provider"]["base_url"], "goal": (aim + spec["goal"]).strip(), "summary": summary,
             "sent": text, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "mode": spec["mode"], "base": spec["base"],
             "model_sha256": space(spec["name"]).sha, "error": error, "results": list(results),
             **({"steps": list(steps), "tools": spec["tools"]} if spec.get("tools") else {})}
        rid = uuid.uuid4().hex
        proposals.mkdir(parents=True, exist_ok=True)
        write(proposals / f"{rid}.json", {**r, "reply": clean(reply, MAX_REPLY)})
        return {**r, "id": rid}

    def write(path: Path, r: dict[str, Any]) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(r, ensure_ascii=False), "utf-8")
        os.replace(tmp, path)

    def add_result(pid: str | None, name: str, result: dict[str, Any]) -> None:
        """Adds a measurement to a proposal of this model. Old proposals, without measurements, are left alone."""
        if not pid:
            return
        with recording:
            f = proposal_file(pid)
            if not f:
                return
            try:
                r = json.loads(f.read_text("utf-8"))
                if r.get("model_name") != name or r.get("model_sha256") != space(name).sha or result in r["results"]:
                    return
                write(f, {**r, "results": [*r["results"], result]})
            except (OSError, ValueError, KeyError):
                pass  # The log must not make an evaluation fail.

    def take(pid: str, auto: bool) -> dict[str, Any]:
        if pid not in previews or ("run" in previews[pid]) != auto:
            raise Problem("This request has already been sent or has expired. Prepare it again.",
                          "Aquesta petició ja s'ha enviat o ha caducat. Torna-la a preparar.", 409)
        return previews.pop(pid)

    @app.post("/api/previews/{pid}/send")
    def send(pid: str):
        pre = take(pid, auto=False)
        if "accept" in pre:
            return jobs.start(lambda job: propose_architecture(job, pre)).view()
        state = space(pre["name"]).state(pre["base"])

        def work(job: Job):
            steps: list[dict[str, Any]] = []
            try:
                reply = converse_by_hand(job, pre, steps) if pre["tools"] else llm.ask(
                    pre["provider"], pre["body"], check=lambda: job.tick(job.progress))
            except BaseException as e:  # Also when cancelled: what was sent and answered is kept.
                if steps:
                    record(pre, pre["text"], "", "", e.message if isinstance(e, Problem) else tr("Cancelled.", "Cancel·lat."),
                           steps=steps)
                raise
            job.tick(0.9)
            summary = ""
            try:
                out = reply.proposal(pre["max_changes"])
                summary = out["summary"]
                try:
                    ops, changes = read_edits(state, out["edits"])
                    start = pre["start"] or {}
                    admit(state, ops, changes, manual(start.get("ops", [])), manual(start.get("changes", [])),
                          pre["excluded"], pre["tried"])
                except Problem as e:
                    raise Problem(f"Invalid proposal. {e.en} Nothing was added to the patch.",
                                  f"Proposta no vàlida. {e.ca} No s'ha afegit res a la millora.")
            except Problem as e:
                record(pre, pre["text"], reply.text, summary, e.message, steps=steps)
                raise
            return {**record(pre, pre["text"], reply.text, summary, steps=steps), "changes": changes, "ops": ops}

        return jobs.start(work).view()

    def converse_by_hand(job: Job, pre: dict[str, Any], steps: list[dict[str, Any]]):
        """The round of a request sent by hand, as a conversation."""
        budget, most = pre["tools"], pre["tools"]["queries"] + pre["tools"]["trials"]
        ready = [pre["body"]]
        job.data = {"steps": [], "budget": budget}

        def ask(messages: list[dict[str, str]], _: bool):
            check_fits(pre["task"], "".join(m["content"] for m in messages), pre["context"])
            body = ready.pop() if ready else llm.body(pre["provider"], pre["model"], messages, pre["max_tokens"],
                                                      pre["effort"], task=pre["task"])
            return llm.ask(pre["provider"], body, check=lambda: job.tick(job.progress))

        def on_step(step: dict[str, Any]) -> None:
            steps.append(step)
            job.data = {"steps": list(steps), "budget": budget}
            job.tick(0.9 * step["n"] / (most + 1))

        w = space(pre["name"])
        return converse(tools_for(w, pre["base"], pre["start"], pre["excluded"]), pre["text"], budget, ask, on_step)

    def propose_architecture(job: Job, pre: dict[str, Any]) -> dict[str, Any]:
        reply = llm.ask(pre["provider"], pre["body"], check=lambda: job.tick(job.progress))
        job.tick(0.9)
        summary = ""
        try:
            out = reply.architecture()
            summary = out["summary"]
            try:
                layers, n = pre["accept"](out["layers"])
            except Problem as e:
                raise Problem(f"Invalid proposal. {e.en}", f"Proposta no vàlida. {e.ca}") from None
        except Problem as e:
            record(pre, pre["text"], reply.text, summary, e.message)
            raise
        return {**record(pre, pre["text"], reply.text, summary), "layers": layers, "params": params(layers), "edits": n}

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
        raise Problem("This iteration no longer exists. The backend may have been restarted.",
                      "Aquesta iteració ja no existeix. Potser s'ha reiniciat el backend.", 404)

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
