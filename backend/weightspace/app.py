from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import torch
from fastapi import FastAPI, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from . import __version__, matrices, measures
from . import card as cards
from .adapters import EXAMPLE
from .allowed import Allowed
from .compact import estimate_tokens, weight_tokens
from .context import Context
from .evaluations import Evaluations
from .generic import Home
from .i18n import Localize, speak, tr
from .imports import Imports
from .i18n import lang as current
from .jobs import Job, Jobs
from .library import DEFAULT, Library, stamp
from .package import scan
from .llm import CONTEXT, LLM, MAX_CHANGES, MAX_PARAMS, check_fits, clean, is_local, load_providers
from .maps import differences, differs, largest, plane, summarise
from .protocol import Answer, Ask, converse, read_proposal
from .results import check_metrics, check_result, summary
from .routes_evaluations import router as evaluation_routes
from .rounds import Run, admit, figures, key_of, manual, measured
from .settings import Settings, Store
from .storage import DRAFT, RUNNING, Log, seal
from .store import ORIGINAL, Problem, Workspace, check_changes, check_ops, drain, resolve

ROOT = Path(__file__).resolve().parents[2]
WINDOW = 32
MAX_OPS = 10_000  # Operations that a request can carry.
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
    rest: list[list[int]] | None = None  # Of a parameter of more than two dimensions: one range for each of the others.
    op: Literal["set", "mul", "add", "matrix"]
    value: float | list[float] | None = Field(None, union_mode="left_to_right")
    ref: str | None = None  # Of a matrix.
    author: Literal["llm", "manual"]
    reason: str = Field("", max_length=300)


class Patch(BaseModel):
    base: str
    changes: list[Change] = Field(max_length=MAX_PARAMS)
    ops: list[Op] = Field(default_factory=list, max_length=MAX_OPS)
    excluded: list[Change] = Field(default_factory=list, max_length=MAX_PARAMS)  # Discarded: no operation touches them.


class EvaluateIn(Patch):
    proposal: str | None = None


class DiffIn(Patch):
    against: str
    at: dict[str, list[int]] = Field(default_factory=dict)  # The matrix of each tensor of more than two dimensions to tell by zones.


class MeasureIn(BaseModel):
    splits: list[Literal["val", "test"]] = Field(["val", "test"], min_length=1, max_length=2)
    again: bool = False  # Also what is already measured with the same.


class OutsideIn(BaseModel):
    name: str = Field(max_length=80)
    results: dict[Literal["val", "test"], Any]
    metrics: Any = None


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


class ToolsIn(BaseModel):
    """The budget of a round in which the LLM can query and try. Above `threshold` tokens the weights are not all sent."""
    queries: int = Field(20, ge=0, le=100)
    trials: int = Field(5, ge=0, le=50)
    threshold: int = Field(50_000, ge=1, le=100_000_000)


class PreviewIn(BaseModel):
    mode: Literal["weights"] = "weights"
    provider: str
    model: str = Field(min_length=1, max_length=200)
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    max_tokens: int | None = Field(None, ge=1, le=10_000_000)
    protocol: str = Field(DEFAULT, max_length=200)
    max_changes: int = Field(MAX_CHANGES, ge=1, le=MAX_OPS)
    context: int = Field(CONTEXT, ge=1, le=100_000_000)  # The model's, in tokens.
    tools: ToolsIn | None = None
    base: str
    goal: str = Field("", max_length=2000)
    evaluation: str | None = None
    excluded: list[Change] = Field(default_factory=list, max_length=MAX_PARAMS)
    history: list[str] = Field(default_factory=list, max_length=50)
    auto: AutoIn | None = None


class UploadIn(BaseModel):
    filename: str = Field(max_length=300)
    content: str = Field(max_length=2_000_000)  # In base64.


class AddIn(UploadIn):
    mode: Literal["new", "replace", "copy"] = "new"
    name: str | None = Field(None, max_length=200)
    allow_code: bool = False
    target: str | None = Field(None, max_length=200)


class DeleteIn(BaseModel):
    ids: list[str] = Field(max_length=100_000)
    dry: bool = False  # Only says what would happen.


class HeldIn(BaseModel):
    browser: str = Field(min_length=1, max_length=200)
    page: str = Field(min_length=1, max_length=200)
    refs: list[str] = Field(max_length=MAX_OPS)
    turn: int = Field(ge=1)  # Grows with each message of a page.
    stored: bool = False  # It is also what the browser keeps for the next time.
    closing: bool = False


class ImportIn(BaseModel):
    name: str = Field(max_length=200)
    card: dict[str, Any] | None = None  # As the user left it. None: as inspecting found it.
    allow_code: bool = False


class AllowIn(BaseModel):
    url: str = Field(max_length=2000)


class CardIn(BaseModel):
    card: dict[str, Any]


class RequestIn(BaseModel):
    base: str
    goal: str = Field("", max_length=2000)


class ReadIn(BaseModel):
    base: str
    text: str = Field(max_length=50_000_000)


class SameOrigin:
    """Only the application's own page can change anything: another one open in the browser could send requests here too."""

    def __init__(self, app: Any):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] not in ("GET", "HEAD", "OPTIONS"):
            origin = dict(scope["headers"]).get(b"origin")
            if origin is not None and urlsplit(origin.decode("latin-1")).hostname not in ("localhost", "127.0.0.1"):
                return await JSONResponse({"error": "This request comes from another page."}, 403)(scope, receive, send)
        await self.app(scope, receive, send)


class Recent(OrderedDict):
    def put(self, value: Any, keep: int = 100) -> str:
        key = uuid.uuid4().hex
        self[key] = value
        while len(self) > keep:
            self.popitem(last=False)
        return key


def spelled(x: Any) -> Any:
    """JSON has no numbers that are not finite: they are sent as "NaN", "inf" and "-inf"."""
    if isinstance(x, float):
        return x if math.isfinite(x) else "NaN" if math.isnan(x) else "inf" if x > 0 else "-inf"
    if isinstance(x, dict):
        return {k: spelled(v) for k, v in x.items()}
    return [spelled(v) for v in x] if isinstance(x, (list, tuple)) else x


class Json(JSONResponse):
    def render(self, content: Any) -> bytes:
        try:
            return super().render(content)
        except ValueError:  # Only then is the whole answer walked.
            return super().render(spelled(content))


def create_app(data: Path | None = None, llm: LLM | None = None) -> FastAPI:
    data = data or Path(os.environ.get("WEIGHTSPACE_DATA", ROOT / "data"))
    models = data / "models"
    llm = llm or LLM(load_providers(ROOT / "llm.json"), secrets=ROOT / ".secrets")
    spaces: dict[str, Workspace] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            yield
        finally:  # The processes that run models end with the application.
            for w in list(spaces.values()):
                if hasattr(w.adapter, "close"):
                    w.adapter.close()

    app = FastAPI(title="WeightSpace Lab", version=__version__, default_response_class=Json, lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
    app.add_middleware(SameOrigin)
    app.add_middleware(Localize)
    jobs = Jobs()
    runs: dict[str, Run] = {}
    starting, saving, recording = threading.Lock(), threading.Lock(), threading.Lock()
    evaluations, previews = Recent(), Recent()
    proposals = data / "proposals"
    library = Library(data / "protocols")
    measurers = Evaluations(data / "evaluations")
    imports = Imports(data, measurers)
    home = Home(measurers, Allowed(data / "allowed.json"), llm.secrets,
                frozenset(x["key_env"] for x in llm.providers.values() if x.get("key_env")))
    opening: dict[str, threading.Lock] = {}

    settings, drafts = Store(data / "settings.json"), matrices.Drafts(data / "drafts")
    drafts.configure(settings.now.matrices == "memory", settings.now.limit)
    for folder in (data / "versions").glob("*/matrices"):  # A draft may use one that a version of another model has.
        matrices.register(folder)
    app.state.drafts = drafts

    def running(name: str) -> bool:
        return name in runs and runs[name].status == "running"

    log = Log(proposals, lambda x: RUNNING if running(x["model"]) else DRAFT if drafts.is_blind() or f"log:{x['id']}" in drafts.protected() else None, recording)
    flying: dict[tuple[str, str], int] = {}
    measuring: dict[tuple[Any, ...], tuple[Job, list[str]]] = {}

    def lock_of(name: str, vid: str) -> str | None:
        """Why a version cannot be deleted now."""
        if flying.get((name, vid)) or running(name) and runs[name].spec["base"] == vid:
            return RUNNING
        return DRAFT if drafts.is_blind() or f"base:{name}/{vid}" in drafts.protected() else None

    def start_on(name: str, base: str, work: Callable[[Job], Any], new: bool = True) -> Job:
        """A job on a version, which cannot be deleted until it ends. If it brings something `new`, nor until the page
        has had time to say that it uses it."""
        key = (name, base)
        with starting:
            space(name).version(base)
            flying[key] = flying.get(key, 0) + 1

        def guarded(job: Job) -> Any:
            try:
                return work(job)
            finally:
                if new:
                    drafts.lease([f"base:{name}/{base}"])
                with starting:
                    flying[key] -= 1

        return jobs.start(guarded)


    @app.exception_handler(Problem)
    async def problem(_: Request, e: Problem):
        return JSONResponse({"error": e.message}, e.status)

    def space(name: str) -> Workspace:
        if name in spaces:
            return spaces[name]
        entry = scan(models).get(name)
        if not entry:
            raise Problem(f"Model “{name}” was not found.", f"No s'ha trobat el model «{name}».", 404)
        with opening.setdefault(name, threading.Lock()):  # A large one takes a while: it is read once.
            if name not in spaces:
                path = entry.weights()
                try:
                    spaces[name] = Workspace(path, data / "versions", drafts, name, entry.card, home)
                except Problem:
                    raise
                except Exception:
                    raise Problem(f"“{path.name}” could not be read. It may be damaged.",
                                  f"No s'ha pogut llegir «{path.name}». Potser està malmès.", 422)
        return spaces[name]

    @app.get("/api/version")
    def version():
        return {"version": __version__}

    def weight(paths: Any) -> int:
        total = 0
        for path in paths:
            try:
                total += path.stat().st_size
            except OSError:
                continue
        return total

    def configured() -> dict[str, Any]:
        return {**settings.now.model_dump(), "path": str(drafts.folder), "drafts": drafts.usage(),
                "saved": weight((data / "versions").glob("*/matrices/*.pt")), "log": weight(proposals.glob("*.json"))}

    @app.get("/api/settings")
    def read_settings():
        return configured()

    @app.put("/api/settings")
    def write_settings(body: Settings):
        old = settings.now
        drafts.configure(body.matrices == "memory", body.limit)
        try:
            settings.save(body)
        except Problem:
            drafts.configure(old.matrices == "memory", old.limit)
            raise
        drafts.prune()
        log.prune(body.log_limit)
        return configured()

    @app.post("/api/drafts/free")
    def free_drafts():
        return {"freed": drafts.prune(limit=0), **configured()}

    def saved_versions() -> list[dict[str, Any]]:
        """Those of the models there are, read from their files: a model does not have to be opened to see them."""
        out = []
        for name in list_models():
            folder, found = data / "versions" / name, []
            for path in folder.glob("v*.json"):
                try:
                    found.append((path, json.loads(path.read_text("utf-8"))))
                except (OSError, ValueError):
                    continue
            found = [(p, v) for p, v in found if isinstance(v, dict) and v.get("id") == p.stem and {"name", "parent", "created", "changes"} <= set(v)]
            names = {v["id"]: v["name"] for _, v in found}
            for path, v in found:
                try:
                    refs = (folder / "matrices" / f"{ref}.pt" for ref in matrices.refs_of(v.get("ops", [])))
                    size = path.stat().st_size + measures.size(folder, v["id"]) + weight(refs)
                    out.append({"id": f"{name}/{v['id']}", "model": name, "version": v["id"], "name": v["name"], "created": v["created"], "bytes": size,
                                "parent": None if v["parent"] == ORIGINAL else named(v, names), "locked": lock_of(name, v["id"]),
                                "seals": [seal(p) for p in v.get("provenance") or []]})
                except (OSError, TypeError, AttributeError, KeyError):
                    continue  # Not one of ours.
        return out

    def named(v: dict[str, Any], names: dict[str, str]) -> dict[str, Any]:
        """The parent of a version, which may have been deleted."""
        old = next((s["name"] for s in v.get("trace", []) if s["id"] == v["parent"]), v["parent"])
        return {"name": names.get(v["parent"], old), "deleted": v["parent"] not in names}

    @app.get("/api/storage/{kind}")
    def stored(kind: Literal["log", "versions", "matrices"]):
        if kind == "matrices":
            return drafts.items(running)
        found = saved_versions()
        if kind == "versions":
            return [{k: x for k, x in v.items() if k != "seals"} for v in found]
        used = {}
        for v in found:
            for mark in v["seals"]:
                used.setdefault(mark, []).append(v["name"])
        return [{**{k: v for k, v in x.items() if k != "seal"}, "used": used.get(x["seal"], [])} for x in log.items()]

    @app.post("/api/storage/{kind}/delete")
    def delete_stored(kind: Literal["log", "versions", "matrices"], body: DeleteIn):
        """`count` and `bytes` are what is, or would be, deleted. What is locked stays."""
        wanted = set(body.ids)
        if kind != "versions":
            if not body.dry:
                return log.delete(body.ids) if kind == "log" else drafts.delete(wanted, running)
            free = [x for x in (log.items() if kind == "log" else drafts.items(running)) if x["id"] in wanted and not x["locked"]]
            return {"count": len(free), "bytes": sum(x["bytes"] for x in free)}
        by: dict[str, set[str]] = {}
        for v in saved_versions():
            if v["id"] in wanted and not v["locked"]:
                by.setdefault(v["model"], set()).add(v["version"])
        out, failed = {"count": 0, "bytes": 0, "kept_bytes": 0, "children": []}, []
        for name, ids in by.items():
            try:
                w = space(name)
                with starting:  # So that nothing starts from one meanwhile.
                    ids = {k for k in ids if not lock_of(name, k)}
                    one = w.deletion(ids) if body.dry else w.delete(ids)
            except Problem as e:  # The other models go on.
                failed.append(f"{name}: {e.message}")
                continue
            out = {k: out[k] + one[k] for k in out}
        if failed and not out["count"]:
            raise Problem(" ".join(failed), " ".join(failed), 409)
        return {**out, "failed": failed}

    @app.put("/api/drafts/held")
    def hold_drafts(body: HeldIn):
        """The browser has what is stored, which its last page wrote. Each open page may have something else."""
        page = {f"page {body.page}": (body.refs if not body.closing else [], matrices.OPEN if not body.closing else 60)}
        drafts.hold_all({**page, f"browser {body.browser}": (body.refs, matrices.HELD)} if body.stored else page, body.turn)
        return {}

    @app.get("/api/models")
    def list_models():
        return sorted(scan(models))

    @app.post("/api/models/example")
    def make_example():
        """Copies the example. One that is already there is never touched: its versions are tied to its content."""
        path = models / EXAMPLE.name
        with saving:
            if not path.exists():
                models.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                shutil.copyfile(EXAMPLE, tmp)
                os.replace(tmp, path)
        return {"name": path.stem}

    def described(a: Any) -> tuple[dict[str, Any] | None, list[dict[str, str]]]:
        """The card of a model, or None if it has none to show or change, and the notes about it."""
        return a.described() if hasattr(a, "described") else (None, [])

    @app.get("/api/models/{name}")
    def model(name: str):
        w = space(name)
        a = w.adapter
        card, notes = described(a)
        ours = hasattr(a, "evaluating")  # Only a model with a card says what runs it and what measures it.
        return {"evaluating": a.evaluating() if ours else None, "running": a.running() if ours else None,
                "known": a.known(w.evaluation(ORIGINAL)) if ours else None,
                "card": card, "notes": [{"level": n["level"], "text": tr(n["en"], n["ca"])} for n in notes], "name": name, "sha256": w.sha, "family": a.family, "can": asdict(a.can), "structure": a.structure(),
                "origin": a.origin, "view": a.view(),
                "weight_tokens": weight_tokens(a.state),
                "metrics": a.metrics(), "versions": [shown(w, v) for v in w.versions.values()], "measuring": under_way(name)}

    def under_way(name: str) -> list[dict[str, Any]]:
        """The measurements running now, for a page that was reloaded and does not know of them."""
        return [{"version": key[1], "job": job.id, "splits": splits} for key, (job, splits) in list(measuring.items())
                if key[0] == name and job.status == "running"]

    @app.put("/api/models/{name}/card")
    def put_card(name: str, body: CardIn):
        w = space(name)
        idle(name)  # A run compares with what it measured when it started.
        if described(w.adapter)[0] is None:
            raise Problem("This model has no card to change.", "Aquest model no té cap fitxa per canviar.", 422)
        card = cards.from_dict(body.card)
        with saving:
            w.adapter.save_card(card, w.card_path)
        return model(name)

    @app.post("/api/imports")
    def create_import():
        return {"id": imports.create()}

    @app.put("/api/imports/{iid}/files/{filename:path}")
    async def upload_file(iid: str, filename: str, request: Request):
        return {"files": await imports.upload(iid, filename, request.headers.get("content-length"), request.stream())}

    @app.post("/api/imports/{iid}/inspect")
    def inspect_import(iid: str):
        return imports.inspect(iid)

    @app.post("/api/imports/{iid}")
    def save_import(iid: str, body: ImportIn):
        return {"name": imports.save(iid, body.name, body.card, saving, body.allow_code)}

    @app.delete("/api/imports/{iid}")
    def delete_import(iid: str):
        imports.delete(iid)
        return {}

    def used(eid: str) -> list[str]:
        """The models whose card names an evaluation, read from their files."""
        out = []
        for name, entry in sorted(scan(models).items()):
            try:
                if entry.card.is_file() and cards.read(entry.card.read_text("utf-8-sig")).evaluation == eid:
                    out.append(name)
            except (Problem, OSError, UnicodeError):
                continue  # A card that cannot be read names nothing.
        return out

    app.include_router(evaluation_routes(measurers, imports, saving, used))

    def permit(w: Workspace) -> None:
        """Told at once, rather than by a job that fails."""
        if hasattr(w.adapter, "permit"):
            w.adapter.permit()

    def prepare(w: Workspace) -> None:
        """What an LLM may be told depends on things that are only known once the model has run."""
        if hasattr(w.adapter, "prepare"):
            w.adapter.prepare()

    @app.post("/api/models/{name}/endpoint/allow")
    def allow_endpoint(name: str, body: AllowIn):
        w = space(name)
        if not hasattr(w.adapter, "allow"):
            raise Problem("This model is not measured by a server.", "Aquest model no es mesura amb cap servidor.", 422)
        w.adapter.allow(body.url)
        return {}

    def shown(w: Workspace, v: dict[str, Any]) -> dict[str, Any]:
        # The original is not a saved file: its name follows the language.
        return {**v, "evaluation": w.evaluation(v["id"]), "others": w.others(v["id"]), **({"name": "Original"} if v["id"] == ORIGINAL else {})}

    @app.post("/api/models/{name}/versions/{vid}/measure")
    def measure_version(name: str, vid: str, body: MeasureIn):
        w = space(name)
        if not w.adapter.can.measure:
            raise Problem("This model cannot be measured yet. Choose an evaluation for it.",
                          "Aquest model encara no es pot mesurar. Tria-li una avaluació.", 422)
        permit(w)
        state = w.state(vid)
        # A page that was reloaded does not know of its job: asking again gives the same one, which can then be cancelled.
        key = (name, vid, str(w.adapter.measured_with), *body.splits, body.again)
        if (old := measuring.get(key)) and old[0].status == "running":
            return old[0].view()

        def work(job: Job):
            done = {} if body.again else w.evaluation(vid)
            wanted = [s for s in dict.fromkeys(body.splits) if s not in done]
            for i, split in enumerate(wanted):  # Each one is kept as soon as it is ready.
                result = drain(w.adapter.evaluate(state, split), lambda p, i=i: job.tick((i + p) / len(wanted)))
                w.record(vid, split, result, measures.definitions(w.adapter))
            return shown(w, w.version(vid))

        job = start_on(name, vid, work, new=False)
        measuring[key] = job, body.splits
        return job.view()

    @app.post("/api/models/{name}/versions/{vid}/outside")
    def add_outside(name: str, vid: str, body: OutsideIn):
        w = space(name)
        w.version(vid)
        if not (title := body.name.strip()):
            raise Problem("Give these results a name.", "Posa un nom a aquests resultats.", 422)
        if not body.results:
            raise Problem("There are no results: give those of validation, test or both.",
                          "No hi ha cap resultat: dona els de validació, de test o tots dos.", 422)
        declared = None if body.metrics is None else check_metrics(body.metrics, ("Metrics", "Mètriques"))
        results = {s: {"split": s, **check_result(x, declared, (f"Results ({s})", f"Resultats ({s})"))} for s, x in body.results.items()}
        if declared is None:
            declared = measures.defined(w.adapter, list(dict.fromkeys(k for x in results.values() for k in x["metrics"])))
        w.outside(vid, title, results, declared)
        return shown(w, w.version(vid))

    @app.delete("/api/models/{name}/versions/{vid}/outside/{key}")
    def delete_outside(name: str, vid: str, key: str):
        w = space(name)
        w.remove_outside(vid, key)
        return shown(w, w.version(vid))

    @app.get("/api/models/{name}/versions/{vid}/neurons")
    def neurons(name: str, vid: str, layer: str, id: int = 0):
        w = space(name)
        if not w.adapter.can.inspect:
            raise Problem("The neurons of this model cannot be looked at.", "D'aquest model no es poden mirar les neurones.", 422)
        return w.adapter.example(w.state(vid), layer, id)

    @app.get("/api/models/{name}/versions/{vid}/params/{param}")
    def param(name: str, vid: str, param: str, row: int = 0, col: int = 0, at: str = ""):
        state = space(name).state(vid)
        if param not in state:
            raise Problem(f"There is no parameter “{param}”.", f"No existeix cap paràmetre «{param}».", 404)
        return window(state[param], row, col, at)

    def part(t: torch.Tensor, at: str) -> torch.Tensor:
        """The matrix at the position written as `1,0`."""
        if at and not re.fullmatch(r"\d{1,9}(,\d{1,9}){0,63}", at):
            raise Problem("“at” is written as positions separated by commas, such as 1,0.",
                          "«at» s'escriu com a posicions separades per comes, per exemple 1,0.", 422)
        t = plane(t, [int(i) for i in at.split(",")] if at else None)
        return t.to(torch.uint8) if t.dtype == torch.bool else t  # Some internal memories are true or false.

    def window(t: torch.Tensor, row: int, col: int, at: str) -> dict[str, Any]:
        t = part(t, at)
        if t.dim() == 1:
            t = t.unsqueeze(1)
        row, col = max(0, min(row, t.shape[0] - 1)), max(0, min(col, t.shape[1] - 1))
        return {"shape": list(t.shape), "row": row, "col": col, "window": WINDOW,
                "max": largest(t), "values": t[row:row + WINDOW, col:col + WINDOW].tolist()}

    @app.get("/api/models/{name}/versions/{vid}/params/{param}/map")
    def param_map(name: str, vid: str, param: str, rows: int = 32, cols: int = 32, at: str = ""):
        state = space(name).state(vid)
        if param not in state:
            raise Problem(f"There is no parameter “{param}”.", f"No existeix cap paràmetre «{param}».", 404)
        return mapped(state[param], rows, cols, at)

    def mapped(t: torch.Tensor, rows: int, cols: int, at: str) -> dict[str, Any]:
        if not (1 <= rows <= 64 and 1 <= cols <= 64):
            raise Problem("A map has between 1 and 64 rows and columns.", "Un mapa té entre 1 i 64 files i columnes.", 422)
        return summarise(part(t, at), rows, cols)

    @app.get("/api/models/{name}/matrices/{ref}")
    def matrix(name: str, ref: str, row: int = 0, col: int = 0, at: str = ""):
        space(name)  # Its folder has to be known.
        return window(matrices.load(ref), row, col, at)

    @app.get("/api/models/{name}/matrices/{ref}/map")
    def matrix_map(name: str, ref: str, rows: int = 32, cols: int = 32, at: str = ""):
        space(name)
        return mapped(matrices.load(ref), rows, cols, at)

    @app.get("/api/models/{name}/versions/{vid}/export")
    def export(name: str, vid: str, lang: Literal["en", "ca"] | None = None, data: bool = False):
        w = space(name)
        w.version(vid)
        suffix = ".zip" if hasattr(w.adapter, "pack") else ".pt"
        fd, tmp = tempfile.mkstemp(suffix=suffix)
        os.close(fd)
        # A download link cannot set headers, so the language of the note comes in the address.
        with speak(lang or current()):
            w.export(vid, Path(tmp), data)
        return FileResponse(tmp, filename=f"{name}-{vid}{suffix}", background=BackgroundTask(os.unlink, tmp))

    def locked(w: Workspace) -> set[str]:
        """The parameters that are internal memories: they are never changed."""
        return getattr(w.adapter, "locked", set())

    def patched(w: Workspace, body: Patch):
        """The base, the validated operations, changes and discarded weights, and the resulting weights."""
        base = w.state(body.base)
        ops = check_ops(base, [o.model_dump(exclude=None if o.op == "matrix" else {"ref"}) for o in body.ops], locked(w))
        changes, excluded = (check_changes(base, [c.model_dump() for c in x], locked(w)) for x in (body.changes, body.excluded))
        return base, ops, changes, excluded, resolve(base, ops, changes, excluded)

    @app.post("/api/models/{name}/diff")
    def diff(name: str, body: DiffIn):
        w = space(name)
        state, against = patched(w, body)[-1], w.state(body.against)
        if wrong := [k for k in body.at if k not in state]:
            raise Problem(f"There is no parameter “{wrong[0]}”.", f"No existeix cap paràmetre «{wrong[0]}».", 422)
        for k, at in body.at.items():
            plane(state[k], at)  # A bad position is told even if nothing changes there.
        found = {k: differences(against[k], v, at=body.at.get(k)) for k, v in state.items() if v is not against[k]}
        return {"params": {k: v for k, v in found.items() if v["count"]}}

    @app.post("/api/models/{name}/evaluate")
    def evaluate(name: str, body: EvaluateIn):
        w = space(name)
        _, ops, changes, excluded, state = patched(w, body)
        if not changes and not ops:
            raise Problem("Select at least one change to evaluate it.", "Marca com a mínim un canvi per avaluar-lo.")
        if w.adapter.can.measure:
            permit(w)

        refs = matrices.refs_of(ops)
        drafts.lease(refs, float("inf"))

        def work(job: Job):
            try:
                return measure(job)
            finally:
                drafts.lease(refs)

        def measure(job: Job):
            result = drain(w.adapter.evaluate(state, "val"), job.tick) if w.adapter.can.measure else None
            metrics = measures.definitions(w.adapter) if w.adapter.can.measure else []
            moved = {}
            if w.adapter.can.run and not w.adapter.can.measure and hasattr(w.adapter, "change"):
                try:
                    moved = {"change": w.adapter.change(state)}
                except Problem as e:  # The patch is evaluated all the same: it can be saved.
                    moved = {"change": None, "change_error": e.message}
            add_result(body.proposal, name, measured(changes, summary(result) if result else {}, ops))
            eid = evaluations.put({"model": name, "base": body.base, "changes": changes, "ops": ops, "excluded": excluded,
                                   "val": result, "metrics": metrics})
            return {"evaluation": eid, "val": result, **moved,
                    **({"parts": figures({p: drain(w.adapter.evaluate(state, "val", part=p), lambda _: job.tick(job.progress))
                                          for p in ("explore", "confirm")})} if w.adapter.can.halves else {})}

        return start_on(name, body.base, work, new=False).view()

    @app.post("/api/models/{name}/versions")
    def save(name: str, body: SaveIn):
        e = evaluations.get(body.evaluation)
        if not e or e["model"] != name:
            raise Problem("This evaluation is no longer in memory. Evaluate the patch again to save it.",
                          "Aquesta avaluació ja no és a la memòria. Torna a avaluar la millora per desar-la.", 409)
        w = space(name)
        v = w.save(e["base"], e["changes"], body.name, e["val"], cited(name, body.proposals),
                   e.get("ops", []), e.get("excluded", []), e.get("metrics"))
        del evaluations[body.evaluation]
        return shown(w, v)

    def proposal_file(pid: str) -> Path | None:
        f = proposals / f"{pid}.json"
        return f if re.fullmatch(r"[0-9a-f]{32}", pid) and f.exists() else None

    def cited(name: str, ids: list[str]) -> list[dict[str, Any]]:
        used = [json.loads(f.read_text("utf-8")) for p in ids if (f := proposal_file(p))]
        return [p for p in used if p["model_name"] == name]

    def counts(protocol: Any) -> bool:
        return protocol.reads == "statements" and not (protocol.code and "reply" in protocol.hooks)

    @app.get("/api/protocols")
    def protocols():
        return library.list()

    @app.post("/api/protocols/inspect")
    def inspect_protocol(body: UploadIn):
        return library.inspect(body.filename, body.content)

    @app.post("/api/protocols")
    def add_protocol(body: AddIn):
        with saving:
            return library.add(body.filename, body.content, body.mode, body.name, body.allow_code, body.target)

    @app.post("/api/protocols/{pid}/duplicate")
    def duplicate_protocol(pid: str):
        with saving:
            return library.duplicate(pid)

    @app.get("/api/protocols/{pid}/download")
    def download_protocol(pid: str):
        name, content = library.download(pid)
        ascii_name = re.sub(r"[^\w.\-]", "_", name, flags=re.ASCII)
        return Response(content, media_type="application/zip" if name.endswith(".zip") else "text/markdown; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{ascii_name}"'})

    def rehearse(name: str, pid: str, base: str, goal: str = "") -> tuple[Workspace, Any, Context]:
        """A protocol and the first round of a version, to see what it does without sending anything."""
        w, protocol = space(name), library.load(pid)
        prepare(w)
        tools = ToolsIn().model_dump() if protocol.tools == "always" else None
        most = min(MAX_CHANGES, protocol.limits.statements or MAX_CHANGES) if counts(protocol) else None
        return w, protocol, Context(w, base, goal, budget=tools, max_statements=most, limits=protocol.limits, room=CONTEXT)

    @app.post("/api/models/{name}/protocols/{pid}/preview")
    def preview_protocol(name: str, pid: str, body: RequestIn):
        _, protocol, ctx = rehearse(name, pid, body.base, body.goal.strip())
        asked = protocol.request(ctx)
        text = f"SYSTEM\n{asked.system}\n\n" if asked.system else ""
        text += "\n\n".join(f"{m['role'].upper()}\n{m['content']}" for m in asked.messages)
        return {"text": text, "tokens": estimate_tokens(text)}

    @app.post("/api/models/{name}/protocols/{pid}/read")
    def read_with_protocol(name: str, pid: str, body: ReadIn):
        w, protocol, ctx = rehearse(name, pid, body.base)
        ctx.messages, ctx.last = [{"role": "user", "content": ""}], True  # It has to be read as a proposal.
        out = protocol.reply(ctx, Answer(body.text))
        if isinstance(out, Ask):
            raise Problem("The protocol does not read this reply as a proposal: it wants to go on with the conversation.",
                          "El protocol no llegeix aquesta resposta com una proposta: vol continuar la conversa.", 422)
        state = w.state(body.base)
        ops, changes = read_proposal(state, out, protocol.limits, None, ctx.max_statements, locked=locked(w))
        new = resolve(state, ops, changes)
        found = [{"param": k, "count": n} for k, v in new.items() if (n := int(differs(v, state[k]).sum()))]
        return {"summary": out.summary, "weights": sum(x["count"] for x in found), "params": found}

    @app.get("/api/llm")
    def providers():
        return [llm.status(p) for p in llm.providers.values()]

    @app.post("/api/models/{name}/preview")
    def preview(name: str, body: PreviewIn):
        w, p = space(name), llm.get(body.provider)
        goal = body.goal.strip()
        if not goal and not body.auto:
            raise Problem("Write what you want the LLM to try.", "Escriu què vols que intenti l'LLM.", 422)
        prepare(w)

        def evaluation(eid: str) -> dict[str, Any] | None:
            e = evaluations.get(eid)  # One measured with something else than now counts as gone: it cannot be compared.
            return e if e and e["model"] == name and e["base"] == body.base and w.fresh(e.get("val")) else None

        start = evaluation(body.evaluation) if body.evaluation else None
        if body.evaluation and not start:
            raise Problem("This evaluation is no longer in memory. Evaluate the patch again and ask for the round.",
                          "Aquesta avaluació ja no és a la memòria. Torna a avaluar la millora i demana la ronda.", 409)
        excluded = check_changes(w.state(body.base), [c.model_dump() for c in body.excluded], locked(w))
        protocol = library.load(body.protocol)
        tools = body.tools.model_dump() if body.tools and protocol.tools != "no" else None
        if protocol.tools == "always" and not tools:
            raise Problem("This protocol needs “Can query and try”.", "Aquest protocol necessita «Pot consultar i provar».", 422)
        # Only the statements are counted, and the protocol may allow fewer than the user.
        most = min(body.max_changes, protocol.limits.statements or MAX_OPS) if counts(protocol) else None
        common = {"protocol": protocol, "mode": body.mode, "name": name, "base": body.base, "provider": p, "model": body.model, "effort": body.effort, "goal": goal,
                  "max_tokens": body.max_tokens, "max_changes": most,
                  "context": body.context, "tools": tools}
        view = {"local": is_local(p["base_url"]), "url": p["base_url"]}
        history = [e for h in body.history if (e := evaluation(h))]
        if body.auto and not w.adapter.can.measure:
            raise Problem("This network cannot be run yet, so there is nothing to measure and no automatic iteration. Ask round by round.",
                          "Aquesta xarxa encara no es pot executar: no hi ha res per mesurar ni iteració automàtica. Demana-ho ronda a ronda.",
                          422)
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
        ctx = Context(w, body.base, goal, best=start, excluded=excluded, history=history, budget=tools, max_statements=most, limits=protocol.limits,
                      room=body.context)
        asked = protocol.request(ctx)
        text, task = asked.text, asked.task(bool(tools))
        check_fits(task, "".join(m["content"] for m in asked.messages), body.context)
        user = asked.messages if tools or len(asked.messages) > 1 else text
        request = llm.body(p, body.model, user, body.max_tokens, body.effort, task=task)
        base = w.state(body.base)
        pre = {**common, "body": request, "task": task, "text": text, "system": asked.system, "ctx": ctx, "asked": asked, "start": start, "excluded": excluded,
               "tried": [key_of(base, e) for e in ([start] if start else []) + history]}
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
             **(a.recorded() if hasattr(a := space(spec["name"]).adapter, "recorded") else {}),
             **({"protocol": stamp(spec["protocol"]), "system": spec["system"]} if spec.get("protocol") else {}),
             **({"steps": list(steps), "tools": spec["tools"]} if spec.get("tools") else {})}
        rid = uuid.uuid4().hex
        proposals.mkdir(parents=True, exist_ok=True)
        write(proposals / f"{rid}.json", {**r, "reply": clean(reply, MAX_REPLY)})
        try:
            log.prune(settings.now.log_limit)
        except (OSError, LookupError):
            pass  # The reply is already paid for: what was not deleted now will be later.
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
        state = space(pre["name"]).state(pre["base"])

        def work(job: Job):
            steps: list[dict[str, Any]] = []
            try:
                reply = converse_by_hand(job, pre, steps)
            except BaseException as e:  # Also when cancelled: what was sent and answered is kept.
                if steps:
                    record(pre, pre["text"], "", "", e.message if isinstance(e, Problem) else tr("Cancelled.", "Cancel·lat."),
                           steps=steps)
                raise
            job.tick(0.9)
            summary = ""
            try:
                out = reply.proposal()
                summary = out.summary
                try:
                    ops, changes = read_proposal(state, out, pre["protocol"].limits, drafts, pre["max_changes"], pre["name"],
                                                 locked(space(pre["name"])))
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

        return start_on(pre["name"], pre["base"], work).view()

    def converse_by_hand(job: Job, pre: dict[str, Any], steps: list[dict[str, Any]]):
        """The round of a request sent by hand."""
        budget, ctx = pre["tools"], pre["ctx"]
        ready = [pre["body"]]
        if budget:
            job.data = {"steps": [], "budget": budget}
        ctx.check = lambda: job.tick(job.progress)

        def ask(messages: list[dict[str, str]]):
            check_fits(pre["task"], "".join(m["content"] for m in messages), pre["context"])
            body = ready.pop() if ready else llm.body(pre["provider"], pre["model"], messages, pre["max_tokens"],
                                                      pre["effort"], task=pre["task"])
            return llm.ask(pre["provider"], body, check=ctx.check)

        def on_step(step: dict[str, Any]) -> None:
            steps.append(step)
            job.data = {"steps": list(steps), "budget": budget}
            job.tick(0.9 * step["n"] / (ctx.most + 1))

        return converse(pre["protocol"], ctx, pre["asked"], ask, on_step)

    @app.post("/api/previews/{pid}/start")
    def start_run(pid: str):
        run = take(pid, auto=True)["run"]
        name = run.spec["name"]
        with starting:
            idle(name)
            space(name).version(run.spec["base"])  # It may have been deleted since the request was prepared.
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
