"""The requests about the library of evaluations. New and imported ones arrive through the sessions of `/api/imports`."""
from __future__ import annotations

import shutil
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import APIRouter
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from .evaluations import CODE, Evaluations, is_absolute, slug
from .imports import Imports
from .library import text_of
from .problem import Problem


class SpecIn(BaseModel):
    spec: dict[str, Any]


class SourceIn(BaseModel):
    source: str | None = Field(None, alias="import")


class NewIn(SourceIn):
    spec: dict[str, Any]
    allow_code: bool = False


def router(evaluations: Evaluations, imports: Imports, saving: threading.Lock,
           used: Callable[[str], list[str]]) -> APIRouter:
    """`used` gives the names of the models that use an evaluation."""
    api = APIRouter(prefix="/api/evaluations")

    @api.get("")
    def all_of():
        return evaluations.list()

    @api.post("/inspect")
    def inspect(body: SourceIn):
        return imports.inspect_evaluation(body.source)

    @api.post("")
    def create(body: NewIn):
        files = imports.evaluation_files(body.source) if body.source else []
        code = [p for p in files if p.suffix.lower() == ".py"]
        for p in code:
            text_of(p.name, p.read_bytes())
        if code and not body.allow_code:
            raise Problem("This evaluation has code. Review it and allow it to add the evaluation.",
                          "Aquesta avaluació porta codi. Revisa'l i permet-lo per afegir l'avaluació.", 409)
        source = body.spec.get("data")
        if not body.source and source and not is_absolute(str(source)):
            raise Problem(f"Choose the data file, or write its absolute path. Only an {CODE} can do without.",
                          f"Tria el fitxer de dades o escriu-ne el camí absolut. Només un {CODE} en pot prescindir.", 422)
        with saving:
            out = evaluations.create(body.spec, files)
        if body.source:
            imports.delete(body.source)
        return out

    @api.post("/{eid}/duplicate")
    def duplicate(eid: str):
        with saving:
            return evaluations.duplicate(eid)

    @api.put("/{eid}")
    def update(eid: str, body: SpecIn):
        with saving:
            return evaluations.update(eid, body.spec)

    @api.delete("/{eid}")
    def delete(eid: str):
        with saving:
            evaluations.folder(eid)
            if models := used(eid):
                names = ", ".join(models)
                raise Problem(f"These models use this evaluation: {names}. Choose another one for them first.",
                              f"Aquests models fan servir aquesta avaluació: {names}. Abans tria'n una altra per a ells.", 409)
            evaluations.delete(eid)
        return {}

    @api.get("/{eid}/download")
    def download(eid: str, data: bool = False):
        folder = evaluations.folder(eid)
        temporary = Path(tempfile.mkdtemp(dir=folder.parent, prefix=".down-"))
        try:
            item = evaluations.show(eid)
            evaluations.pack(eid, temporary / "evaluation.zip", data)
        except OSError:
            shutil.rmtree(temporary, ignore_errors=True)
            raise Problem("The .zip could not be written. Check the free disk space.",
                          "No s'ha pogut escriure el .zip. Mira l'espai lliure del disc.", 507) from None
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        return FileResponse(temporary / "evaluation.zip", media_type="application/zip", filename=f"{slug(item['name'])}.zip",
                            background=BackgroundTask(shutil.rmtree, temporary, ignore_errors=True))

    return api
