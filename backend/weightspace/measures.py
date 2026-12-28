"""Measurements made after a version was saved, in `measures/<version>.json` next to it, since files of versions are never
rewritten to add them. A record holds what one network and evaluation gave ("current", until they change) or what was brought
from outside ("outside"), with the definitions of its metrics, so that it can still be shown later."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import matrices
from .adapters import Adapter
from .problem import Problem
from .results import check_metrics

OUTSIDE = "outside"
Record = dict[str, Any]  # {"key", "kind", "name", "created", "metrics", "evaluation": {split: Result}, "model_sha256"}


def key_of(measured_with: dict[str, str] | None) -> str:
    return f"{measured_with['network']}-{measured_with['evaluation']}" if measured_with else ""


def outside_key(name: str) -> str:
    return f"{OUTSIDE}-{hashlib.sha256(name.encode()).hexdigest()[:16]}"


def definitions(adapter: Adapter) -> list[dict[str, Any]]:
    """In both languages if the adapter can, as a record is read later."""
    return adapter.definitions() if hasattr(adapter, "definitions") else adapter.metrics()


def defined(adapter: Adapter, ids: list[str]) -> list[dict[str, Any]]:
    """Definitions for figures that came without them: those of the model for the ids it knows, plain ones for the rest."""
    if not ids:
        return []
    # Only what is already known: showing a model asks for this, and it must not run anything.
    have = adapter.known_definitions() if hasattr(adapter, "known_definitions") else adapter.metrics()
    known = {m["id"]: m for m in have}
    return [known.get(k) or check_metrics([{"id": k}])[0] for k in ids]


def file(folder: Path, vid: str) -> Path:
    return folder / "measures" / f"{vid}.json"


def size(folder: Path, vid: str) -> int:
    try:
        return file(folder, vid).stat().st_size
    except OSError:
        return 0


def _sound(r: Any) -> bool:
    return (isinstance(r, dict) and all(isinstance(r.get(k), str) for k in ("key", "kind", "name", "created"))
            and isinstance(r.get("evaluation"), dict)
            and all(isinstance(x, dict) and isinstance(x.get("metrics"), dict) for x in r["evaluation"].values())
            and isinstance(r.get("metrics"), list)
            and all(isinstance(m, dict) and {"id", "label", "unit"} <= set(m) for m in r["metrics"]))


def read(path: Path) -> tuple[list[Record], bool]:
    """The sound records, the oldest first, and whether that is all the file holds. OSError if it is there and cannot be read."""
    try:
        found = json.loads(path.read_text("utf-8"))
    except FileNotFoundError:
        return [], True
    except ValueError:
        return [], False
    if not isinstance(found, list):
        return [], False
    records = [r for r in found if _sound(r)]
    return records, len(records) == len(found)


def change(path: Path, edit: Callable[[list[Record]], list[Record]]) -> None:
    """Writes the records that `edit` gives from those there are. A damaged file is set aside, not written over."""
    try:
        records, whole = read(path)
        new = edit(records)
        path.parent.mkdir(exist_ok=True)
        if not whole:
            matrices.replace(path, path.with_suffix(".damaged"))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(new, ensure_ascii=False), "utf-8")
        matrices.replace(tmp, path)
    except OSError:
        raise Problem(f"The measurements could not be written in {path}. Check the folder and measure again.",
                      f"No s'han pogut escriure les mesures a {path}. Revisa la carpeta i torna a mesurar.", 409) from None


def merged(records: list[Record], new: Record) -> list[Record]:
    """With the splits of `new` in the record of its key and model, which becomes the newest."""
    same = [r for r in records if (r["key"], r.get("model_sha256")) == (new["key"], new["model_sha256"])]
    for old in same:
        ids = {m["id"] for m in new["metrics"]}
        new = {**new, "evaluation": {**old["evaluation"], **new["evaluation"]},
               "metrics": [*new["metrics"], *(m for m in old["metrics"] if m["id"] not in ids)]}
    return [*(r for r in records if r not in same), new]
