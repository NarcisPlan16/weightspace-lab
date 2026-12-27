"""What takes space and can be deleted by hand: the log of proposals, the saved versions and the unsaved matrices."""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .matrices import LEASE

NEW = "new"  # It has just arrived, and the page may not have said yet that it uses it.
DRAFT = "draft"
RUNNING = "running"


def seal(p: dict[str, Any]) -> str:
    """Tells a proposal from the others, to know which versions keep a copy of it."""
    return hashlib.sha256(json.dumps([p.get("created"), p.get("sent"), p.get("reply")]).encode()).hexdigest()


class Log:
    """The proposals, one per file. `lock_of(item)` says why one cannot be deleted now, or None."""

    def __init__(self, folder: Path, lock_of: Callable[[dict[str, Any]], str | None], lock: threading.Lock):
        self.folder, self.lock_of, self.lock = folder, lock_of, lock
        self.known: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}

    def items(self) -> list[dict[str, Any]]:
        """The oldest first. Each file is read only once while it does not change."""
        out = []
        for path in self.folder.glob("*.json") if self.folder.is_dir() else ():
            if not re.fullmatch(r"[0-9a-f]{32}", path.stem):
                continue
            try:
                info = path.stat()
                mark = (info.st_mtime_ns, info.st_size)
                if self.known.get(path.stem, (None,))[0] != mark:
                    p = json.loads(path.read_text("utf-8"))
                    self.known[path.stem] = mark, {
                        "id": path.stem, "model": p.get("model_name", ""), "provider": p.get("provider", ""), "llm": p.get("model", ""),
                        "mode": p.get("mode", "weights"), "goal": str(p.get("goal", ""))[:300], "created": p.get("created"),
                        "error": bool(p.get("error")), "seal": seal(p)}
            except (OSError, ValueError, AttributeError):
                # A damaged one can also be deleted.
                self.known[path.stem] = (0, 0), {"id": path.stem, "model": "", "provider": "", "llm": "", "mode": "weights", "goal": "",
                                                 "created": None, "error": True, "seal": ""}
                try:
                    info = path.stat()
                except OSError:
                    continue
            item = {**self.known[path.stem][1], "bytes": info.st_size, "time": info.st_mtime}
            out.append({**item, "locked": NEW if 0 <= time.time() - info.st_mtime < LEASE else self.lock_of(item)})
        return sorted(out, key=lambda x: (x["time"], x["id"]))

    def delete(self, ids: list[str]) -> dict[str, int]:
        """Those that are locked, or that Windows does not let go, stay."""
        out, wanted = {"count": 0, "bytes": 0}, set(ids)
        with self.lock:
            for x in self.items():
                if x["id"] in wanted and not x["locked"]:
                    try:
                        (self.folder / f"{x['id']}.json").unlink()
                    except OSError:
                        continue
                    self.known.pop(x["id"], None)
                    out = {"count": out["count"] + 1, "bytes": out["bytes"] + x["bytes"]}
        return out

    def prune(self, limit: float | None) -> None:
        """Deletes the oldest until the rest fits."""
        if limit is None:
            return
        total = 0
        for path in self.folder.glob("*.json") if self.folder.is_dir() else ():
            try:
                total += path.stat().st_size
            except OSError:
                continue
        if total <= limit:
            return
        ids = []
        for x in self.items():
            if total <= limit:
                break
            if not x["locked"]:
                ids.append(x["id"])
                total -= x["bytes"]
        self.delete(ids)
