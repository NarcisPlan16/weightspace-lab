"""Whole parameters proposed as a matrix. The values are in a file named by their digest, so a draft, a round and a
version can refer to them with a short text and the same matrix is written only once."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import torch

from .problem import Problem

KEPT = 8  # Matrices kept in memory.
HELD = 30 * 86400  # Seconds that the drafts of a page not opened again are protected.
_folders: list[Path] = []
_drafts: list[weakref.ref[Drafts]] = []
_recent: OrderedDict[str, torch.Tensor] = OrderedDict()
_lock = threading.Lock()


def register(folder: Path) -> None:
    """A folder to look in. What is found is checked against its digest, so it does not matter whose it is."""
    with _lock:
        if folder not in _folders:
            _folders.append(folder)


def digest(t: torch.Tensor) -> str:
    raw = t.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(f"{t.dtype} {list(t.shape)} ".encode() + raw).hexdigest()


def _remember(ref: str, t: torch.Tensor) -> None:
    with _lock:
        _recent[ref] = t
        _recent.move_to_end(ref)
        while len(_recent) > KEPT:
            _recent.popitem(last=False)


def hold(t: torch.Tensor) -> str:
    """Only for a moment, to try something without keeping it."""
    t = t.detach().clone()
    _remember(ref := digest(t), t)
    return ref


def write(folder: Path, ref: str, t: torch.Tensor) -> None:
    path = folder / f"{ref}.pt"
    if path.exists():
        return
    tmp = folder / f"{uuid.uuid4().hex}.tmp"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(t, tmp)
        os.replace(tmp, path)
    except (OSError, RuntimeError):  # PyTorch tells a full disk with the second one.
        _remove(tmp)
        raise Problem("A matrix could not be written to the disk. Check that there is space left.",
                      "No s'ha pogut escriure una matriu al disc. Comprova que hi quedi espai.", 507) from None


def _remove(path: Path) -> bool:
    try:
        path.unlink(missing_ok=True)
        return True
    except OSError:
        return False  # On Windows, one that is being read. It will go the next time.


class Drafts:
    """The matrices proposed and not saved in any version, of every model. Over `limit` bytes, those not used for longest are
    deleted, except the protected ones: what a page has in its drafts and what an iteration is working with.
    With `memory` they are not written, and they are lost when the application stops."""

    def __init__(self, root: Path, busy: Callable[[], set[str]] = set):
        self.folder, self.notes = root / "matrices", root / "held.json"
        self.busy, self.memory, self.limit = busy, False, None
        self.kept: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.lock = threading.RLock()
        try:
            self.held: dict[str, dict[str, Any]] = {
                str(k): {"refs": [str(r) for r in v["refs"]], "time": float(v["time"])}
                for k, v in json.loads(self.notes.read_text("utf-8")).items()}
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            self.held = {}
        register(self.folder)
        with _lock:
            _drafts.append(weakref.ref(self))

    def configure(self, memory: bool, limit: float | None) -> None:
        with self.lock:
            if not memory:  # What was only in memory is not lost by asking for more safety.
                while self.kept:
                    ref, t = next(iter(self.kept.items()))
                    write(self.folder, ref, t)
                    del self.kept[ref]
            self.memory, self.limit = memory, limit
            self.prune()

    def put(self, t: torch.Tensor) -> str:
        """Keeps a matrix. `prune` is for later, when the whole proposal is kept."""
        t = t.detach().clone()
        ref = digest(t)
        with self.lock:
            if self.memory:
                self.kept[ref] = t
                self.kept.move_to_end(ref)
            else:
                write(self.folder, ref, t)
                touch(self.folder / f"{ref}.pt")
        _remember(ref, t)
        return ref

    def find(self, ref: str) -> torch.Tensor | None:
        with self.lock:
            if ref in self.kept:
                self.kept.move_to_end(ref)
            return self.kept.get(ref)

    def drop(self, ref: str) -> None:
        """One that a version has now."""
        with self.lock:
            self.kept.pop(ref, None)
            _remove(self.folder / f"{ref}.pt")

    def hold(self, holder: str, refs: list[str]) -> None:
        """What a page has in its drafts, until it says otherwise or is not opened for a long time."""
        with self.lock:
            self.held.pop(holder, None)
            if refs:
                self.held[holder] = {"refs": sorted(set(refs)), "time": time.time()}
            tmp = self.notes.with_suffix(f".{uuid.uuid4().hex}.tmp")
            try:
                self.notes.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_text(json.dumps(self.held), "utf-8")
                os.replace(tmp, self.notes)
            except OSError:
                _remove(tmp)  # They are still protected until the application stops.

    def protected(self) -> set[str]:
        now = time.time()
        return self.busy() | {r for h in self.held.values() if now - h["time"] < HELD for r in h["refs"]}

    def _found(self) -> list[tuple[str, int, Path | None]]:
        """Every matrix with its bytes and its file, those not used for longest first."""
        files = []
        for path in self.folder.glob("*.pt") if self.folder.is_dir() else ():
            try:
                info = path.stat()
            except OSError:
                continue
            files.append((info.st_mtime_ns, path.stem, info.st_size, path))
        return [(ref, size, path) for _, ref, size, path in sorted(files)] + [
            (ref, t.nelement() * t.element_size(), None) for ref, t in self.kept.items()]

    def prune(self, keep: Iterable[str] = (), limit: float | None = -1) -> dict[str, int]:
        """Deletes until what is left fits. Returns what was deleted."""
        limit = self.limit if limit == -1 else limit
        out = {"count": 0, "bytes": 0}
        with self.lock:
            found = self._found()
            total = sum(size for _, size, _ in found)
            if limit is None or total <= limit:
                return out
            safe = self.protected() | set(keep)
            for ref, size, path in found:
                if total <= limit:
                    break
                if ref in safe:
                    continue
                if path is None:
                    del self.kept[ref]
                elif not _remove(path):
                    continue
                with _lock:
                    _recent.pop(ref, None)
                total -= size
                out = {"count": out["count"] + 1, "bytes": out["bytes"] + size}
        return out

    def usage(self) -> dict[str, int]:
        with self.lock:
            found, safe = self._found(), self.protected()
        loose = [size for ref, size, _ in found if ref not in safe]
        return {"count": len(found), "bytes": sum(size for _, size, _ in found), "memory": sum(size for _, size, path in found if path is None),
                "free_count": len(loose), "free_bytes": sum(loose)}


def touch(path: Path) -> None:
    try:
        os.utime(path)
    except OSError:
        pass


def refs_of(ops: Iterable[dict[str, Any]]) -> set[str]:
    return {o["ref"] for o in ops if o.get("ref")}


def load(ref: object) -> torch.Tensor:
    """The values. They must not be modified."""
    if isinstance(ref, str) and re.fullmatch(r"[0-9a-f]{64}", ref):
        with _lock:
            if ref in _recent:
                _recent.move_to_end(ref)
                return _recent[ref]
            folders, drafts = list(_folders), [d for w in _drafts if (d := w())]
        for d in drafts:
            if (t := d.find(ref)) is not None:
                return t
        for folder in folders:
            path = folder / f"{ref}.pt"
            try:
                t = torch.load(path, map_location="cpu", weights_only=True)
            except Exception:
                continue  # Not here, or damaged: there may be another copy.
            if isinstance(t, torch.Tensor) and digest(t) == ref:
                touch(path)
                _remember(ref, t)
                return t
    raise Problem("The values of this proposed matrix are no longer here. If it is from a round that was not saved, they were deleted "
                  "to free space or lost when the application stopped: ask for the proposal again. If it is from a saved version, "
                  "restore its “matrices” folder.",
                  "Els valors d'aquesta matriu proposada ja no hi són. Si és d'una ronda sense desar, es van esborrar per alliberar espai "
                  "o es van perdre en aturar l'aplicació: torna a demanar la proposta. Si és d'una versió desada, recupera'n la carpeta "
                  "«matrices».", 409)
