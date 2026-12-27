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
HELD = 30 * 86400  # Seconds that the stored drafts of a browser that does not come back are protected.
OPEN = 86400  # The same for an open page, which says it is there every few minutes unless the computer sleeps.
LEASE = 120  # Seconds that a new matrix has to reach a draft, or an evaluated one to be saved.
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


def read(folder: Path, ref: str) -> torch.Tensor | None:
    """What a file has, if it is there and whole."""
    try:
        t = torch.load(folder / f"{ref}.pt", map_location="cpu", weights_only=True)
    except Exception:
        return None
    return t if isinstance(t, torch.Tensor) and digest(t) == ref else None


def write(folder: Path, ref: str, t: torch.Tensor) -> None:
    """Leaves a whole copy in the folder. A damaged one that was there is replaced."""
    path = folder / f"{ref}.pt"
    if path.exists() and read(folder, ref) is not None:
        return
    tmp = folder / f"{uuid.uuid4().hex}.tmp"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with open(tmp, "wb") as f:
            torch.save(t, f)
            f.flush()
            os.fsync(f.fileno())
        replace(tmp, path)
    except (OSError, RuntimeError):  # PyTorch tells a full disk with the second one.
        _remove(tmp)
        raise Problem("A matrix could not be written to the disk. Check that there is space left.",
                      "No s'ha pogut escriure una matriu al disc. Comprova que hi quedi espai.", 507) from None


def replace(tmp: Path, path: Path) -> None:
    """On Windows it fails while another program, such as an antivirus, looks at the file. It does not take long."""
    for wait in (0.05, 0.2, 0.5, None):
        try:
            return os.replace(tmp, path)
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


def remove(path: Path) -> None:
    """Like `replace`: on Windows, a file that somebody is reading can be deleted a moment later."""
    for wait in (0.05, 0.2, 0.5, None):
        try:
            return path.unlink(missing_ok=True)
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


def _remove(path: Path) -> bool:
    try:
        path.unlink(missing_ok=True)
        return True
    except OSError:
        return False  # On Windows, one that is being read. It will go the next time.


class Drafts:
    """The matrices proposed and not saved in any version, of every model. Over `limit` bytes, those not used for longest are
    deleted, except the protected ones. A matrix is protected by its holders (the drafts of a page or of a browser, and the last
    iteration of each model), which are written so that a restart does not forget them, and by a short lease until one has it.
    With `memory` they are not written, and they are lost when the application stops."""

    def __init__(self, root: Path):
        self.folder, self.notes = root / "matrices", root / "held.json"
        self.memory, self.limit = False, None
        self.kept: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.leases: dict[str, float] = {}
        self.notes_of: dict[str, dict[str, Any]] = {}
        self.lock = threading.RLock()
        self.held: dict[str, dict[str, Any]] = {}
        # With damaged notes nobody knows what the pages use. They get a day to say so.
        self.blind = 0.0
        try:
            self.held = {str(k): {"refs": [str(r) for r in v["refs"]], "until": float(v["until"]), "turn": int(v["turn"])}
                         for k, v in json.loads(self.notes.read_text("utf-8")).items()}
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            if self.notes.exists():
                self.blind = time.monotonic() + OPEN
            self.lease([p.stem for p in self.folder.glob("*.pt")] if self.folder.is_dir() else [], OPEN)
        register(self.folder)
        with _lock:
            _drafts.append(weakref.ref(self))

    def configure(self, memory: bool, limit: float | None) -> None:
        """Deletes nothing: that is for `prune`."""
        with self.lock:
            if not memory:  # What was only in memory is not lost by asking for more safety.
                while self.kept:
                    ref, t = next(iter(self.kept.items()))
                    write(self.folder, ref, t)
                    del self.kept[ref]
            self.memory, self.limit = memory, limit

    def put(self, t: torch.Tensor, note: dict[str, Any] | None = None) -> str:
        """`note` says where it is from, only to tell the user."""
        t = t.detach().clone()
        ref = digest(t)
        with self.lock:
            if self.memory:
                self.kept[ref] = t
                self.kept.move_to_end(ref)
            else:
                write(self.folder, ref, t)
                touch(self.folder / f"{ref}.pt")
                if note:
                    try:
                        (self.folder / f"{ref}.json").write_text(json.dumps({**note, "shape": list(t.shape)}), "utf-8")
                    except OSError:
                        pass
            self.notes_of[ref] = {**(note or {}), "shape": list(t.shape)}
            self.lease([ref])
        _remember(ref, t)
        return ref

    def find(self, ref: str) -> torch.Tensor | None:
        """One in memory. In any case it counts as used now."""
        with self.lock:
            if ref in self.kept:
                self.kept.move_to_end(ref)
                return self.kept[ref]
        touch(self.folder / f"{ref}.pt")
        return None

    def lease(self, refs: Iterable[str], seconds: float | None = None) -> None:
        """Protects them for a while, or until the next lease if it is infinite."""
        with self.lock:
            now = time.monotonic()
            self.leases = {r: end for r, end in self.leases.items() if end > now}
            self.leases.update(dict.fromkeys(refs, now + (LEASE if seconds is None else seconds)))

    def drop(self, ref: str) -> None:
        """One that a version has now."""
        with self.lock:
            self.kept.pop(ref, None)
            self._delete(self.folder / f"{ref}.pt")

    def is_blind(self) -> bool:
        return self.blind > time.monotonic()

    def take(self, ref: str, folder: Path) -> None:
        """One that no version of that folder needs any more. If a draft uses it, it waits here again; if not, it goes.
        One that cannot be deleted now is found again the next time."""
        with self.lock:
            if ref in self.protected() and (t := read(folder, ref)) is not None:
                self.put(t)
            elif not (self.folder / f"{ref}.pt").exists():
                with _lock:
                    _recent.pop(ref, None)
            try:
                remove(folder / f"{ref}.pt")
            except OSError:
                pass

    def hold(self, holder: str, refs: Iterable[str], seconds: float = HELD, turn: int = 0) -> None:
        """What `holder` has now, in place of what it had."""
        self.hold_all({holder: (refs, seconds)}, turn)

    def hold_all(self, holders: dict[str, tuple[Iterable[str], float]], turn: int = 0) -> None:
        """Several at once. `turn` is of the first one, a page: if a later message of it is already here, this one is ignored."""
        first = next(iter(holders))
        with self.lock:
            now = time.time()
            self.held = {k: v for k, v in self.held.items() if v["until"] > now}
            if turn < self.held.get(first, {"turn": 0})["turn"]:
                return
            for holder, (refs, seconds) in holders.items():
                refs = sorted(set(refs))
                mine = turn if holder == first else 0
                if refs or mine:
                    self.held[holder] = {"refs": refs, "until": now + seconds, "turn": mine}
                else:
                    self.held.pop(holder, None)
                for r in refs:  # It is in safe hands: it can go as soon as they let go.
                    if self.leases.get(r, 0) != float("inf"):
                        self.leases.pop(r, None)
            tmp = self.notes.with_suffix(f".{uuid.uuid4().hex}.tmp")
            try:
                self.notes.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_text(json.dumps(self.held), "utf-8")
                replace(tmp, self.notes)
            except OSError:
                _remove(tmp)
                raise Problem("The list of matrices in use could not be written.", "No s'ha pogut escriure la llista de matrius en ús.", 507) from None

    def protected(self) -> set[str]:
        now, tick = time.time(), time.monotonic()
        with self.lock:
            return {r for h in self.held.values() if h["until"] > now for r in h["refs"]} | {r for r, end in self.leases.items() if end > tick}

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

    def prune(self, limit: float | None = -1) -> dict[str, int]:
        """Deletes until what is left fits. Returns what was deleted."""
        limit = self.limit if limit == -1 else limit
        out = {"count": 0, "bytes": 0}
        with self.lock:
            found = self._found()
            total = sum(size for _, size, _ in found)
            if limit is None or total <= limit:
                return out
            safe = self.protected()
            for ref, size, path in found:
                if total <= limit:
                    break
                if ref in safe:
                    continue
                if path is None:
                    del self.kept[ref]
                elif not self._delete(path):
                    continue
                with _lock:
                    _recent.pop(ref, None)
                total -= size
                out = {"count": out["count"] + 1, "bytes": out["bytes"] + size}
        return out

    def _delete(self, path: Path) -> bool:
        gone = _remove(path)
        if gone:
            self.notes_of.pop(path.stem, None)
            _remove(path.with_suffix(".json"))
        return gone

    def items(self, running: Callable[[str], bool]) -> list[dict[str, Any]]:
        """Each one with where it is from and why it cannot be deleted now, if so. `running(model)`: it has an iteration in progress."""
        out = []
        with self.lock:
            now, tick = time.time(), time.monotonic()
            holders = {k: set(h["refs"]) for k, h in self.held.items() if h["until"] > now}
            for ref, size, path in self._found():
                if ref not in self.notes_of:
                    try:
                        self.notes_of[ref] = dict(json.loads((self.folder / f"{ref}.json").read_text("utf-8")))
                    except (OSError, ValueError, TypeError):
                        self.notes_of[ref] = {}
                mine = [k for k, refs in holders.items() if ref in refs]
                locked = ("draft" if any(not k.startswith("run ") for k in mine)
                          else "running" if any(k.startswith("run ") and running(k[4:]) for k in mine)
                          else "new" if self.leases.get(ref, 0) > tick else None)
                out.append({"model": "", "param": "", "shape": None, **self.notes_of[ref], "id": ref, "bytes": size, "memory": path is None,
                            "time": path.stat().st_mtime if path else None, "last_run": any(k.startswith("run ") for k in mine), "locked": locked})
        return out

    def delete(self, refs: Iterable[str], running: Callable[[str], bool]) -> dict[str, int]:
        """Those chosen by hand. The ones of an iteration that ended can go too."""
        wanted, out = set(refs), {"count": 0, "bytes": 0}
        with self.lock:
            for x in self.items(running):
                if x["id"] not in wanted or x["locked"]:
                    continue
                if x["memory"]:
                    del self.kept[x["id"]]
                elif not self._delete(self.folder / f"{x['id']}.pt"):
                    continue
                with _lock:
                    _recent.pop(x["id"], None)
                out = {"count": out["count"] + 1, "bytes": out["bytes"] + x["bytes"]}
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
            folders, drafts, found = list(_folders), [d for w in _drafts if (d := w())], _recent.get(ref)
            if found is not None:
                _recent.move_to_end(ref)
        for d in drafts:
            t = d.find(ref)
            found = t if found is None else found
        if found is not None:
            return found
        for folder in folders:
            if (t := read(folder, ref)) is not None:
                _remember(ref, t)
                return t
    raise Problem("The values of this proposed matrix are no longer here. If it is from a round that was not saved, they were deleted "
                  "to free space or lost when the application stopped: ask for the proposal again. If it is from a saved version, "
                  "restore its “matrices” folder.",
                  "Els valors d'aquesta matriu proposada ja no hi són. Si és d'una ronda sense desar, es van esborrar per alliberar espai "
                  "o es van perdre en aturar l'aplicació: torna a demanar la proposta. Si és d'una versió desada, recupera'n la carpeta "
                  "«matrices».", 409)
