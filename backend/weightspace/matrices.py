"""Whole parameters proposed as a matrix. The values are in a file named by their digest, so a draft, a round and a
version can refer to them with a short text and the same matrix is written only once."""
from __future__ import annotations

import hashlib
import os
import re
import threading
import uuid
from collections import OrderedDict
from pathlib import Path

import torch

from .problem import Problem

KEPT = 8  # Matrices kept in memory.
_folders: list[Path] = []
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


def save(folder: Path | None, t: torch.Tensor) -> str:
    """Without a folder it is only kept in memory."""
    t = t.detach().clone()
    ref = digest(t)
    if folder is None:
        _remember(ref, t)
        return ref
    path = folder / f"{ref}.pt"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f"{uuid.uuid4().hex}.tmp"
        torch.save(t, tmp)
        os.replace(tmp, path)
    _remember(ref, t)
    return ref


def load(ref: object) -> torch.Tensor:
    """The values. They must not be modified."""
    if isinstance(ref, str) and re.fullmatch(r"[0-9a-f]{64}", ref):
        with _lock:
            if ref in _recent:
                _recent.move_to_end(ref)
                return _recent[ref]
            folders = list(_folders)
        for folder in folders:
            try:
                t = torch.load(folder / f"{ref}.pt", map_location="cpu", weights_only=True)
            except FileNotFoundError:
                continue
            except Exception:
                break
            if isinstance(t, torch.Tensor) and digest(t) == ref:
                _remember(ref, t)
                return t
    raise Problem("The values of a proposed matrix are missing. Restore the “matrices” folder next to the versions, "
                  "or ask for the proposal again.",
                  "Falten els valors d'una matriu proposada. Recupera la carpeta «matrices» del costat de les versions, "
                  "o torna a demanar la proposta.", 409)
