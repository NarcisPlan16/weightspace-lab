"""A file of weights, any one that PyTorch or safetensors wrote. It is only read as tensors: no code of the file ever runs."""
from __future__ import annotations

import json
import os
import re
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .problem import Problem

State = dict[str, torch.Tensor]
SUFFIXES = (".pt", ".pth", ".safetensors")
MEMORIES = ("running_mean", "running_var", "num_batches_tracked")
# The keys that a checkpoint usually keeps its weights under, the best known first.
KEYS = ("state_dict", "model_state_dict", "model_state", "model", "net", "network", "weights", "params",
        "ema_state_dict", "ema", "model_ema")
NOT_WEIGHTS = ("optim", "sched", "scaler")
SPARE = 2**28  # How much more than the file its tensors may take, for those that repeat their values (`expand`).
_ORDER, _SHARED = "weightspace.order", "weightspace.shared"  # safetensors keeps neither, so they go in its metadata.
_LEGACY = b"\x80\x02\x8a\x0al\xfc\x9cF\xf9 j\xa8P\x19"  # The start of a file of `torch.save` before PyTorch 1.6.
_SAVE = "torch.save(model.state_dict(), \"weights.pt\")"

NOT_A_TENSOR = ("not a tensor", "no és un tensor")
OTHER_WEIGHTS = ("another set of weights", "un altre joc de pesos")


@dataclass
class Weights:
    state: State  # Every tensor once, in the order of the file, on the CPU.
    buffers: set[str] = field(default_factory=set)  # Internal memories: shown, never edited.
    shared: dict[str, list[str]] = field(default_factory=dict)  # The other names of a tensor.
    inside: str = ""  # The key the weights were under, such as "state_dict" or "model.state_dict".
    skipped: dict[str, tuple[str, str]] = field(default_factory=dict)  # Keys left out, and why, in English and Catalan.
    kept: State = field(default_factory=dict)  # Tensors that cannot be shown, to be written back as they were.
    order: list[str] = field(default_factory=list)  # Every name of `state`, `shared` and `kept`, as in the file.
    ordered: bool = True  # False if the format lost the order of the layers, and it follows their names.
    metadata: dict[str, str] = field(default_factory=dict)  # Of a safetensors file.


def _damaged() -> Problem:
    return Problem("The file is damaged, incomplete or not a file of weights. Save it or download it again.",
                   "El fitxer està malmès, incomplet o no és un fitxer de pesos. Torna'l a desar o a baixar.", 422)


def _needs_code() -> Problem:
    return Problem("This file holds more than tensors, such as a whole model, and opening it would run code. Save only the "
                   f"weights with {_SAVE} and open that file.",
                   "Aquest fitxer conté més que tensors, per exemple un model sencer, i obrir-lo executaria codi. Desa només "
                   f"els pesos amb {_SAVE} i obre aquell fitxer.", 422)


def _sharded() -> Problem:
    return Problem("This is the index of a model split into several files. Join them into one file of weights, for example "
                   f"by loading the whole model and saving it with {_SAVE}.",
                   "Això és l'índex d'un model repartit en diversos fitxers. Ajunta'ls en un sol fitxer de pesos, per exemple "
                   f"carregant el model sencer i desant-lo amb {_SAVE}.", 422)


def _load_torch(path: Path, size: int) -> Any:
    with path.open("rb") as f:
        head = f.read(len(_LEGACY))
    if head == _LEGACY:
        raise Problem("This file has the format of PyTorch before 1.6, which cannot be opened safely. Load it where you trust "
                      "it and save it again with torch.save.",
                      "Aquest fitxer té el format de PyTorch anterior a l'1.6, que no es pot obrir de manera segura. Carrega'l "
                      "on en tinguis confiança i torna'l a desar amb torch.save.", 422)
    with zipfile.ZipFile(path) as z:
        entries = z.infolist()
    if any(x.filename.endswith("/constants.pkl") or "/code/" in x.filename for x in entries):
        raise Problem(f"This is a TorchScript file, which holds code. Save only its weights with {_SAVE} and open that file.",
                      f"Això és un fitxer TorchScript, que conté codi. Desa'n només els pesos amb {_SAVE} i obre aquell "
                      "fitxer.", 422)
    # `torch.save` compresses nothing, so entries that are compressed or add up to more than the file are a trap.
    if any(x.compress_type != zipfile.ZIP_STORED for x in entries) or sum(x.file_size for x in entries) > size:
        raise _damaged()
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        if "Unsupported global" in str(e) or "Unsupported class" in str(e):
            raise _needs_code() from None
        raise


def _natural(name: str) -> tuple:
    """Numbers by their value, the weight before the bias and an encoder before its decoder."""
    prefix, _, role = name.rpartition(".")
    parts = []
    for part in prefix.split("."):
        words = re.split(r"(\d+)", part.replace("decoder", "encoder~"))
        parts.append(tuple(int(w) if i % 2 else w for i, w in enumerate(words)))
    return parts, ("weight", "bias").index(role) if role in ("weight", "bias") else 2, role


def _names(text: str | None) -> Any:
    try:
        return json.loads(text) if text else None
    except (ValueError, RecursionError):
        return None


def _load_safetensors(path: Path) -> tuple[State, dict[str, str], bool]:
    with safe_open(path, framework="pt", device="cpu") as f:
        metadata, keys = f.metadata() or {}, f.keys()
        order = _names(metadata.get(_ORDER))
        ordered = isinstance(order, list) and all(isinstance(x, str) for x in order)
        place = {k: i for i, k in enumerate(order)} if ordered else {}
        keys = sorted(keys, key=lambda k: (place.get(k, len(place)), _natural(k)))
        return {k: f.get_tensor(k) for k in keys}, metadata, ordered


def _holds(d: dict, least: int) -> bool:
    return any(isinstance(k, str) and isinstance(v, torch.Tensor) and v.ndim >= least for k, v in d.items())


def _candidates(d: dict, path: tuple = ()) -> list[tuple[tuple, dict]]:
    """The dictionaries with tensors, down to two keys deep, the likeliest to be the weights first."""
    def under(key: Any) -> list[tuple[tuple, dict]]:
        inner = d.get(key)
        return _candidates(inner, (*path, key)) if isinstance(inner, dict) and len(path) < 2 else []

    out = [c for key in KEYS for c in under(key)]
    if _holds(d, 0):
        out.append((path, d))
    return out + [c for key in d if key not in KEYS and not any(w in str(key).lower() for w in NOT_WEIGHTS) for c in under(key)]


def _find(blob: Any) -> tuple[dict, str, dict[str, tuple[str, str]]]:
    """The weights in what a file holds, the key they are under and what is left out around them."""
    if not isinstance(blob, dict):
        raise Problem(f"The file holds a single value or a list, not tensors with names. Save the weights with {_SAVE}.",
                      f"El fitxer conté un sol valor o una llista, no tensors amb nom. Desa els pesos amb {_SAVE}.", 422)
    if "weight_map" in blob:
        raise _sharded()
    found = _candidates(blob)
    if not found:
        raise Problem(f"There are no tensors in this file. Save the weights with {_SAVE}.",
                      f"En aquest fitxer no hi ha cap tensor. Desa els pesos amb {_SAVE}.", 422)
    # Lone numbers, such as a loss, do not make a set of weights.
    path, chosen = next((c for c in found if _holds(c[1], 1)), found[0])
    others = [p for p, d in found if p != path and _holds(d, 1)]
    skipped, level = {}, blob
    for depth, key in enumerate(path):
        for k in level:
            if k != key:
                at = (*path[:depth], k)
                weights = any(p[:len(at)] == at for p in others)
                skipped[".".join(map(str, at))] = OTHER_WEIGHTS if weights else NOT_A_TENSOR
        level = level[key]
    for p in others:
        if p[:len(path)] == path:  # Inside the chosen one.
            skipped[".".join(map(str, p[:len(path) + 1]))] = OTHER_WEIGHTS
    return chosen, ".".join(map(str, path)), skipped


def _unshowable(t: torch.Tensor) -> tuple[str, str] | None:
    if t.is_nested or t.layout != torch.strided:
        return "a sparse or nested tensor", "un tensor dispers o niat"
    if t.is_quantized:
        return "a quantized tensor", "un tensor quantitzat"
    if t.is_meta:
        return "a tensor without values", "un tensor sense valors"
    if t.is_complex():
        return "a tensor of complex numbers", "un tensor de nombres complexos"
    if not t.numel():
        return "an empty tensor", "un tensor buit"
    return None


def _collect(found: dict, size: int, out: Weights) -> None:
    seen: dict[tuple, str] = {}
    total = 0
    prefix = f"{out.inside}." if out.inside else ""
    for name, t in found.items():
        if not (isinstance(name, str) and name and isinstance(t, torch.Tensor)):
            out.skipped.setdefault(f"{prefix}{name}", NOT_A_TENSOR)
            continue
        out.order.append(name)
        reason = _unshowable(t)
        if reason:
            out.skipped[name], out.kept[name] = reason, t
            continue
        where = (t.untyped_storage().data_ptr(), t.storage_offset(), t.shape, t.stride(), t.dtype)
        if where in seen:
            out.shared.setdefault(seen[where], []).append(name)
            continue
        seen[where] = name
        nbytes = t.numel() * t.element_size()
        total += nbytes
        if total > size + SPARE:
            raise Problem("The shapes of the tensors are far larger than the file, so they are not opened.",
                          "Les formes dels tensors són molt més grans que el fitxer, i per això no s'obren.", 422)
        t = t.detach()
        if not t.is_contiguous() or t.untyped_storage().nbytes() != nbytes:  # A view: keep only its own values.
            t = t.clone(memory_format=torch.contiguous_format)
        out.state[name] = t
        if name.rsplit(".", 1)[-1] in MEMORIES or not t.is_floating_point():
            out.buffers.add(name)


def _aliases(out: Weights) -> None:
    """The tied tensors of a safetensors file: as `save_model` notes them, or written twice by `write`."""
    for name, first in out.metadata.items():
        if "." in name and name not in out.order and first in out.state:
            out.shared.setdefault(first, []).append(name)
            out.order.insert(out.order.index(first) + 1, name)
    tied = _names(out.metadata.get(_SHARED))
    for first, others in tied.items() if isinstance(tied, dict) else ():
        for name in others if isinstance(others, list) else ():
            a, b = out.state.get(first), out.state.get(name) if isinstance(name, str) else None
            if name != first and a is not None and b is not None and a.dtype == b.dtype and a.shape == b.shape \
                    and torch.equal(a, b):
                del out.state[name]
                out.buffers.discard(name)
                out.shared.setdefault(first, []).append(name)


def read(path: Path) -> Weights:
    path = Path(path)
    suffix = path.suffix.lower()
    if path.name.lower().endswith(".index.json"):
        raise _sharded()
    if suffix not in SUFFIXES:
        raise Problem(f"Only {', '.join(SUFFIXES)} files can be opened. A file of torch.save with another ending can be renamed "
                      "to .pt.", f"Només es poden obrir fitxers {', '.join(SUFFIXES)}. Un fitxer de torch.save amb una altra "
                      "extensió es pot reanomenar a .pt.", 422)
    try:
        size = path.stat().st_size
        if not size:
            raise Problem("The file is empty.", "El fitxer és buit.", 422)
        out = Weights({})
        if suffix == ".safetensors":
            found, out.metadata, out.ordered = _load_safetensors(path)
        else:
            found, out.inside, out.skipped = _find(_load_torch(path, size))
        _collect(found, size, out)
        _aliases(out)
    except Problem:
        raise
    except Exception:  # Whatever a broken file makes the loaders raise, which may name paths of the server.
        raise _damaged() from None
    if not out.state:
        raise Problem("There are no tensors that can be shown in this file: they are all empty, sparse or quantized.",
                      "En aquest fitxer no hi ha cap tensor que es pugui mostrar: tots són buits, dispersos o quantitzats.", 422)
    return out


def write(path: Path, weights: Weights, state: State) -> None:
    """Every name of the file that was read, with the values of `state`. Whole or nothing."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUFFIXES:
        raise ValueError(f"Weights cannot be written as {suffix!r}.")
    first = {other: name for name, others in weights.shared.items() for other in others}
    names = dict.fromkeys([*weights.order, *state, *first, *weights.kept])
    tensors = {n: weights.kept[n] if n in weights.kept else state[first.get(n, n)] for n in names}
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=suffix)
    os.close(fd)
    try:
        if suffix == ".safetensors":
            if any(t.is_nested or t.layout != torch.strided or t.is_quantized or t.is_meta for t in weights.kept.values()):
                raise Problem("safetensors cannot hold the sparse, quantized or empty-of-values tensors of this model. Save it "
                              "as .pt.", "safetensors no pot desar els tensors dispersos, quantitzats o sense valors d'aquest "
                              "model. Desa'l com a .pt.", 422)
            metadata = {k: v for k, v in weights.metadata.items() if k not in first and k not in (_ORDER, _SHARED)}
            if weights.ordered:
                metadata[_ORDER] = json.dumps(list(tensors))
            if weights.shared:
                metadata[_SHARED] = json.dumps(weights.shared)
            # Clones: safetensors takes no two tensors in the same memory, nor any that is not contiguous.
            save_file({n: t.detach().clone(memory_format=torch.contiguous_format) for n, t in tensors.items()}, temporary,
                      metadata=metadata or None)
        else:
            whole = {}  # One object for all the names of a tensor, so they stay tied.
            for name, t in tensors.items():
                key = first.get(name, name)
                if key not in whole:
                    t = t if name in weights.kept else t.detach()
                    view = name not in weights.kept and t.untyped_storage().nbytes() != t.numel() * t.element_size()
                    whole[key] = t.clone() if view else t
                tensors[name] = whole[key]
            torch.save(tensors, temporary)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
