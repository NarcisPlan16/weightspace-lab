"""The models of the models folder: where each one is, what it may be called and the package that takes one elsewhere.

A model is a file of weights, `NAME.pt|.pth|.safetensors`, whose card may be beside it in `NAME.toml`, or a folder `NAME/` with
`model.toml` and one file of weights. Hidden ones are not models: they are being written."""
from __future__ import annotations

import os
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from itertools import count
from pathlib import Path

from . import card, weights
from .problem import Problem

NAME = re.compile(r"\w[\w .\-]{0,59}")
RESERVED = {"con", "prn", "aux", "nul", *(f"{k}{i}" for k in ("com", "lpt") for i in "123456789¹²³")}


@dataclass(frozen=True)
class Entry:
    path: Path  # The file of weights, or the folder.
    card: Path

    def weights(self) -> Path:
        if not self.path.is_dir():
            return self.path
        found = weights_in(self.path)
        if len(found) != 1:
            raise Problem(f"The folder “{self.path.name}” must have one file of weights ({', '.join(weights.SUFFIXES)}) beside "
                          f"{card.FILE}, and it has {len(found)}.",
                          f"La carpeta «{self.path.name}» ha de tenir un fitxer de pesos ({', '.join(weights.SUFFIXES)}) al costat "
                          f"de {card.FILE}, i en té {len(found)}.", 422)
        return found[0]


def is_weights(path: Path) -> bool:
    return path.suffix.lower() in weights.SUFFIXES and not path.name.startswith(".") and path.is_file()


def weights_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if is_weights(p))


def scan(models: Path) -> dict[str, Entry]:
    """Every model by its name. When two would have the same one, the later ones get their whole file name: first the files,
    by their ending in the order of `SUFFIXES`, and then the folders, so that none hides another."""
    if not models.is_dir():
        return {}
    files, folders = [], []
    for p in models.iterdir():
        if is_weights(p):
            files.append(p)
        elif not p.name.startswith(".") and (p / card.FILE).is_file():
            folders.append(p)
    files.sort(key=lambda p: (weights.SUFFIXES.index(p.suffix.lower()), p.name))
    out: dict[str, Entry] = {}
    taken: set[str] = set()  # Some disks do not tell capitals apart, and the versions are kept by name.
    for p in [*files, *sorted(folders)]:
        folder = p.is_dir()
        names = [p.name if folder else p.stem, p.name, *(f"{p.name} ({n})" for n in range(2, len(files) + len(folders) + 2))]
        name = next(x for x in names if x.casefold() not in taken)
        taken.add(name.casefold())
        out[name] = Entry(p, p / card.FILE if folder else models / f"{name}.toml")
    return out


def check_name(models: Path, versions: Path, name: str) -> str:
    """The name of a new model, which never replaces one: it may be saved as `NAME.pt` or as the folder `NAME/`."""
    name = name.strip(" ")
    if not NAME.fullmatch(name) or name[-1] == "." or name.split(".")[0].strip().lower() in RESERVED:
        raise Problem("The name must be 1 to 60 letters, digits, spaces, dots or hyphens, and cannot start or end with a dot.",
                      "El nom ha de tenir entre 1 i 60 lletres, xifres, espais, punts o guions, i no pot començar ni acabar amb un punt.", 422)
    there = {p.name.casefold() for p in models.iterdir()} if models.is_dir() else set()
    if name.casefold() in {x.casefold() for x in scan(models)} or {name.casefold(), f"{name}.pt".casefold()} & there:
        raise Problem(f"There is already a model called “{name}”. Choose another name.",
                      f"Ja hi ha un model que es diu «{name}». Tria un altre nom.", 409)
    if any((versions / name).glob("v*.json")):
        raise Problem(f"There are saved versions of another model that was called “{name}”. Choose another name.",
                      f"Hi ha versions desades d'un altre model que es deia «{name}». Tria un altre nom.", 409)
    return name


def as_name(text: str) -> str:
    """The closest name to a text that a model can have."""
    out = re.sub(r"^\W+|[ .\-]+$", "", re.sub(r"[^\w .\-]+", "-", text)[:60]) or "model"
    return f"{out} 1" if out.split(".")[0].strip().lower() in RESERVED else out


def free_name(models: Path, versions: Path, name: str) -> str:
    for n in count(1):
        wanted = name if n == 1 else f"{name[:54].rstrip(' .-')} {n}"
        try:
            return check_name(models, versions, wanted)
        except Problem:
            continue


def pack(path: Path, found: weights.Weights, state: weights.State, text: str, suffix: str) -> None:
    """A .zip with the card and the weights, in the format of the original file. It is written to disk as it goes."""
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        written = Path(folder, f"weights{'.safetensors' if suffix == '.safetensors' else '.pt'}")
        weights.write(written, found, state)
        with zipfile.ZipFile(Path(folder, "package.zip"), "w", zipfile.ZIP_STORED) as z:  # Weights hardly compress.
            z.writestr(card.FILE, text)
            z.write(written, written.name)
        written.unlink()
        shutil.move(os.path.join(folder, "package.zip"), path)
