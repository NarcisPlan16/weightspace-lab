"""The models of the models folder: where each one is, what it may be called and the package that takes one elsewhere.

A model is a file of weights, `NAME.pt|.pth|.safetensors`, whose card may be beside it in `NAME.toml`, or a folder `NAME/` with
`model.toml` and one file of weights. Hidden ones are not models: they are being written."""
from __future__ import annotations

import errno
import lzma
import os
import re
import shutil
import stat
import tempfile
import zipfile
import zlib
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import count
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from . import card, weights
from .problem import Problem

if TYPE_CHECKING:
    from .evaluations import Evaluations

NAME = re.compile(r"\w[\w .\-]{0,59}")
RESERVED = {"con", "prn", "aux", "nul", *(f"{k}{i}" for k in ("com", "lpt") for i in "123456789¹²³")}
RESERVE = 2**26  # Bytes of disk that are never filled.
CHUNK = 2**22
MOST_ENTRIES = 1000  # Of a .zip.
EVALUATION = "evaluation"  # The folder of a package that holds its evaluation.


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


def full() -> Problem:
    return Problem("There is not enough free disk space.", "No hi ha prou espai lliure al disc.", 507)


def room(folder: Path, size: int) -> None:
    if size > shutil.disk_usage(folder).free - RESERVE:
        raise full()


def plain(name: str) -> bool:
    """Whether it is the name of a file, never a path, that every system takes."""
    return bool(name and len(name) <= 200 and not name.startswith(".") and name[-1] not in " ."
                and not re.search(r'[\x00-\x1f<>:"/\\|?*]', name) and name.split(".")[0].strip().lower() not in RESERVED)


@contextmanager
def opened(archive: Path) -> Iterator[zipfile.ZipFile]:
    """A .zip that arrived, whose damage is told as such."""
    unreadable = Problem("The .zip could not be read.", "No s'ha pogut llegir el .zip.", 422)
    try:
        with zipfile.ZipFile(archive) as z:
            if len(z.infolist()) > MOST_ENTRIES:
                raise Problem("The .zip has too many files.", "El .zip té massa fitxers.", 422)
            yield z
    except OSError as e:
        raise (full() if e.errno == errno.ENOSPC else unreadable) from None
    except (zipfile.BadZipFile, zlib.error, lzma.LZMAError, RuntimeError, NotImplementedError, EOFError, ValueError):
        raise unreadable from None


def entries(z: zipfile.ZipFile, rejected: Callable[[str], Problem]) -> list[tuple[tuple[str, ...], zipfile.ZipInfo]]:
    """The files of a .zip by the parts of their path. No path may climb out, and nothing may be a link or encrypted."""
    out = []
    for info in z.infolist():
        text = info.filename.replace("\\", "/")
        path = PurePosixPath(text)
        if path.is_absolute() or ".." in path.parts or ":" in text or stat.S_ISLNK(info.external_attr >> 16):
            raise rejected(info.filename)
        if info.is_dir() or any(x.startswith(".") or x in ("__MACOSX", "__pycache__") for x in path.parts):
            continue
        if info.flag_bits & 1:
            raise rejected(info.filename)
        out.append((path.parts, info))
    return out


def extract(z: zipfile.ZipFile, wanted: Mapping[str, zipfile.ZipInfo], into: Path) -> None:
    """Writes each entry under its name in `into`. What it says it takes is not to be trusted."""
    room(into, sum(x.file_size for x in wanted.values()))
    for name, info in wanted.items():
        (into / name).parent.mkdir(exist_ok=True)
        left = info.file_size
        with z.open(info) as source, (into / name).open("wb") as target:
            while chunk := source.read(CHUNK):
                left -= len(chunk)
                if left < 0:
                    raise zipfile.BadZipFile
                room(into, len(chunk))
                target.write(chunk)
        if left:
            raise zipfile.BadZipFile


def code_of(folder: Path) -> dict[str, Path]:
    """The .py files of a model folder, which go in its package."""
    return {p.name: p for p in sorted(folder.glob("*.py")) if p.is_file() and not p.name.startswith(".")}


def without_python(found: card.Card) -> card.Card:
    """The card without its interpreter, which is a path of one computer: it does not travel. The same one if it had none."""
    if not getattr(found.network, "python", ""):
        return found
    return replace(found, network=replace(found.network, python=""))


def pack(path: Path, found: weights.Weights, state: weights.State, text: str, suffix: str, code: Mapping[str, Path] = {},
         evaluation: tuple[Evaluations, str, bool] | None = None) -> None:
    """A .zip with the card, the weights in the format of the original file, the code and, as `evaluation/`, the evaluation
    (its library, id and whether its data goes too). It is written to disk as it goes."""
    try:
        said = card.read(text)
        if (kept := without_python(said)) is not said:
            text = card.write(kept)
    except Problem:
        pass  # A card that cannot be read goes as it is.
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        written = Path(folder, f"weights{'.safetensors' if suffix == '.safetensors' else '.pt'}")
        weights.write(written, found, state)
        with zipfile.ZipFile(Path(folder, "package.zip"), "w", zipfile.ZIP_STORED) as z:  # Weights hardly compress.
            z.writestr(card.FILE, text)
            z.write(written, written.name)
            for name, source in code.items():
                z.write(source, name)
            if evaluation:
                library, id, data = evaluation
                library.add_to(z, id, data, f"{EVALUATION}/")
        written.unlink()
        shutil.move(os.path.join(folder, "package.zip"), path)
