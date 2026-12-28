"""Models that arrive from the interface. Their files wait in a folder of their own until they are saved in the models folder."""
from __future__ import annotations

import errno
import lzma
import os
import re
import shutil
import tempfile
import time
import uuid
import zipfile
import zlib
from collections.abc import AsyncIterator
from pathlib import Path, PurePosixPath
from typing import Any

from starlette.concurrency import run_in_threadpool

from . import card as cards
from . import package, recognise, weights
from .generic import MAX_CARD, Generic, load_weights, own
from .adapters import load_model
from .i18n import num, tr
from .problem import Problem

KEPT = 86400  # Seconds that an import that was left behind stays.
RESERVE = 2**26  # Bytes of disk that are never filled.
CHUNK = 2**22
MOST_ENTRIES = 1000  # Of a .zip.
UNPACKED = ".unpacked"
PLAIN_NAMES = ("weights", "model", "pytorch_model", "state_dict", "model_state_dict", "checkpoint")  # Which say nothing.


def _gone() -> Problem:
    return Problem("This import no longer exists. Choose the files again.",
                   "Aquesta importació ja no existeix. Torna a triar els fitxers.", 404)


def _full() -> Problem:
    return Problem("There is not enough free disk space for this model.", "No hi ha prou espai lliure al disc per a aquest model.", 507)


def _not_yet(name: str) -> Problem:
    return Problem(f"“{name[:80]}” cannot be imported: code and evaluations will come in the next version. A model is a file of "
                   f"weights and, if you like, its card, {cards.FILE}.",
                   f"«{name[:80]}» no es pot importar: el codi i les avaluacions arribaran a la pròxima versió. Un model és un fitxer "
                   f"de pesos i, si vols, la seva fitxa, {cards.FILE}.", 422)


def _is_code(path: PurePosixPath) -> bool:
    parts = [x.lower() for x in path.parts]
    return path.suffix.lower() == ".py" or parts[-1] == "evaluation.toml" or any(x in ("evaluation", "evaluations") for x in parts)


def _room(folder: Path, size: int) -> None:
    if size > shutil.disk_usage(folder).free - RESERVE:
        raise _full()


def plain_name(name: str) -> str:
    """Only the name of a file, never a path, and of a kind that an import takes."""
    if (not name or len(name) > 200 or name.startswith(".") or name[-1] in " ." or re.search(r'[\x00-\x1f<>:"/\\|?*]', name)
            or name.split(".")[0].strip().lower() in package.RESERVED):
        raise Problem(f"“{name[:80]}” is not a valid file name.", f"«{name[:80]}» no és un nom de fitxer vàlid.", 422)
    if _is_code(PurePosixPath(name)):
        raise _not_yet(name)
    if Path(name).suffix.lower() not in (*weights.SUFFIXES, ".toml", ".zip"):
        raise Problem(f"“{name[:80]}” cannot be imported. Choose a file of weights ({', '.join(weights.SUFFIXES)}), with its "
                      f"{cards.FILE} if you have it, or a .zip with both.",
                      f"«{name[:80]}» no es pot importar. Tria un fitxer de pesos ({', '.join(weights.SUFFIXES)}), amb el seu "
                      f"{cards.FILE} si el tens, o un .zip amb tots dos.", 422)
    return name


def unzip(archive: Path, into: Path) -> None:
    """Takes out of a .zip the card and the weights, alone or in one folder, and nothing else."""
    def rejected(name: str) -> Problem:
        return Problem(f"The .zip has something that does not belong to a model: {name[:80]}. It takes {cards.FILE} and one file of "
                       "weights, alone or inside one folder.",
                       f"El .zip porta una cosa que no és d'un model: {name[:80]}. Hi van {cards.FILE} i un fitxer de pesos, sols o "
                       "dins d'una carpeta.", 422)

    try:
        with zipfile.ZipFile(archive) as z:
            if len(z.infolist()) > MOST_ENTRIES:
                raise Problem("The .zip has too many files.", "El .zip té massa fitxers.", 422)
            found: dict[str, zipfile.ZipInfo] = {}
            folders = set()
            for info in z.infolist():
                text = info.filename.replace("\\", "/")
                path = PurePosixPath(text)
                if path.is_absolute() or ".." in path.parts or ":" in text:
                    raise rejected(info.filename)
                if info.is_dir() or any(x.startswith(".") or x == "__MACOSX" for x in path.parts):
                    continue
                if _is_code(path):
                    raise _not_yet(info.filename)
                name = path.name
                wanted = name == cards.FILE or path.suffix.lower() in weights.SUFFIXES
                if not wanted or len(path.parts) > 2 or info.flag_bits & 1:
                    raise rejected(info.filename)
                plain_name(name)
                if name.lower() in (x.lower() for x in found):
                    raise rejected(info.filename)
                found[name] = info
                folders.add(path.parts[:-1])
            if len(folders) != 1 or len(found) != 2 or cards.FILE not in found:
                raise Problem(f"The .zip must have {cards.FILE} and one file of weights, alone or inside one folder.",
                              f"El .zip ha de tenir {cards.FILE} i un fitxer de pesos, sols o dins d'una carpeta.", 422)
            if found[cards.FILE].file_size > MAX_CARD:
                raise Problem(f"{cards.FILE} is too large.", f"{cards.FILE} és massa gran.", 422)
            _room(into, sum(x.file_size for x in found.values()))
            for name, info in found.items():
                left = info.file_size  # What it says it takes is not to be trusted.
                with z.open(info) as source, (into / name).open("wb") as target:
                    while chunk := source.read(CHUNK):
                        left -= len(chunk)
                        if left < 0:
                            raise zipfile.BadZipFile
                        _room(into, len(chunk))
                        target.write(chunk)
                if left:
                    raise zipfile.BadZipFile
    except OSError as e:
        if e.errno == errno.ENOSPC:
            raise _full() from None
        raise Problem("The .zip could not be read.", "No s'ha pogut llegir el .zip.", 422) from None
    except (zipfile.BadZipFile, zlib.error, lzma.LZMAError, RuntimeError, NotImplementedError, EOFError, ValueError):
        raise Problem("The .zip could not be read.", "No s'ha pogut llegir el .zip.", 422) from None


class Imports:
    def __init__(self, data: Path):
        self.root, self.models, self.versions = data / "imports", data / "models", data / "versions"
        # Nobody can go on with what another run of the application left.
        shutil.rmtree(self.root, ignore_errors=True)
        for left in self.models.glob(".import-*"):
            shutil.rmtree(left, ignore_errors=True)

    def create(self) -> str:
        for old in self.root.glob("*"):
            try:
                if time.time() - old.stat().st_mtime > KEPT:
                    shutil.rmtree(old)
            except OSError:
                continue
        iid = uuid.uuid4().hex
        (self.root / iid).mkdir(parents=True)
        return iid

    def folder(self, iid: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{32}", iid) or not (self.root / iid).is_dir():
            raise _gone()
        return self.root / iid

    def files(self, iid: str) -> list[dict[str, Any]]:
        return [{"name": p.name, "bytes": p.stat().st_size} for p in sorted(self.folder(iid).iterdir())
                if p.is_file() and not p.name.startswith(".")]

    def delete(self, iid: str) -> None:
        shutil.rmtree(self.folder(iid), ignore_errors=True)

    async def upload(self, iid: str, name: str, declared: str | None, body: AsyncIterator[bytes]) -> list[dict[str, Any]]:
        """Writes a file as it arrives. `declared` is its Content-Length."""
        folder, name = self.folder(iid), plain_name(name)
        _room(folder, int(declared) if declared and declared.isdecimal() else 0)
        temporary = None
        try:
            fd, temporary = tempfile.mkstemp(dir=folder, prefix=".")
            with os.fdopen(fd, "wb") as f:
                unchecked = 0
                async for chunk in body:
                    unchecked += len(chunk)
                    if unchecked >= CHUNK:
                        _room(folder, unchecked)
                        unchecked = 0
                    await run_in_threadpool(f.write, chunk)
            shutil.rmtree(folder / UNPACKED, ignore_errors=True)
            os.replace(temporary, folder / name)
        except OSError as e:
            if not folder.is_dir():
                raise _gone() from None
            if e.errno == errno.ENOSPC:
                raise _full() from None
            raise Problem(f"“{name}” could not be saved.", f"No s'ha pogut desar «{name}».", 409) from None
        finally:
            if temporary:
                Path(temporary).unlink(missing_ok=True)
        return self.files(iid)

    def _content(self, iid: str) -> tuple[Path, Path | None, str]:
        """The file of weights of an import, its card if it brought one and what its name suggests."""
        folder = self.folder(iid)
        names = [x["name"] for x in self.files(iid)]
        if not names:
            raise Problem("No file has arrived. Choose the files again.", "No ha arribat cap fitxer. Torna a triar els fitxers.", 422)
        if any(x.lower().endswith(".zip") for x in names):
            if len(names) > 1:
                raise Problem("A .zip is imported on its own.", "Un .zip s'importa sol.", 422)
            out = folder / UNPACKED
            if not out.is_dir():
                temporary = Path(tempfile.mkdtemp(dir=folder, prefix="."))
                try:
                    unzip(folder / names[0], temporary)
                    try:
                        temporary.rename(out)
                    except OSError:
                        if not out.is_dir():  # Otherwise another inspection got there first.
                            raise
                finally:
                    shutil.rmtree(temporary, ignore_errors=True)
            return package.weights_in(out)[0], out / cards.FILE, Path(names[0]).stem
        found = [x for x in names if Path(x).suffix.lower() in weights.SUFFIXES]
        others = [x for x in names if x not in found]
        if len(found) != 1 or len(others) > 1 or (others and others[0] not in (cards.FILE, f"{Path(found[0]).stem}.toml")):
            raise Problem(f"Import one model at a time: one file of weights and, if you have it, its card, {cards.FILE}.",
                          f"Importa els models d'un en un: un fitxer de pesos i, si la tens, la seva fitxa, {cards.FILE}.", 422)
        return folder / found[0], folder / others[0] if others else None, Path(found[0]).stem

    def inspect(self, iid: str) -> dict[str, Any]:
        """What has been understood of the files. Nothing is saved."""
        path, card, stem = self._content(iid)
        model = Generic(load_weights(path), card or path.parent / cards.FILE, stem, path.suffix.lower()) if not own(path) else None
        if model and card and not model.damaged and stem.lower() in PLAIN_NAMES:
            stem = model.card.name
        name = package.as_name(stem)
        free = package.free_name(self.models, self.versions, name)
        if model:
            if not card:  # The recognised card is named after the file.
                model.card.name = name
            described, notes = model.described()
            structure = model.structure()
        else:
            a = load_model(path)
            described, notes, structure = None, [], a.structure()
        files = self.files(iid)
        return {"name": name, "exists": free != name, "free_name": free, "files": [x["name"] for x in files], "bytes": sum(x["bytes"] for x in files),
                "card": described, "structure": structure,
                "notes": [{"level": n["level"], "text": tr(n["en"], n["ca"])} for n in notes]}

    def save(self, iid: str, name: str, card: dict[str, Any] | None, lock) -> str:
        """Saves it as a new model: a 2D MLP as the file it is, and any other as a folder with its card."""
        path, brought, _ = self._content(iid)
        name = package.check_name(self.models, self.versions, name)
        mine = own(path)
        if mine:
            load_model(path)
        else:
            model = Generic(load_weights(path), brought or path.parent / cards.FILE, name, path.suffix.lower())
            text = model.text
            if card is not None and (wanted := cards.from_dict(card)) != model.card:
                text = cards.write(model.checked(wanted))
            del model
        self.models.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(dir=self.models, prefix=".import-"))
        try:
            moved = temporary / path.name
            shutil.move(path, moved)
            try:
                if not mine:
                    (temporary / cards.FILE).write_text(text, "utf-8", newline="\n")
                with lock:
                    package.check_name(self.models, self.versions, name)
                    os.rename(moved if mine else temporary, self.models / (f"{name}.pt" if mine else name))
            except BaseException:
                shutil.move(moved, path)
                raise
        except (OSError, UnicodeError) as e:
            if getattr(e, "errno", None) == errno.ENOSPC:
                raise _full() from None
            raise Problem("The model could not be saved. Try again.", "No s'ha pogut desar el model. Torna-ho a provar.", 409) from None
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
        shutil.rmtree(self.root / iid, ignore_errors=True)
        return name
