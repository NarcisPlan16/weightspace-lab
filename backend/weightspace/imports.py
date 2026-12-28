"""Models that arrive from the interface. Their files wait in a folder of their own until they are saved in the models folder."""
from __future__ import annotations

import csv
import errno
import os
import re
import shutil
import tempfile
import time
import uuid
import zipfile
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from starlette.concurrency import run_in_threadpool

from . import card as cards
from . import evaluations as library
from . import package, weights
from .adapters import load_model
from .generic import MAX_CARD, Generic, load_weights, own
from .i18n import tr
from .library import text_of
from .package import CHUNK, EVALUATION, RESERVE  # noqa: F401 (the tests of the disk)
from .problem import Problem

KEPT = 86400  # Seconds that an import that was left behind stays.
UNPACKED, UNPACKED_EVALUATION = ".unpacked", ".evaluation"
PLAIN_NAMES = ("weights", "model", "pytorch_model", "state_dict", "model_state_dict", "checkpoint")  # Which say nothing.


def _gone() -> Problem:
    return Problem("This import no longer exists. Choose the files again.",
                   "Aquesta importació ja no existeix. Torna a triar els fitxers.", 404)


def plain_name(name: str) -> str:
    """Only the name of a file, never a path, and of a kind that an import takes."""
    if not package.plain(name):
        raise Problem(f"“{name[:80]}” is not a valid file name.", f"«{name[:80]}» no és un nom de fitxer vàlid.", 422)
    if Path(name).suffix.lower() not in (*weights.SUFFIXES, ".toml", ".zip", ".py", ".npz", ".csv"):
        raise Problem(f"“{name[:80]}” cannot be imported. Choose a file of weights ({', '.join(weights.SUFFIXES)}), with its "
                      f"{cards.FILE} and .py files if it has them, or a .zip with all of it.",
                      f"«{name[:80]}» no es pot importar. Tria un fitxer de pesos ({', '.join(weights.SUFFIXES)}), amb el seu "
                      f"{cards.FILE} i els fitxers .py si en té, o un .zip amb tot.", 422)
    return name


def unzip(archive: Path, into: Path) -> None:
    """Takes out of a .zip the card, the weights, the code and the evaluation, alone or in one folder, and nothing else."""
    def rejected(name: str) -> Problem:
        return Problem(f"The .zip has something that does not belong to a model: {name[:80]}. It takes {cards.FILE}, one file of "
                       f"weights, its .py files and an {EVALUATION}/ folder, alone or inside one folder.",
                       f"El .zip porta una cosa que no és d'un model: {name[:80]}. Hi van {cards.FILE}, un fitxer de pesos, els "
                       f"seus fitxers .py i una carpeta {EVALUATION}/, sols o dins d'una carpeta.", 422)

    def missing() -> Problem:
        return Problem(f"The .zip must have {cards.FILE} and one file of weights, alone or inside one folder.",
                       f"El .zip ha de tenir {cards.FILE} i un fitxer de pesos, sols o dins d'una carpeta.", 422)

    with package.opened(archive) as z:
        all_of = package.entries(z, rejected)
        root = next((parts[:-1] for parts, _ in all_of if parts[-1] == cards.FILE), None)
        if root is None or len(root) > 1:
            for parts, info in all_of:  # What does not belong is the clearer thing to say.
                if len(parts) > 2 or not (parts[-1] == cards.FILE or Path(parts[-1]).suffix.lower() in weights.SUFFIXES):
                    raise rejected(info.filename)
            raise missing()
        found: dict[str, zipfile.ZipInfo] = {}
        for parts, info in all_of:
            rest, name = parts[len(root):], parts[-1]
            suffix = Path(name).suffix.lower()
            if parts[:len(root)] != root or not (len(rest) == 1 or len(rest) == 2 and rest[0] == EVALUATION):
                raise rejected(info.filename)
            if len(rest) == 1:
                fits = name == cards.FILE or suffix == ".py" or suffix in weights.SUFFIXES
            else:
                fits = name == library.FILE or suffix == ".py" or suffix in library.DATA
            most = MAX_CARD if name in (cards.FILE, library.FILE) or suffix == ".py" else None
            if not fits or not package.plain(name) or "/".join(rest).lower() in (x.lower() for x in found):
                raise rejected(info.filename)
            if most and info.file_size > most:
                raise Problem(f"{name} is too large.", f"{name} és massa gran.", 422)
            found["/".join(rest)] = info
        if sum("/" not in x and Path(x).suffix.lower() in weights.SUFFIXES for x in found) != 1:
            raise missing()
        if any(x.startswith(f"{EVALUATION}/") for x in found) and f"{EVALUATION}/{library.FILE}" not in found:
            raise Problem(f"{EVALUATION}/{library.FILE} is missing.", f"Falta {EVALUATION}/{library.FILE}.", 422)
        package.extract(z, found, into)


def _code(folder: Path) -> dict[str, str]:
    """The text of the code of a folder of files that arrived, its evaluation included."""
    out: dict[str, str] = {}
    for p in [*sorted(folder.glob("*.py")), *sorted(folder.glob(f"{EVALUATION}/*.py"))]:
        name = p.relative_to(folder).as_posix()
        with p.open("rb") as f:
            out[name] = text_of(name, f.read(MAX_CARD + 1))
    return out


class Imports:
    def __init__(self, data: Path, evaluations: library.Evaluations | None = None):
        self.root, self.models, self.versions = data / "imports", data / "models", data / "versions"
        self.evaluations = evaluations or library.Evaluations(data / "evaluations")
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
        package.room(folder, int(declared) if declared and declared.isdecimal() else 0)
        temporary = None
        try:
            fd, temporary = tempfile.mkstemp(dir=folder, prefix=".")
            with os.fdopen(fd, "wb") as f:
                unchecked = 0
                async for chunk in body:
                    unchecked += len(chunk)
                    if unchecked >= CHUNK:
                        package.room(folder, unchecked)
                        unchecked = 0
                    await run_in_threadpool(f.write, chunk)
            for unpacked in (UNPACKED, UNPACKED_EVALUATION):
                shutil.rmtree(folder / unpacked, ignore_errors=True)
            os.replace(temporary, folder / name)
        except OSError as e:
            if not folder.is_dir():
                raise _gone() from None
            if e.errno == errno.ENOSPC:
                raise package.full() from None
            raise Problem(f"“{name}” could not be saved.", f"No s'ha pogut desar «{name}».", 409) from None
        finally:
            if temporary:
                Path(temporary).unlink(missing_ok=True)
        return self.files(iid)

    def _unpacked(self, folder: Path, archive: Path, name: str, take: Callable[[Path, Path], None]) -> Path:
        """What `take` gets out of a .zip, once."""
        out = folder / name
        if not out.is_dir():
            temporary = Path(tempfile.mkdtemp(dir=folder, prefix="."))
            try:
                take(archive, temporary)
                try:
                    temporary.rename(out)
                except OSError:
                    if not out.is_dir():  # Otherwise another inspection got there first.
                        raise
            finally:
                shutil.rmtree(temporary, ignore_errors=True)
        return out

    def _arrived(self, iid: str) -> tuple[Path, list[str], bool]:
        """The folder of an import, the names of its files and whether it is a .zip, which comes on its own."""
        folder = self.folder(iid)
        names = [x["name"] for x in self.files(iid)]
        if not names:
            raise Problem("No file has arrived. Choose the files again.", "No ha arribat cap fitxer. Torna a triar els fitxers.", 422)
        packed = any(x.lower().endswith(".zip") for x in names)
        if packed and len(names) > 1:
            raise Problem("A .zip is imported on its own.", "Un .zip s'importa sol.", 422)
        if len({x.casefold() for x in names}) < len(names):
            raise Problem("Two files have names that differ only in capitals. Leave one.",
                          "Hi ha dos fitxers amb noms que només canvien en les majúscules. Deixa'n un.", 422)
        return folder, names, packed

    def _content(self, iid: str) -> tuple[Path, Path | None, str, Path]:
        """The file of weights of an import, its card if it brought one, what its name suggests and where its code is."""
        folder, names, packed = self._arrived(iid)
        if packed:
            out = self._unpacked(folder, folder / names[0], UNPACKED, unzip)
            return package.weights_in(out)[0], out / cards.FILE, Path(names[0]).stem, out
        found = [x for x in names if Path(x).suffix.lower() in weights.SUFFIXES]
        others = [x for x in names if x not in found and not x.lower().endswith(".py")]
        if len(found) != 1 or len(others) > 1 or (others and others[0] not in (cards.FILE, f"{Path(found[0]).stem}.toml")):
            raise Problem(f"Import one model at a time: one file of weights and, if you have it, its card, {cards.FILE}.",
                          f"Importa els models d'un en un: un fitxer de pesos i, si la tens, la seva fitxa, {cards.FILE}.", 422)
        return folder / found[0], folder / others[0] if others else None, Path(found[0]).stem, folder

    def _own(self, path: Path, source: Path) -> bool:
        mine = own(path)
        if mine and (any(source.glob("*.py")) or (source / EVALUATION).is_dir()):
            raise Problem("This model is of the application's own format, which takes no code nor evaluation: import its file alone.",
                          "Aquest model té un format propi de l'aplicació, que no porta codi ni avaluació: importa'n només el fitxer.", 422)
        return mine

    def inspect(self, iid: str) -> dict[str, Any]:
        """What has been understood of the files. Nothing is saved and no code runs."""
        path, card, stem, source = self._content(iid)
        mine = self._own(path, source)
        model = None if mine else Generic(load_weights(path), card or path.parent / cards.FILE, stem, path.suffix.lower())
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
        notes = [{"level": n["level"], "text": tr(n["en"], n["ca"])} for n in notes]
        if model and package.without_python(model.card) is not model.card:
            described["network"]["python"] = ""
            notes.append({"level": "info", "text": tr(
                "The card names a Python interpreter of another computer, which is left out. You can set yours in the card.",
                "La fitxa indica un intèrpret de Python d'un altre ordinador, que es descarta. Pots posar el teu a la fitxa.")})
        evaluation = None
        if (source / EVALUATION).is_dir():
            spec = library.read_folder(source / EVALUATION, f"{EVALUATION}/{library.FILE}")
            included = bool(spec["data"]) and (source / EVALUATION / spec["data"]).is_file()
            evaluation = {"name": spec["name"], "data": included}
            if spec["data"] and library.is_absolute(spec["data"]):
                notes.append({"level": "warning", "text": tr(f"The evaluation reads its data from this computer: {spec['data']}",
                                                             f"L'avaluació llegeix les dades d'aquest ordinador: {spec['data']}")})
            elif spec["data"] and not included:
                notes.append({"level": "warning", "text": tr(f"The package does not bring the data of its evaluation ({spec['data']}).",
                                                             f"El paquet no porta les dades de la seva avaluació ({spec['data']}).")})
        files = self.files(iid)
        return {"name": name, "exists": free != name, "free_name": free, "files": [x["name"] for x in files], "bytes": sum(x["bytes"] for x in files),
                "card": described, "structure": structure, "code": _code(source) or None, "evaluation": evaluation, "notes": notes}

    def save(self, iid: str, name: str, card: dict[str, Any] | None, lock, allow_code: bool = False) -> str:
        """Saves it as a new model: a 2D MLP as the file it is, and any other as a folder with its card and code."""
        path, brought, _, source = self._content(iid)
        name = package.check_name(self.models, self.versions, name)
        mine = self._own(path, source)
        code = _code(source)
        if code and not allow_code:
            raise Problem("This model has code. Review it and allow it to import the model.",
                          "Aquest model porta codi. Revisa'l i permet-lo per importar el model.", 409)
        added = None
        if mine:
            load_model(path)
        else:
            model = Generic(load_weights(path), brought or path.parent / cards.FILE, name, path.suffix.lower())
            text = model.text
            wanted = model.card if card is None else cards.from_dict(card)
            if wanted != model.card:  # Before anything is added.
                model.checked(wanted)
        self.models.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(dir=self.models, prefix=".import-"))
        try:
            if not mine:
                if (source / EVALUATION).is_dir():
                    eid, new = self.evaluations.add(source / EVALUATION)
                    added = eid if new else None
                    if wanted.evaluation in ("", model.card.evaluation):  # Unless the user chose another one.
                        wanted = replace(wanted, evaluation=eid)
                wanted = package.without_python(wanted)
                if wanted != model.card:
                    text = cards.write(model.checked(wanted))
                del model
            moved = temporary / path.name
            shutil.move(path, moved)
            try:
                if not mine:
                    (temporary / cards.FILE).write_text(text, "utf-8", newline="\n")
                    for p in source.glob("*.py"):
                        shutil.copyfile(p, temporary / p.name)
                with lock:
                    package.check_name(self.models, self.versions, name)
                    os.rename(moved if mine else temporary, self.models / (f"{name}.pt" if mine else name))
                added = None
            except BaseException:
                shutil.move(moved, path)
                raise
        except (OSError, UnicodeError) as e:
            if getattr(e, "errno", None) == errno.ENOSPC:
                raise package.full() from None
            raise Problem("The model could not be saved. Try again.", "No s'ha pogut desar el model. Torna-ho a provar.", 409) from None
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
            if added:  # The model was not saved: neither is what only it brought.
                self.evaluations.delete(added)
        shutil.rmtree(self.root / iid, ignore_errors=True)
        return name

    # Evaluations, whose files arrive the same way.

    def _evaluation_folder(self, iid: str) -> Path:
        folder, names, packed = self._arrived(iid)
        return self._unpacked(folder, folder / names[0], UNPACKED_EVALUATION, self.evaluations.unpack) if packed else folder

    def evaluation_files(self, iid: str) -> list[Path]:
        """Its code and data, and its evaluation.toml if it brought one."""
        folder = self._evaluation_folder(iid)
        out = sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith("."))
        for p in out:
            if p.name != library.FILE and p.suffix.lower() not in (".py", *library.DATA):
                raise Problem(f"“{p.name}” does not belong to an evaluation: {library.FILE}, .py files and a data file "
                              f"({', '.join(library.DATA)}), or a .zip with them.",
                              f"«{p.name}» no és d'una avaluació: {library.FILE}, fitxers .py i un fitxer de dades "
                              f"({', '.join(library.DATA)}), o un .zip amb tot.", 422)
        return out

    def inspect_evaluation(self, iid: str | None) -> dict[str, Any]:
        """What a new evaluation would be. Nothing is saved and no code runs. Without files, an empty one."""
        files = self.evaluation_files(iid) if iid else []
        code = {p.name: text_of(p.name, p.read_bytes()) for p in files if p.suffix.lower() == ".py"}
        data = [p for p in files if p.suffix.lower() in library.DATA]
        described = next((p for p in files if p.name == library.FILE), None)
        if described:
            spec = library.read_folder(described.parent)
        else:
            if len(data) > 1:
                raise Problem("Choose one data file.", "Tria un sol fitxer de dades.", 422)
            stem = " ".join(data[0].stem.split())[:80] if data else ""
            spec = {"format": 1, "name": stem, "description": "", "task": "", "data": data[0].name if data else "", "targets": [],
                    "seconds": library.SECONDS, "batch": library.BATCH, "options": {}, "endpoint": None}
        summary, notes = self._summary(data, spec)
        if spec["data"] and library.is_absolute(spec["data"]):
            notes.append({"level": "info", "text": tr(f"The data is read from: {spec['data']}", f"Les dades es llegeixen de: {spec['data']}")})
        elif spec["data"] and spec["data"] not in (p.name for p in data):
            notes.append({"level": "warning", "text": tr(f"The data file “{spec['data']}” has not arrived.",
                                                         f"No ha arribat el fitxer de dades «{spec['data']}».")})
        return {"name": spec["name"], "exists": self.evaluations.same(spec["name"]) if spec["name"] else None, "spec": spec,
                "files": [p.name for p in files], "code": code or None, "summary": summary, "notes": notes}

    @staticmethod
    def _summary(data: list[Path], spec: dict[str, Any]) -> tuple[dict[str, Any] | None, list[dict[str, str]]]:
        path = next((p for p in data if p.name == spec["data"]), None)
        if not path:
            return None, []
        columns = None
        if path.suffix.lower() == ".csv":  # So that the targets can be chosen among them.
            try:
                with path.open(encoding="utf-8-sig", newline="") as f:
                    columns = next(csv.reader(f), [])
            except (OSError, UnicodeError, csv.Error):
                pass
        try:
            from . import datasets
            found = datasets.Dataset(datasets.load(path, spec["targets"]))
            split = next(k for k, n in found.sizes.items() if n)
            one = found.take(split)
            summary = {"sizes": found.sizes, "inputs": list(one.x.shape[1:]),
                       "targets": None if one.y is None else list(one.y.shape[1:]), "columns": columns}
            return summary, [{"level": n["level"], "text": tr(n["en"], n["ca"])} for n in found.notes]
        except Problem as e:  # The columns still help to say which are the targets.
            empty = {"sizes": None, "inputs": None, "targets": None, "columns": columns}
            return empty if columns is not None else None, [{"level": "warning", "text": e.message}]
