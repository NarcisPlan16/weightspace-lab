"""The evaluations there are, each in a folder of `data/evaluations`: `evaluation.toml` and, as it needs them, a file of data
and code. Here they are read, written and copied; nothing is measured and none of their code runs."""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import threading
import tomllib
import unicodedata
import uuid
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any
from urllib.parse import urlsplit

from . import card as cards
from . import package
from .library import text_of
from .problem import Problem, near

FILE = "evaluation.toml"
CODE = "evaluation.py"
TASKS = ("classification", "regression", "reconstruction")
DATA = (".npz", ".csv", ".pt")
SECONDS, BATCH = 600, 1024
KEYS = ("format", "name", "description", "task", "data", "targets", "seconds", "batch", "options", "endpoint")
MAX_SPEC = 1_000_000  # Bytes.
Key = tuple[str | int, ...]
_HIDDEN = shutil.ignore_patterns(".*", "__pycache__")


def is_absolute(data: str) -> bool:
    """On either system: an evaluation may come from the other one."""
    return PurePosixPath(data).is_absolute() or PureWindowsPath(data).is_absolute()


def located(folder: Path, data: str) -> Path:
    return Path(data) if is_absolute(data) else folder / data


def _check(data: dict[str, Any], code: bool, wrong: Callable[[Key, str, str], Problem]) -> dict[str, Any]:
    """The spec with every default. `code` says whether there is an evaluation.py; `wrong` says where a mistake is."""
    def table(found: dict[str, Any], path: Key, keys: tuple[str, ...]) -> None:
        for k in found:
            if k not in keys:
                en, ca = near(k, keys)
                raise wrong((*path, k), f"there is no key “{k}”.{en}", f"no hi ha cap clau «{k}».{ca}")

    def fail(key: str, en: str, ca: str) -> Problem:
        return wrong((key,), f"“{key}” {en}.", f"«{key}» {ca}.")

    def text(key: str) -> str:
        value = data.get(key, "")
        if not isinstance(value, str):
            raise fail(key, "must be a text", "ha de ser un text")
        return value

    table(data, (), KEYS)
    if data.get("format", 1) != 1 or isinstance(data.get("format", 1), bool):
        raise fail("format", "must be 1: this evaluation is of a newer version", "ha de ser 1: aquesta avaluació és d'una versió més nova")
    name = " ".join(text("name").split())
    if not name or len(name) > 80:
        raise fail("name", "must have 1 to 80 characters", "ha de tenir entre 1 i 80 caràcters")
    description, task, source = text("description"), text("task"), text("data")
    if task and task not in TASKS:
        en, ca = near(task, TASKS)
        raise wrong(("task",), f"“task” cannot be “{task}”.{en}", f"«task» no pot ser «{task}».{ca}")
    if source:
        if not (is_absolute(source) or package.plain(source)) or "\0" in source:
            raise fail("data", "must be the name of a file of its folder or an absolute path",
                       "ha de ser el nom d'un fitxer de la seva carpeta o un camí absolut")
        if PureWindowsPath(source).suffix.lower() not in DATA:
            raise fail("data", f"must be a {', '.join(DATA)} file", f"ha de ser un fitxer {', '.join(DATA)}")
    targets = data.get("targets", [])
    if not (isinstance(targets, list) and all(isinstance(x, str) and x for x in targets)):
        raise fail("targets", "must be a list of column names", "ha de ser una llista de noms de columnes")
    if targets and not source.lower().endswith(".csv"):
        raise fail("targets", "is only for a .csv file", "només és per a un fitxer .csv")
    seconds, batch = data.get("seconds", SECONDS), data.get("batch", BATCH)
    if type(seconds) not in (int, float) or not 0 < seconds <= 10**7:
        raise fail("seconds", "must be a number of seconds above 0", "ha de ser un nombre de segons més gran que 0")
    if type(batch) is not int or not 0 < batch <= 10**6:
        raise fail("batch", "must be a whole number from 1 to 1000000", "ha de ser un nombre enter entre 1 i 1000000")

    options = data.get("options", {})
    if not isinstance(options, dict):
        raise fail("options", "must be a table", "ha de ser una taula")

    def value(x: Any, path: Key, deep: int = 0) -> None:
        if isinstance(x, (str, bool, int)) or isinstance(x, float) and math.isfinite(x):
            return
        if deep < 8 and isinstance(x, list):
            for n, y in enumerate(x):
                value(y, (*path, n), deep + 1)
        elif deep < 8 and isinstance(x, dict):
            for k, y in x.items():
                value(y, (*path, k), deep + 1)
        else:
            key = ".".join(map(str, path))
            what = "a date" if isinstance(x, (datetime.date, datetime.time)) else "this value"
            raise wrong(path, f"“{key}” cannot be {what}: texts, finite numbers, true or false, lists and tables.",
                        f"«{key}» no pot ser {'una data' if what == 'a date' else 'aquest valor'}: textos, números finits, "
                        "true o false, llistes i taules.")

    value(options, ("options",))
    if not code and "threshold" in options and type(options["threshold"]) not in (int, float):
        raise wrong(("options", "threshold"), "“options.threshold” must be a number.", "«options.threshold» ha de ser un número.")

    endpoint = data.get("endpoint")
    if endpoint is not None:
        if not isinstance(endpoint, dict):
            raise fail("endpoint", "must be a table", "ha de ser una taula")
        table(endpoint, ("endpoint",), ("url", "key_env"))
        url, key_env = endpoint.get("url", ""), endpoint.get("key_env", "")
        try:
            parts = urlsplit(url)
            fine = parts.scheme in ("http", "https") and parts.hostname and not (parts.username or parts.password
                                                                              or parts.query or parts.fragment)
            fine = fine and parts.port != 0 and not re.search(r"\s", url)
        except (ValueError, TypeError, AttributeError):
            fine = False
        if not fine:
            raise wrong(("endpoint", "url"), "“endpoint.url” must be an address such as http://localhost:9000, without a user, "
                        "password or “?”.", "«endpoint.url» ha de ser una adreça com http://localhost:9000, sense usuari, "
                        "contrasenya ni «?».")
        if not isinstance(key_env, str) or key_env and not re.fullmatch(r"[A-Za-z_]\w*", key_env, re.ASCII):
            raise wrong(("endpoint", "key_env"), "“endpoint.key_env” is the name of a key in .secrets, not the key: letters, "
                        "digits and _.", "«endpoint.key_env» és el nom d'una clau de .secrets, no la clau: lletres, xifres i _.")
        for key, given in (("task", task), ("data", source)):
            if given:
                raise fail(key, "is not for an endpoint: the server has its own", "no és per a un endpoint: el servidor ja té el seu")
        if code:
            raise wrong(("endpoint",), f"an endpoint takes no {CODE}.", f"un endpoint no porta {CODE}.")
        endpoint = {"url": url.rstrip("/"), "key_env": key_env}
    elif not code:
        if not task:
            raise fail("task", f"is missing: without {CODE} it says what is measured", f"falta: sense {CODE} diu què es mesura")
        if not source:
            raise fail("data", f"is missing: only an {CODE} can load the data itself",
                       f"falta: només un {CODE} pot carregar les dades pel seu compte")
    return {"format": 1, "name": name, "description": description, "task": task, "data": source, "targets": targets,
            "seconds": seconds, "batch": batch, "options": options, "endpoint": endpoint}


def read(text: str, code: bool, file: str = FILE) -> dict[str, Any]:
    """The checked spec of the text of an evaluation.toml. Errors name the line."""
    def wrong_at(line: int, en: str, ca: str) -> Problem:
        return Problem(f"{file}, line {line}: {en}", f"{file}, línia {line}: {ca}", 422)

    toml = text.removeprefix("\ufeff").replace("\r\n", "\n")
    try:
        data = tomllib.loads(toml)
    except (tomllib.TOMLDecodeError, RecursionError) as e:
        where = re.search(r" \(at (?:line (\d+), column \d+|end of document)\)$", str(e))
        detail = str(e)[:where.start()] if where else str(e)
        line = int(where[1]) if where and where[1] else toml.rstrip().count("\n") + 1
        raise wrong_at(line, f"this is not valid TOML ({detail}).", f"això no és TOML vàlid ({detail}).") from None
    at = cards._lines(toml)

    def wrong(path: Key, en: str, ca: str) -> Problem:
        while path and path not in at:
            path = path[:-1]
        return wrong_at(at.get(path, 1), en, ca)

    return _check(data, code, wrong)


def from_dict(data: Any, code: bool) -> dict[str, Any]:
    """A spec that arrives as JSON, checked like one of a file. What is empty is the default."""
    def wrong(path: Key, en: str, ca: str) -> Problem:
        return Problem(f"Evaluation: {en}", f"Avaluació: {ca}", 422)

    if not isinstance(data, dict):
        raise wrong((), "it must be a table.", "ha de ser una taula.")
    data = {k: v for k, v in data.items() if v not in (None, "", [], {})}
    if isinstance(data.get("endpoint"), dict):
        data["endpoint"] = {k: v for k, v in data["endpoint"].items() if v not in (None, "")}
    return _check(data, code, wrong)


def _key(k: str) -> str:
    return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else cards._text(k)


def _value(x: Any) -> str:
    if isinstance(x, str):
        return cards._text(x)
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, list):
        return f"[{', '.join(map(_value, x))}]"
    if isinstance(x, dict):
        return "{" + ", ".join(f"{_key(k)} = {_value(v)}" for k, v in x.items()) + "}"
    return repr(x)


def write(spec: dict[str, Any]) -> str:
    """The text of a checked spec, without what is left at its default."""
    defaults = {"description": "", "task": "", "data": "", "targets": [], "seconds": SECONDS, "batch": BATCH}
    out = ["format = 1", f"name = {_value(spec['name'])}"]
    out += [f"{k} = {_value(spec[k])}" for k, default in defaults.items() if spec[k] != default]
    for table in ("options", "endpoint"):
        if spec[table]:
            out += ["", f"[{table}]", *(f"{_key(k)} = {_value(v)}" for k, v in spec[table].items() if table == "options" or v)]
    return "\n".join(out) + "\n"


def slug(name: str) -> str:
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    out = re.sub(r"[^a-z0-9]+", "-", plain).strip("-")[:50].strip("-") or "evaluation"
    return f"{out}-1" if out in package.RESERVED else out


def files_of(folder: Path) -> list[Path]:
    """Its files, without hidden ones nor what Python leaves nor, in a folder called `cache`, what its code does."""
    found = (p for p in folder.rglob("*") if p.is_file())
    return sorted(p for p in found if not any(x.startswith(".") or x in ("__pycache__", "cache") for x in p.relative_to(folder).parts))


def read_folder(folder: Path, file: str = FILE) -> dict[str, Any]:
    try:
        with open(folder / FILE, "rb") as f:
            text = text_of(file, f.read(MAX_SPEC + 1))
    except FileNotFoundError:
        raise Problem(f"{file} is missing.", f"Falta {file}.", 422) from None
    except OSError:
        raise Problem(f"{file} could not be read.", f"No s'ha pogut llegir {file}.", 422) from None
    return read(text, (folder / CODE).is_file(), file)


def _missing(path: Path) -> Problem:
    return Problem(f"The data file was not found: {path}. Choose the data again (“data”) or put the file there.",
                   f"No s'ha trobat el fitxer de dades: {path}. Torna a triar les dades («data») o posa-hi el fitxer.", 422)


def _not_saved() -> Problem:
    return Problem("The evaluation could not be saved. Close its files if they are open in another program and try again.",
                   "No s'ha pogut desar l'avaluació. Tanca'n els fitxers si els tens oberts en un altre programa i torna-ho a provar.", 409)


class Evaluations:
    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.RLock()
        self._hashes: dict[tuple[str, int, int], str] = {}
        for left in root.glob(".*-*"):  # Of a run that was cut short.
            if left.name.startswith((".new-", ".gone-", ".down-")):
                shutil.rmtree(left, ignore_errors=True)

    def ids(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and p.name[0] not in "._")

    def folder(self, id: str) -> Path:
        if id not in self.ids():
            raise Problem(f"There is no evaluation “{id}”. Choose another one.", f"No hi ha cap avaluació «{id}». Tria'n una altra.", 404)
        return self.root / id

    def spec(self, id: str) -> tuple[dict[str, Any], Path]:
        """Read again each time, as its files may be open in an editor."""
        folder = self.folder(id)
        with self.lock:
            return read_folder(folder), folder

    def show(self, id: str) -> dict[str, Any]:
        folder = self.folder(id)
        out = {"id": id, "name": id, "description": "", "task": "", "kind": "python" if (folder / CODE).is_file() else "builtin",
               "data": None, "bytes": 0, "path": str(folder), "spec": {}, "error": None}
        try:
            files = files_of(folder)
            out["bytes"] = sum(p.stat().st_size for p in files)
            spec = self.spec(id)[0]
            out |= {k: spec[k] for k in ("name", "description", "task")}
            out |= {"spec": spec, "data": spec["data"] or None, "kind": "endpoint" if spec["endpoint"] else out["kind"]}
            if spec["data"]:
                path = located(folder, spec["data"])
                if not path.is_file():
                    raise _missing(path)
                if is_absolute(spec["data"]):
                    out["bytes"] += path.stat().st_size
        except Problem as e:
            out["error"] = e.message
        except OSError:
            out["error"] = _not_saved().message
        return out

    def list(self) -> list[dict[str, Any]]:
        return [self.show(id) for id in self.ids()]

    def _digest(self, path: Path) -> str:
        """Of the content of a file, read once while its size and date do not change: data may be large."""
        try:
            found = path.stat()
            key = (str(path), found.st_size, found.st_mtime_ns)
            if key not in self._hashes:
                with open(path, "rb") as f:
                    self._hashes[key] = hashlib.file_digest(f, "sha256").hexdigest()
            return self._hashes[key]
        except OSError:
            raise _missing(path) from None

    def _recipe(self, spec: dict[str, Any], folder: Path) -> dict[str, Any]:
        """What decides the figures, but for the content of the data."""
        if spec["endpoint"]:
            return {"url": spec["endpoint"]["url"]}
        code = {p.relative_to(folder).as_posix(): p.read_bytes().replace(b"\r\n", b"\n").decode("utf-8", "replace")
                for p in files_of(folder) if p.suffix.lower() == ".py"}
        return {"task": spec["task"], "targets": spec["targets"], "options": spec["options"], "code": code}

    def _fingerprint(self, spec: dict[str, Any], folder: Path) -> str:
        value = self._recipe(spec, folder)
        if not spec["endpoint"]:
            paths = [located(folder, spec["data"])] if spec["data"] else []
            if value["code"]:  # It may read any file of its folder, in any format.
                paths += [p for p in files_of(folder) if p.name != FILE and p.suffix.lower() != ".py" and p not in paths]
            value["data"] = [self._digest(p) for p in paths]
        return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]

    def fingerprint(self, id: str) -> str:
        spec, folder = self.spec(id)
        return self._fingerprint(spec, folder)

    def same(self, name: str) -> str | None:
        """The id of the evaluation with this name."""
        return next((x["id"] for x in self.list() if x["name"].casefold() == name.casefold()), None)

    def free_name(self, name: str) -> str:
        taken = {x["name"].casefold() for x in self.list()}
        if name.casefold() not in taken:
            return name
        stem = re.sub(r" \d+$", "", name)[:70]
        return next(x for n in range(2, 10_000) if (x := f"{stem} {n}").casefold() not in taken)

    def free_id(self, name: str) -> str:
        """A folder that does not exist, not even with other capitals: some disks do not tell them apart."""
        taken = {p.name.casefold() for p in self.root.iterdir()} if self.root.is_dir() else set()
        stem = slug(name)
        return next(x for n in range(1, 10_000) if (x := stem if n == 1 else f"{stem}-{n}") not in taken)

    def _unused(self, name: str, but: str | None = None) -> None:
        if (found := self.same(name)) and found != but:
            raise Problem(f"There is already an evaluation called “{name}”. Choose another name.",
                          f"Ja hi ha una avaluació que es diu «{name}». Tria un altre nom.", 409)

    def _make(self, name: str, fill: Callable[[Path], None]) -> str:
        """A new folder, whole or not at all."""
        with self.lock:
            temporary = None
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                temporary = Path(tempfile.mkdtemp(dir=self.root, prefix=".new-"))
                fill(temporary)
                id = self.free_id(name)
                os.rename(temporary, self.root / id)
                return id
            except (OSError, shutil.Error) as e:
                if "[Errno 28]" in str(e):
                    raise package.full() from None
                raise _not_saved() from None
            finally:
                if temporary:
                    shutil.rmtree(temporary, ignore_errors=True)

    def _new(self, spec: dict[str, Any], files: list[Path]) -> str:
        def fill(folder: Path) -> None:
            package.room(folder, sum(p.stat().st_size for p in files))
            for p in files:
                try:  # What arrives is deleted afterwards: a second name for it takes no time nor room.
                    os.link(p, folder / p.name)
                except OSError:
                    shutil.copyfile(p, folder / p.name)
            (folder / FILE).write_text(write(spec), "utf-8", newline="\n")

        return self._make(spec["name"], fill)

    def create(self, spec: dict[str, Any], files: list[Path]) -> dict[str, Any]:
        """`files` are its code and its data, which are copied."""
        files = [p for p in files if p.name != FILE]
        spec = from_dict(spec, any(p.name == CODE for p in files))
        names = [p.name.casefold() for p in files]
        for p in files:
            if not package.plain(p.name) or names.count(p.name.casefold()) > 1 or p.suffix.lower() not in (".py", *DATA):
                raise Problem(f"“{p.name[:80]}” cannot be part of this evaluation.",
                              f"«{p.name[:80]}» no pot formar part d'aquesta avaluació.", 422)
        files = [p for p in files if p.suffix.lower() == ".py" or p.name == spec["data"] or not spec["data"] and not spec["endpoint"]]
        if spec["data"] and not is_absolute(spec["data"]) and spec["data"] not in (p.name for p in files):
            raise Problem(f"The data file “{spec['data']}” has not arrived. Choose it too.",
                          f"No ha arribat el fitxer de dades «{spec['data']}». Tria'l també.", 422)
        with self.lock:
            self._unused(spec["name"])
            return self.show(self._new(spec, files))

    def _replace_spec(self, folder: Path, spec: dict[str, Any]) -> None:
        temporary = None
        try:
            raw = write(spec).encode("utf-8")
            fd, temporary = tempfile.mkstemp(dir=folder, prefix=".", suffix=".tmp")
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
            os.replace(temporary, folder / FILE)
        except UnicodeError:
            raise Problem("The evaluation has characters that cannot be saved.", "L'avaluació té caràcters que no es poden desar.", 422) from None
        except OSError:
            raise _not_saved() from None
        finally:
            if temporary:
                Path(temporary).unlink(missing_ok=True)

    def update(self, id: str, spec: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            folder = self.folder(id)
            spec = from_dict(spec, (folder / CODE).is_file())
            self._unused(spec["name"], id)
            try:
                unchanged = read_folder(folder) == spec  # The file keeps its comments.
            except Problem:
                unchanged = False
            if not unchanged:
                self._replace_spec(folder, spec)
            return self.show(id)

    def duplicate(self, id: str) -> dict[str, Any]:
        with self.lock:
            now, folder = self.show(id), self.folder(id)
            name = self.free_name(now["name"])

            def fill(copy: Path) -> None:
                package.room(copy, sum(p.stat().st_size for p in files_of(folder)))
                shutil.copytree(folder, copy, ignore=_HIDDEN, dirs_exist_ok=True)
                if now["spec"]:  # One with errors is copied as it is.
                    self._replace_spec(copy, now["spec"] | {"name": name})

            return self.show(self._make(name, fill))

    def delete(self, id: str) -> None:
        with self.lock:
            folder, aside = self.folder(id), self.root / f".gone-{uuid.uuid4().hex}"
            try:
                os.rename(folder, aside)  # Whole or nothing: one of its files may be open.
            except OSError:
                raise Problem("The evaluation could not be deleted. Close its files and try again.",
                              "No s'ha pogut eliminar l'avaluació. Tanca'n els fitxers i torna-ho a provar.", 409) from None
        shutil.rmtree(aside, ignore_errors=True)

    def add_to(self, z: zipfile.ZipFile, id: str, data: bool, prefix: str = "") -> None:
        """Its description and code in a .zip and, only if asked, the file of its data."""
        spec, folder = self.spec(id)
        source = located(folder, spec["data"]) if spec["data"] and data else None
        if source and not source.is_file():
            raise _missing(source)
        if is_absolute(spec["data"]):  # A path of this computer never leaves it: only the name of the file.
            spec = spec | {"data": PureWindowsPath(spec["data"]).name}
            z.writestr(prefix + FILE, write(spec))
        else:
            z.write(folder / FILE, prefix + FILE)
        for p in sorted(folder.glob("*.py")):
            if p.is_file() and not p.name.startswith("."):
                z.write(p, prefix + p.name, zipfile.ZIP_DEFLATED)
        if source:
            z.write(source, prefix + source.name)

    def pack(self, id: str, path: Path, data: bool) -> None:
        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
            self.add_to(z, id, data)

    def unpack(self, archive: Path, into: Path) -> None:
        """Takes out of the .zip of an evaluation its files, alone or in one folder, and nothing else."""
        def rejected(name: str) -> Problem:
            return Problem(f"The .zip has something that does not belong to an evaluation: {name[:80]}. It takes {FILE}, .py files "
                           "and one file of data, alone or inside one folder.",
                           f"El .zip porta una cosa que no és d'una avaluació: {name[:80]}. Hi van {FILE}, fitxers .py i un fitxer "
                           "de dades, sols o dins d'una carpeta.", 422)

        with package.opened(archive) as z:
            all_of = package.entries(z, rejected)
            root = next((parts[:-1] for parts, _ in all_of if parts[-1] == FILE), None)
            if root is None or len(root) > 1:
                raise Problem(f"The .zip must have {FILE}, alone or inside one folder.",
                              f"El .zip ha de tenir {FILE}, sol o dins d'una carpeta.", 422)
            found: dict[str, zipfile.ZipInfo] = {}
            for parts, info in all_of:
                name = parts[-1]
                suffix = PurePosixPath(name).suffix.lower()
                text = name == FILE or suffix == ".py"
                if (parts[:-1] != root or not (text or suffix in DATA) or not package.plain(name)
                        or name.lower() in (x.lower() for x in found) or text and info.file_size > MAX_SPEC):
                    raise rejected(info.filename)
                found[name] = info
            package.extract(z, found, into)

    def add(self, folder: Path) -> tuple[str, bool]:
        """The evaluation of a folder that arrived: the one there already is if it measures the same, or a new one.
        Returns its id and whether it is new."""
        spec = read_folder(folder, f"{package.EVALUATION}/{FILE}")
        files = [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in (".py", *DATA)]
        brought = not spec["data"] or is_absolute(spec["data"]) or (folder / spec["data"]).is_file()
        with self.lock:
            for other in sorted(self.list(), key=lambda x: bool(x["error"])):  # Those that can measure first.
                if not other["spec"]:
                    continue
                try:
                    there = self.folder(other["id"])
                    if brought:
                        equal = self._fingerprint(other["spec"], there) == self._fingerprint(spec, folder)
                    else:  # Without its data there is only the rest, and the names, to know it by.
                        equal = (self._recipe(other["spec"], there) == self._recipe(spec, folder) and other["name"] == spec["name"]
                                 and PureWindowsPath(other["data"] or "").name == PureWindowsPath(spec["data"]).name)
                except (Problem, OSError):
                    continue
                if equal:
                    return other["id"], False
            return self._new(spec | {"name": self.free_name(spec["name"])}, files), True
