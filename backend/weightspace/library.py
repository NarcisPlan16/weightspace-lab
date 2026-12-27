"""The protocols there are: the default one, which comes with the application, and the user's, each in its folder."""
from __future__ import annotations

import base64
import binascii
import hashlib
import io
import lzma
import os
import re
import threading
import unicodedata
import uuid
import zipfile
import zlib
from pathlib import Path, PurePosixPath
from typing import Any

from . import template, worker
from .i18n import tr
from .problem import Problem
from .store import RESERVED

DEFAULT = "default"
MAX_BYTES = 1_000_000  # Of a file, and of an upload.
FILES = (template.FILE, worker.FILE)
BUILT_IN = Path(__file__).parent / "protocols" / DEFAULT


def build(id: str, files: dict[str, str]) -> template.Template:
    if template.FILE not in files:
        raise Problem(f"{template.FILE} is missing.", f"Falta {template.FILE}.", 422)
    code = files.get(worker.FILE)
    return template.Template(id, files[template.FILE]) if code is None else worker.Scripted(id, files[template.FILE], code)


def text_of(name: str, raw: bytes) -> str:
    if len(raw) > MAX_BYTES:
        raise Problem(f"{name} is too large.", f"{name} és massa gran.", 422)
    try:
        return raw.decode("utf-8-sig").replace("\r\n", "\n")
    except UnicodeDecodeError:
        raise Problem(f"{name} must be a text saved as UTF-8.", f"{name} ha de ser un text desat amb UTF-8.", 422) from None


def slug(name: str) -> str:
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    out = re.sub(r"[^a-z0-9]+", "-", plain).strip("-")[:50].strip("-") or "protocol"
    return f"{out}-1" if out in RESERVED or out == DEFAULT else out


def renamed(text: str, name: str, description: str | None = None) -> str:
    """The template with another name in its heading."""
    lines = text.split("\n")
    if lines[0].strip() != "---":
        lines = ["---", "---", *lines]
    end = next(i for i, x in enumerate(lines[1:], 1) if x.strip() == "---")
    for key, value in (("description", description), ("name", name)):
        if value is not None:
            kept = [x for x in lines[1:end] if x.partition(":")[0].strip() != key]
            lines, end = ["---", f"{key}: {value}", *kept, *lines[end:]], len(kept) + 2
    return "\n".join(lines)


class Library:
    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.RLock()  # So that nobody reads one file of a protocol and the other of the next.

    def ids(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and p.name[0] not in "._" and p.name != DEFAULT)

    def folder(self, id: str) -> Path:
        if id == DEFAULT:
            return BUILT_IN
        if id not in self.ids():
            raise Problem(f"There is no protocol “{id}”. Choose another one.", f"No hi ha cap protocol «{id}». Tria'n un altre.", 404)
        return self.root / id

    def files(self, id: str) -> dict[str, str]:
        folder, out = self.folder(id), {}
        with self.lock:
            for name in FILES:
                try:
                    with open(folder / name, "rb") as f:
                        out[name] = text_of(name, f.read(MAX_BYTES + 1))
                except FileNotFoundError:
                    continue
                except OSError:
                    raise Problem(f"{name} could not be read.", f"No s'ha pogut llegir {name}.", 422) from None
        return out

    def load(self, id: str) -> template.Template:
        """Read again each time, as the files may be open in an editor."""
        return build(id, self.files(id))

    def show(self, id: str) -> dict[str, Any]:
        own = id != DEFAULT
        out = {"id": id, "name": id, "description": "", "reply": "statements", "tools": "optional", "code": (self.folder(id) / worker.FILE).exists(),
               "builtin": not own, "path": str(self.folder(id)) if own else None, "max_statements": None, "error": None}
        try:
            p = self.load(id)
            out |= {"name": p.name, "description": p.description, "tools": p.tools,
                    "reply": "python" if p.code and "reply" in p.hooks else p.reads,
                    "max_statements": p.limits.statements if p.reads == "statements" else None}
        except Problem as e:
            out["error"] = e.message
        if not own:
            out |= {"name": tr("Default", "Per defecte"), "description": tr(
                p.description, "Envia els pesos en format compacte i rep sentències com capa2.weight[6:9, :] *= 0.5.")}
        return {**out, "ext": ".zip" if out["code"] else ".md"}

    def list(self) -> list[dict[str, Any]]:
        return [self.show(id) for id in (DEFAULT, *self.ids())]

    def free_name(self, name: str) -> str:
        taken = {(p["name"].lower()) for p in self.list()}
        stem = re.sub(r" \d+$", "", name)[:70]
        return next(x for n in range(2, 10_000) if (x := f"{stem} {n}").lower() not in taken)

    def free_id(self, name: str) -> str:
        """A folder that does not exist, not even with other capitals: some disks do not tell them apart."""
        taken = {p.name.casefold() for p in self.root.iterdir()} if self.root.is_dir() else set()
        stem = slug(name)
        return next(x for n in range(1, 10_000) if (x := stem if n == 1 else f"{stem}-{n}") not in taken)

    def write(self, id: str, files: dict[str, str]) -> dict[str, Any]:
        """Both files or none: if one cannot be replaced, the other goes back to what it was."""
        folder, mark = self.root / id, uuid.uuid4().hex
        aside = {name: (folder / f".{mark}-{name}.new", folder / f".{mark}-{name}.old") for name in FILES}
        done: list[str] = []
        with self.lock:
            try:
                folder.mkdir(parents=True, exist_ok=True)
                for name, text in files.items():
                    aside[name][0].write_text(text, "utf-8", newline="\n")
                for name in FILES:
                    new, old = aside[name]
                    if (folder / name).exists():
                        os.replace(folder / name, old)
                    done.append(name)
                    if name in files:
                        os.replace(new, folder / name)
            except OSError:
                for name in done:
                    if aside[name][1].exists():
                        os.replace(aside[name][1], folder / name)
                    else:
                        (folder / name).unlink(missing_ok=True)
                raise Problem("The protocol could not be saved. Close its files if they are open in another program and try again.",
                              "No s'ha pogut desar el protocol. Tanca'n els fitxers si els tens oberts en un altre programa i torna-ho a provar.",
                              409) from None
            finally:
                for path in (p for pair in aside.values() for p in pair):
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        pass  # A hidden leftover does no harm.
            return self.show(id)

    def duplicate(self, id: str) -> dict[str, Any]:
        files, now = self.files(id), self.show(id)
        name = self.free_name(now["name"])
        # One with errors is copied as it is: its heading may be what is wrong.
        if not now["error"]:
            files[template.FILE] = renamed(files[template.FILE], name, now["description"] if id == DEFAULT else None)
        return self.write(self.free_id(name), files)

    def download(self, id: str) -> tuple[str, bytes]:
        files = self.files(id)
        name = slug(self.show(id)["name"]) if id == DEFAULT else id
        if worker.FILE not in files:
            return f"{name}.md", files.get(template.FILE, "").encode()
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for k, v in files.items():
                z.writestr(k, v)
        return f"{name}.zip", out.getvalue()

    def unpack(self, filename: str, content: str) -> tuple[template.Template, str]:
        """The protocol of an uploaded file and its name. Writes nothing and runs nothing."""
        try:
            raw = base64.b64decode(content, validate=True)
        except (binascii.Error, ValueError):
            raise Problem("The file arrived damaged. Upload it again.", "El fitxer ha arribat malmès. Torna'l a pujar.", 422) from None
        if len(raw) > MAX_BYTES:
            raise Problem("The file is too large.", "El fitxer és massa gran.", 422)
        stem = Path(filename.replace("\\", "/")).stem
        if filename.lower().endswith(".md"):
            files = {template.FILE: text_of(template.FILE, raw)}
        elif filename.lower().endswith(".zip"):
            files = self._unzip(raw)
        else:
            raise Problem("Upload a .md file, or a .zip with protocol.md and protocol.py.",
                          "Puja un fitxer .md, o un .zip amb protocol.md i protocol.py.", 422)
        p = build("", files)
        return p, p.name or stem[:80] or "protocol"

    @staticmethod
    def _unzip(raw: bytes) -> dict[str, str]:
        files: dict[str, str] = {}
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                for info in z.infolist():
                    path = PurePosixPath(info.filename.replace("\\", "/"))
                    if info.is_dir() or any(x.startswith(".") and x != ".." or x in ("__MACOSX", "__pycache__") for x in path.parts):
                        continue
                    # The two files, on their own or inside the folder that was compressed.
                    if path.is_absolute() or ".." in path.parts or len(path.parts) > 2 or path.name not in FILES or path.name in files:
                        raise Problem(f"The .zip has a file that does not belong to a protocol: {info.filename[:80]}.",
                                      f"El .zip porta un fitxer que no és d'un protocol: {info.filename[:80]}.", 422)
                    with z.open(info) as f:
                        files[path.name] = text_of(path.name, f.read(MAX_BYTES + 1))
        except (zipfile.BadZipFile, zlib.error, lzma.LZMAError, RuntimeError, NotImplementedError, OSError, EOFError):
            raise Problem("The .zip could not be read.", "No s'ha pogut llegir el .zip.", 422) from None
        return files

    def same(self, name: str) -> dict[str, Any] | None:
        """The user's protocol with this name: the one an upload would replace. Its folder may be called otherwise."""
        found = [p for p in self.list() if not p["builtin"] and p["name"].casefold() == name.casefold()]
        return next((p for p in found if p["id"] == slug(name)), found[0] if found else None)

    def inspect(self, filename: str, content: str) -> dict[str, Any]:
        p, name = self.unpack(filename, content)
        old = self.same(name)
        return {"name": name, "files": [f for f in FILES if f in p.files], "code": p.files.get(worker.FILE), "exists": old and old["id"],
                "loses_code": bool(old and old["code"] and not p.code), "copy_name": self.free_name(name)}

    def add(self, filename: str, content: str, mode: str, name: str | None, allow_code: bool, target: str | None = None) -> dict[str, Any]:
        """`target` is the protocol the user agreed to replace."""
        p, found = self.unpack(filename, content)
        if p.code and not allow_code:
            raise Problem("This protocol has code. Review it and allow it to upload the protocol.",
                          "Aquest protocol porta codi. Revisa'l i permet-lo per pujar el protocol.", 409)
        files = dict(p.files)
        if mode == "replace":
            old = self.same(found)
            if not old or old["id"] != target:
                raise Problem("The protocol to replace has changed since you chose the file. Choose it again.",
                              "El protocol que s'ha de substituir ha canviat des que has triat el fitxer. Torna'l a triar.", 409)
            if not p.name:  # It keeps the name it had.
                files[template.FILE] = renamed(files[template.FILE], old["name"])
            return self.write(old["id"], files)
        wanted = " ".join((name or "").split())[:80] or found
        if self.same(wanted):
            raise Problem(f"There is already a protocol called “{wanted}”. Choose another name.",
                          f"Ja hi ha un protocol que es diu «{wanted}». Tria un altre nom.", 409)
        files[template.FILE] = renamed(files[template.FILE], wanted)
        return self.write(self.free_id(wanted), files)


def stamp(p: template.Template) -> dict[str, Any]:
    """What a proposal keeps of its protocol: a copy, as the files may change later."""
    text = "".join(f"{k}\0{v}\0" for k, v in sorted(p.files.items()))
    return {"id": p.id, "name": p.name, "sha256": hashlib.sha256(text.encode()).hexdigest(), "files": p.files}
