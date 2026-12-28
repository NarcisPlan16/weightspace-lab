"""Measuring by a server of the user: the weights are sent, it measures them and answers with a result (see `results.py`).

    GET    {url}/info                  what it measures and which weight files it already has
    POST   {url}/jobs                  a new job -> {"id"}
    PUT    {url}/jobs/{id}/weights     safetensors bytes, of all the tensors or only of the changed ones
    GET    {url}/jobs/{id}             {"status": "queued"|"running"|"done"|"failed", "progress", "result", "error"}
    DELETE {url}/jobs/{id}             cancels it

`Jobs` is the part that knows nothing about measuring. `scripts/evaluation_server.py` is a server to copy."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable, Collection, Generator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from safetensors.torch import save

from .llm import is_local, read_secrets
from .problem import Problem
from .results import check_metrics, check_result

State = dict[str, Any]
TICK = 0.2  # How often progress is yielded while something is awaited.
POLL, POLL_MAX = 0.5, 3.0  # Between questions about a job: it starts at the first and grows to the second.
LOST = 5  # Consecutive questions without an answer that are asked again.
TIMEOUT = 30.0  # Of one request that carries no weights.
CANCEL_TIMEOUT = 5.0
SMALL, LARGE = 1_000_000, 64_000_000  # Bytes that an answer may have.


class _Lost(Problem):
    """The request or its answer did not get through: asking again may work."""


class Jobs:
    """The HTTP side of a server that does jobs."""

    def __init__(self, url: str, key_env: str = "", secrets: Path | None = None, transport: httpx.BaseTransport | None = None,
                 forbidden: Collection[str] = ()):
        self.url, self.key_env, self.secrets, self.transport = url.rstrip("/"), key_env, secrets, transport
        self.forbidden = {name.upper() for name in forbidden}
        self._keys: set[str] = set()  # Those sent, to remove them from whatever the server says.
        self._client: httpx.Client | None = None

    def close(self) -> None:
        if self._client:
            self._client.close()
            self._client = None

    def clean(self, text: Any) -> str:
        """A text of the server, fit to be shown: short, printable and without the key."""
        text = str(text)
        for key in self._keys:
            text = text.replace(key, "***")
        return "".join(c if c.isprintable() else " " for c in text[:2000])[:400]

    def wrong(self, en: str, ca: str) -> Problem:
        return Problem(f"The server at {self.url} {en}", f"El servidor de {self.url} {ca}", 502)

    def _check_url(self) -> None:
        try:
            u = urlsplit(self.url)
            ok = u.scheme in ("http", "https") and bool(u.hostname) and "@" not in u.netloc and not u.query and not u.fragment
            u.port  # Raises if it is not a number.
        except ValueError:
            ok = False
        if not ok:  # The url is not repeated: it may carry a password.
            raise Problem("The address of the server is not valid: it must be like http://host:port, without user, password, “?” or “#”. "
                          "Change it in the evaluation.",
                          "L'adreça del servidor no és vàlida: ha de ser com http://host:port, sense usuari, contrasenya, «?» ni «#». "
                          "Canvia-la a l'avaluació.", 422)

    def _headers(self) -> dict[str, str]:
        name = self.key_env
        if not name:
            return {}
        if name.upper() in self.forbidden:
            raise Problem(f"{name} is the key of an LLM provider and is never sent to another server. Use another name in the evaluation.",
                          f"{name} és la clau d'un proveïdor d'LLM i no s'envia mai a cap altre servidor. Fes servir un altre nom a l'avaluació.", 422)
        # Read again on every request: changing a key does not require a restart.
        key = os.environ.get(name, "").strip() or read_secrets(self.secrets).get(name, "")
        if not key:
            raise Problem(f"The key is missing. Write {name}=your-key in the .secrets file.",
                          f"Falta la clau. Escriu {name}=la-teva-clau al fitxer .secrets.", 503)
        if not (key.isascii() and key.isprintable()):
            raise Problem(f"The key {name} has characters that cannot be sent (accents, line breaks…). Check it in the .secrets file.",
                          f"La clau {name} té caràcters que no es poden enviar (accents, salts de línia…). Revisa-la al fitxer .secrets.", 422)
        self._keys.add(key)
        return {"Authorization": f"Bearer {key}"}

    def request(self, method: str, path: str, most: int = SMALL, timeout: float = TIMEOUT, **kw) -> bytes:
        self._check_url()
        headers = {**self._headers(), **kw.pop("headers", {})}
        end = time.monotonic() + timeout
        try:
            if not self._client:  # A local server must never go through an environment proxy.
                self._client = httpx.Client(transport=self.transport, trust_env=not is_local(self.url))
            with self._client.stream(method, self.url + path, headers=headers, timeout=httpx.Timeout(timeout, connect=min(timeout, 30)), **kw) as r:
                body = bytearray()
                for chunk in r.iter_bytes():
                    body += chunk
                    if len(body) > most:
                        raise self.wrong(f"sent an answer that is too large (more than {most // 1_000_000} MB).",
                                         f"ha enviat una resposta massa gran (més de {most // 1_000_000} MB).")
                    if time.monotonic() > end:
                        raise httpx.ReadTimeout("")
                self._check_status(r, path, bytes(body))
                return bytes(body)
        except httpx.ConnectError:
            raise _Lost(f"Could not connect to {self.url}. Check that the server is running.",
                        f"No s'ha pogut connectar amb {self.url}. Comprova que el servidor estigui en marxa.", 503) from None
        except httpx.TimeoutException:
            raise _Lost(f"The server at {self.url} took too long to answer. Check that it is working.",
                        f"El servidor de {self.url} ha trigat massa a respondre. Comprova que funcioni.", 504) from None
        except (httpx.HTTPError, httpx.InvalidURL, UnicodeError):
            raise _Lost(f"The connection with {self.url} failed. Check the address and that the server is running.",
                        f"La connexió amb {self.url} ha fallat. Comprova l'adreça i que el servidor estigui en marxa.", 502) from None

    def _check_status(self, r: httpx.Response, path: str, body: bytes) -> None:
        code = r.status_code
        if 300 <= code < 400:
            where = self.clean(r.headers.get("location", "?"))
            raise self.wrong(f"answered with a redirect to {where}, which is not followed. If that is the right address, write it in the evaluation.",
                             f"ha respost amb una redirecció a {where}, que no se segueix. Si aquesta és l'adreça bona, escriu-la a l'avaluació.")
        if code in (401, 403):
            if not self.key_env:
                raise self.wrong("asks for a key. Add “key_env” to the evaluation and write the key in the .secrets file.",
                                 "demana una clau. Afegeix «key_env» a l'avaluació i escriu la clau al fitxer .secrets.")
            raise self.wrong(f"rejected the key. Check {self.key_env} in the .secrets file.",
                             f"ha rebutjat la clau. Revisa {self.key_env} al fitxer .secrets.")
        if code < 400:
            return
        try:
            detail = f" “{self.clean(json.loads(body)['error'])}”"
        except Exception:
            detail = ""
        if code == 404:
            raise self.wrong(f"does not have {path} (error 404).{detail} Check the address; if it was measuring, it may have restarted.",
                             f"no té {path} (error 404).{detail} Comprova l'adreça; si estava mesurant, potser s'ha reiniciat.")
        en = f"answered with error {code}.{detail} Look at its log."
        ca = f"ha respost amb l'error {code}.{detail} Mira el seu registre."
        if code >= 500 or code in (408, 429):
            raise _Lost(f"The server at {self.url} {en}", f"El servidor de {self.url} {ca}", 502)
        raise self.wrong(en, ca)

    def read(self, method: str, path: str, most: int = SMALL, **kw) -> dict[str, Any]:
        body = self.request(method, path, most, **kw)
        try:
            out = json.loads(body)
        except (ValueError, RecursionError):
            out = None
        if not isinstance(out, dict):
            raise self.wrong(f"did not answer {path} with a JSON object. Check that the address is that of an evaluation server.",
                             f"no ha respost {path} amb un objecte JSON. Comprova que l'adreça sigui la d'un servidor d'avaluació.")
        return out

    def run(self, job: dict[str, Any], weights: Callable[[], bytes], seconds: float) -> Generator[float, None, Any]:
        """Creates a job, sends its weights and waits for its result, yielding its progress. It is cancelled if it is not
        finished when this ends, whether it is late, something fails or the generator is closed."""
        end = time.monotonic() + seconds
        made: list[str] = []
        finished = False
        progress = 0.0
        thread: threading.Thread | None = None

        def late() -> Problem:
            return Problem(f"The server at {self.url} did not finish within {seconds:g} s. The limit (“seconds”) can be changed in the evaluation.",
                           f"El servidor de {self.url} no ha acabat en {seconds:g} s. El límit («seconds») es pot canviar a l'avaluació.", 504)

        def during(work: Callable[[], Any]) -> Generator[float, None, Any]:
            """Runs a request in a thread, so that progress goes on being yielded and it can be abandoned."""
            nonlocal thread
            box: list[tuple[bool, Any]] = []

            def go() -> None:
                try:
                    box.append((True, work()))
                except BaseException as e:
                    box.append((False, e))

            thread = threading.Thread(target=go, daemon=True)
            thread.start()
            thread.join(TICK)
            while thread.is_alive():
                if time.monotonic() > end:
                    raise late()
                yield progress
                thread.join(TICK)
            ok, value = box[0]
            if not ok:
                raise value
            return value

        def create() -> str:
            jid = self.read("POST", "/jobs", json=job).get("id")
            if not isinstance(jid, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,99}", jid):
                raise self.wrong("did not give a valid “id” to the job.", "no ha donat un «id» vàlid a la feina.")
            made.append(jid)
            return jid

        try:
            yield progress
            jid = yield from during(create)
            yield from during(lambda: self.request("PUT", f"/jobs/{jid}/weights", content=weights(), timeout=max(seconds, TIMEOUT),
                                                   headers={"Content-Type": "application/octet-stream"}))
            wait, lost = POLL, 0
            while True:
                again = time.monotonic() + wait
                while (left := again - time.monotonic()) > 0:
                    if time.monotonic() > end:
                        raise late()
                    yield progress
                    time.sleep(min(TICK, left))
                wait = min(wait * 1.5, POLL_MAX)
                try:
                    a = yield from during(lambda: self.read("GET", f"/jobs/{jid}", LARGE))
                except _Lost:
                    lost += 1
                    if lost > LOST:
                        raise
                    continue
                lost = 0
                status = a.get("status")
                if status == "done":
                    finished = True
                    return a.get("result")
                if status == "failed":
                    finished = True
                    why = self.clean(a.get("error") or "?")
                    raise self.wrong(f"could not do the job: {why}", f"no ha pogut fer la feina: {why}")
                if status not in ("queued", "running"):
                    raise self.wrong(f"answered with an unknown “status”: {self.clean(status)}.", f"ha respost amb un «status» desconegut: {self.clean(status)}.")
                p = a.get("progress")
                if isinstance(p, (int, float)) and 0 <= p <= 1:
                    progress = float(p)
        finally:
            if not finished:
                if thread and not made:  # The job may be being created right now.
                    thread.join(CANCEL_TIMEOUT)
                if made:
                    try:
                        self.request("DELETE", f"/jobs/{made[0]}", timeout=CANCEL_TIMEOUT)
                    except Exception:  # What made it end is what has to be told.
                        pass


def to_bytes(tensors: State) -> bytes:
    """safetensors, which takes neither tensors that share memory nor those that are not contiguous."""
    out, seen = {}, set()
    for name, t in tensors.items():
        t = t.detach().cpu().contiguous()
        if t.untyped_storage().data_ptr() in seen:
            t = t.clone()
        seen.add(t.untyped_storage().data_ptr())
        out[name] = t
    try:
        return save(out)
    except Exception as e:
        raise Problem(f"The weights cannot be written as safetensors to send them: {str(e)[:200]}",
                      f"Els pesos no es poden escriure com a safetensors per enviar-los: {str(e)[:200]}", 422) from None


class Remote:
    """An evaluation done by a server, with the same face as a `Bench` for what a server can do."""

    def __init__(self, spec: dict, name: str, sha: str, original: State, secrets: Path | None,
                 transport: httpx.BaseTransport | None = None, forbidden: Collection[str] = ()):
        endpoint = spec["endpoint"]
        self.seconds = float(spec.get("seconds") or 600)
        self.model, self.original = {"name": name, "sha256": sha}, original
        self.jobs = Jobs(endpoint["url"], endpoint.get("key_env") or "", secrets, transport, forbidden)
        self._info: dict[str, Any] | None = None  # Asked once; a failure leaves it to be asked again.

    def close(self) -> None:
        self.jobs.close()

    def info(self) -> dict[str, Any]:
        self._info = self._info or self._ask_info()
        return {k: v for k, v in self._info.items() if k != "models"}

    def _ask_info(self) -> dict[str, Any]:
        a = self.jobs.read("GET", "/info")
        splits, models, parts, version = a.get("splits"), a.get("models", []), a.get("parts", False), a.get("version", "")
        sizes = a.get("sizes")  # Optional: a server may not say how many examples it has.
        bad = ("format" if a.get("format", 1) != 1 else
               "splits" if not (isinstance(splits, list) and splits and all(s in ("val", "test") for s in splits) and "val" in splits) else
               "parts" if type(parts) is not bool else
               "models" if not (isinstance(models, list) and all(isinstance(m, str) for m in models)) else
               "version" if not isinstance(version, (str, int)) else
               "sizes" if sizes is not None and not (isinstance(sizes, dict) and all(type(n) is int and n >= 0 for n in sizes.values())) else None)
        if bad:
            raise self.jobs.wrong(f"answered /info with a wrong “{bad}”.", f"ha respost /info amb un «{bad}» incorrecte.")
        metrics = self._checked(check_metrics, a.get("metrics"))
        return {"layers": [], "shape": None, "output": None, "halves": parts, "metrics": metrics, "loss": False, "notes": [],
                "sizes": {s: (sizes or {}).get(s) if s in splits else 0 for s in ("val", "test")},
                "version": self.jobs.clean(version), "models": models}

    def _checked(self, check: Callable[..., Any], raw: Any, *args: Any) -> Any:
        where = (f"The server at {self.jobs.url}", f"El servidor de {self.jobs.url}")
        try:
            return check(raw, *args, where)
        except Problem as e:  # It may quote what the server said.
            raise Problem(self.jobs.clean(e.en), self.jobs.clean(e.ca), 502) from None
        except (ValueError, TypeError, OverflowError, RecursionError):
            raise self.jobs.wrong("sent figures that cannot be read.", "ha enviat xifres que no es poden llegir.") from None

    def evaluate(self, state: State, split: str, part: str | None = None) -> Generator[float, None, dict]:
        info = self.info()
        if info["sizes"][split] == 0:
            raise self.jobs.wrong(f"has no “{split}” examples.", f"no té exemples de «{split}».")
        changed = self.model["sha256"] in self._info["models"]
        tensors = {k: v for k, v in state.items() if v is not self.original.get(k)} if changed else state
        job = {"format": 1, "kind": "evaluate", "model": self.model, "split": split, "part": part, "weights": "changed" if changed else "full"}
        result = yield from self.jobs.run(job, lambda: to_bytes(tensors), self.seconds)
        return self._checked(check_result, result, info["metrics"])
