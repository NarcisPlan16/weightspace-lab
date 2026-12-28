"""A `Bench` in a process that stays open, so that the user's code, with its endless loops and crashes, does not take the
application with it, and so that it can run with another interpreter. It is not a sandbox."""
from __future__ import annotations

import json
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import weakref
from collections.abc import Generator
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from . import processes
from .i18n import lang
from .problem import Problem

CHILD = Path(__file__).with_name("runner_child.py")
OLDEST = (3, 10)
STARTING = 120  # Seconds to start Python and import torch, which are not the user's code.
PROBING = 60  # Seconds to ask an interpreter which version it is.


class _Process:
    def __init__(self, args: list[str], cwd: str):
        self.p = processes.start(args, cwd)
        self.lines, self.printed, self.readers = processes.listen(self.p, 200)
        self.closed = False  # On purpose, from outside the call that is using it.
        self._once = threading.Lock()
        self._stopped = False

    def send(self, message: dict[str, Any]) -> None:
        try:
            self.p.stdin.write((json.dumps(message) + "\n").encode())
            self.p.stdin.flush()
        except (OSError, ValueError):
            pass  # It ended: the reading tells.

    def said(self, mark: str | None = None) -> str:
        """The end of what was printed. With `mark`, waits a moment for it to arrive, as it follows all the rest."""
        end = time.monotonic() + 1
        while True:
            text = b"".join(self.printed.copy()).decode("utf-8", "replace")
            if mark is None or mark in text or time.monotonic() > end:
                return text.split(mark)[0].strip()[-1000:] if mark else text.strip()[-1000:]
            time.sleep(0.01)

    def stop(self) -> None:
        with self._once:
            if not self._stopped:
                self._stopped = True
                processes.stop(self.p, self.readers)


class _Held:
    """What has to be let go of, apart from the `Runner` so that it can be done once nothing refers to it, or at exit."""

    def __init__(self):
        self.process: _Process | None = None
        self.folder: str | None = None

    def stop(self) -> None:
        process, self.process = self.process, None
        if process:
            process.stop()

    def close(self) -> None:
        self.stop()
        folder, self.folder = self.folder, None
        if folder:
            shutil.rmtree(folder, ignore_errors=True)


class Runner:
    bench = "weightspace.bench:Bench"  # What the process builds, and where it is imported from.
    paths = (str(Path(__file__).resolve().parent.parent),)

    def __init__(self, network: dict | None, state: dict[str, Tensor], buffers: dict[str, Tensor], folder: Path | None,
                 evaluation: dict[str, Any] | None, python: str = "", seconds: float = 600, idle: float = 900,
                 aliases: dict[str, str] | None = None):
        self.network, self.state, self.buffers, self.aliases = network, dict(state), dict(buffers), aliases
        self.metrics: list[dict[str, Any]] = []  # As `Bench.metrics`, from the last answer.
        # Absolute: the process works in a temporary folder.
        self.folder = None if folder is None else str(Path(folder).resolve())
        self.evaluation = None if evaluation is None else {**evaluation, "folder": str(Path(evaluation["folder"]).resolve())}
        self.python, self.seconds, self.idle = python, seconds, idle
        self._turn = threading.Lock()  # One call at a time.
        self._guard = threading.RLock()  # For `close`, which does not wait for its turn.
        self._held = _Held()
        weakref.finalize(self, self._held.close)
        self._timer: threading.Timer | None = None
        self._closings = 0
        self._version: tuple[int, int] | None = None

    # The methods of `Bench`.

    def info(self) -> dict[str, Any]:
        return _drain(self.informing())

    def informing(self) -> Generator[float, None, dict[str, Any]]:
        info = yield from self._call("info")
        return {**info, "metrics": self.metrics} if self.metrics else info

    def evaluate(self, state, split: str, part: str | None = None) -> Generator[float, None, dict]:
        return self._call("evaluate", {"split": split, "part": part}, state)

    def exploration(self) -> tuple[Tensor, list[str]]:
        return _drain(self._call("exploration"))

    def shown(self, ids: list[int] | None = None) -> list[dict[str, Any]]:
        return _drain(self._call("shown", {"ids": ids}))

    def narrate(self, result: dict[str, Any]) -> str | None:
        return _drain(self._call("narrate", {"result": result}))

    def activations(self, state, layer: str, x: Tensor) -> Tensor:
        return _drain(self._call("activations", {"layer": layer}, state, x))

    def influence(self, state, layer: str) -> Tensor:
        return _drain(self._call("influence", {"layer": layer}, state))

    def example(self, state, layer: str, id: int) -> dict[str, Any]:
        return _drain(self._call("example", {"layer": layer, "id": id}, state))

    def change(self, state) -> dict[str, Any]:
        return _drain(self._call("change", {}, state))

    def close(self) -> None:
        """Also in the middle of a call, which then fails, as do those waiting. A later call starts again."""
        with self._guard:
            self._closings += 1
            if self._held.process:
                self._held.process.closed = True
                self._held.process.stop()
        if self._turn.acquire(timeout=5):
            try:
                self._disarm()
                self._held.close()
            finally:
                self._turn.release()

    # The process.

    def _call(self, method: str, args: dict[str, Any] | None = None, state=None, x: Tensor | None = None) -> Generator[float, None, Any]:
        closings = self._closings
        while not self._turn.acquire(timeout=0.2):
            yield 0.0
        try:
            if closings != self._closings:
                raise _closed()
            self._disarm()
            return (yield from self._run(method, args or {}, state, x, closings))
        finally:
            self._arm()
            self._turn.release()

    def _run(self, method, args, state, x, closings) -> Generator[float, None, Any]:
        process = self._held.process
        if process and process.p.poll() is not None:
            self._held.stop()
            process = None
        if self._held.folder is None:
            self._held.folder = tempfile.mkdtemp(prefix="weightspace-")
        folder = Path(self._held.folder)
        given, out = folder / "in.pt", folder / "out.pt"
        keep = False  # Unless the call ends as it should, the process is in an unknown state.
        try:
            if process is None:
                process = yield from self._start(folder, closings)
                end = time.monotonic() + self.seconds  # For the user's code to load and to answer.
                reply = yield from self._exchange(process, {"method": "build", "lang": lang()}, end)
                if "failed" in reply:
                    raise self._failed(process, reply)
            else:
                end = time.monotonic() + self.seconds
            tensors = {}
            if state is not None:
                tensors["state"] = _own({k: v for k, v in state.items() if v is not self.state.get(k)})
            if x is not None:
                tensors["x"] = x.detach().cpu().clone()
            if tensors:
                _save(tensors, given)
            out.unlink(missing_ok=True)
            process.printed.clear()
            message = {"method": method, "lang": lang(), "args": args, "tensors": str(given) if tensors else None, "out": str(out)}
            reply = yield from self._exchange(process, message, end)
            keep = True
            if "failed" in reply:
                raise self._failed(process, reply)
            self._learn(reply.get("metrics"))
            if not reply.get("tensor"):
                return reply["done"]
            try:
                value = torch.load(out, map_location="cpu", weights_only=True)["value"]
            except Exception:
                keep = False
                raise self._ended(process) from None
            return value if reply["done"] is None else (value, reply["done"])
        finally:
            if not keep:
                self._held.stop()

    def _learn(self, metrics: list[dict[str, Any]] | None) -> None:
        """Those of the process, and those that one before it had found out and this one has not yet."""
        if metrics is not None:
            new = {m["id"] for m in metrics}
            self.metrics = [*metrics, *(m for m in self.metrics if m["id"] not in new)]

    def _start(self, folder: Path, closings: int) -> Generator[float, None, _Process]:
        python = self.python or sys.executable
        version = yield from self._probe(python)
        weights = folder / "original.pt"
        if not weights.exists():
            part = folder / "original.part"  # So that one half written is never taken for the whole.
            _save({"state": _own(self.state), "buffers": _own(self.buffers)}, part)
            part.replace(weights)
        args = [python, *(["-P"] if version >= (3, 11) else []), str(CHILD)]
        with self._guard:
            if closings != self._closings:
                raise _closed()
            try:
                process = self._held.process = _Process(args, str(folder))
            except OSError:
                raise _unfit(python) from None
        process.send({"bench": self.bench, "paths": list(self.paths), "network": self.network, "folder": self.folder,
                      "evaluation": self.evaluation, "aliases": self.aliases, "weights": str(weights)})
        reply = yield from self._exchange(process, None, time.monotonic() + STARTING, STARTING)
        if name := reply.get("unfit"):
            raise Problem(f"The Python interpreter “{python}” cannot import {name} ({reply.get('text')}). Install it there: "
                          "python -m pip install torch numpy.",
                          f"L'intèrpret de Python «{python}» no pot importar {name} ({reply.get('text')}). Instal·la-l'hi: "
                          "python -m pip install torch numpy.", 422)
        return process

    def _probe(self, python: str) -> Generator[float, None, tuple[int, int]]:
        """The version of the interpreter, asked only once of one that is not ours."""
        if python == sys.executable:
            return sys.version_info[:2]
        if self._version is None:
            try:
                p = subprocess.Popen([python, "-c", "import sys; print(sys.version_info[0], sys.version_info[1])"], stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=processes.environment(),
                                     creationflags=processes.NO_WINDOW)
            except OSError:
                raise _unfit(python) from None
            end = time.monotonic() + PROBING
            try:
                while True:
                    try:
                        said = p.communicate(timeout=0.1)[0]
                        break
                    except subprocess.TimeoutExpired:
                        if time.monotonic() > end:
                            raise _unfit(python) from None
                        yield 0.0
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()
                p.stdout.close()
            try:
                version = tuple(int(n) for n in said.split()[-2:])
            except ValueError:
                raise _unfit(python) from None
            if p.returncode or len(version) != 2:
                raise _unfit(python)
            if version < OLDEST:
                have, need = ".".join(map(str, version)), ".".join(map(str, OLDEST))
                raise Problem(f"“{python}” is Python {have}, and {need} or later is needed.",
                              f"«{python}» és Python {have}, i cal el {need} o un de posterior.", 422)
            self._version = version
        return self._version

    def _exchange(self, process: _Process, message: dict[str, Any] | None, end: float,
                  limit: float | None = None) -> Generator[float, None, dict[str, Any]]:
        """Sends a message and waits for its answer, yielding the progress at least every 0.2 s."""
        if message is not None:
            mark = f"\x00{uuid.uuid4().hex}\x00"
            process.send({**message, "mark": mark})
        progress, gone = 0.0, None
        while True:
            try:
                line = process.lines.get(timeout=max(0.01, min(0.2, end - time.monotonic())))
            except queue.Empty:
                line = b""
                # Something the user's code left running may keep the pipe open after the process has ended.
                if process.p.poll() is not None:
                    gone = gone or time.monotonic()
                    if time.monotonic() - gone > 1:
                        line = None
            reply = None
            if line != b"":
                try:
                    reply = json.loads(line) if line is not None else None
                    if not isinstance(reply, dict):
                        raise ValueError
                except ValueError:
                    raise self._ended(process) from None
                if "progress" not in reply:
                    if "failed" in reply:
                        reply["mark"] = mark if message is not None else None
                    elif not {"done", "ready", "unfit"} & set(reply):
                        raise self._ended(process)
                    return reply
                progress = reply["progress"]
            if process.closed:
                raise _closed()
            if time.monotonic() > end:
                raise self._late(process, limit)
            yield progress

    # What went wrong.

    def _failed(self, process: _Process, reply: dict[str, Any]) -> Problem:
        e = reply["failed"]
        said = process.said(reply["mark"])
        if "en" in e:
            return _with_printed(e["en"], e["ca"], said, e["status"])
        what = f"{e['type']}: {e['text']}"
        if e["line"]:
            return _with_printed(f"{e['file']}, line {e['line']}: {what}", f"{e['file']}, línia {e['line']}: {what}", said)
        return _with_printed(f"Running the network failed: {what}", f"Ha fallat l'execució de la xarxa: {what}", said)

    def _ended(self, process: _Process) -> Problem:
        if process.closed:
            return _closed()
        try:
            code = process.p.wait(1)
        except subprocess.TimeoutExpired:
            code = None
        process.stop()
        with_code = "" if code is None else f" (code {code})", "" if code is None else f" (codi {code})"
        return _with_printed(f"The process that runs the network ended without an answer{with_code[0]}. If it ran out of memory, "
                             "a smaller “batch” in the evaluation helps.",
                             f"El procés que executa la xarxa ha acabat sense respondre{with_code[1]}. Si s'ha quedat sense memòria, "
                             "ajuda posar un «batch» més petit a l'avaluació.", process.said())

    def _late(self, process: _Process, starting: float | None) -> Problem:
        process.stop()
        if starting:
            return _with_printed(f"Python did not start in {starting:g} seconds and was stopped.",
                                 f"Python no ha arrencat en {starting:g} segons i s'ha aturat.", process.said())
        seconds = f"{self.seconds:g}"
        return _with_printed(f"It did not finish in {seconds} seconds and was stopped. The limit is “seconds” in the evaluation, "
                             "and can be changed there.",
                             f"No ha acabat en {seconds.replace('.', ',')} segons i s'ha aturat. El límit és «seconds» a l'avaluació, "
                             "i allà es pot canviar.", process.said())

    # Closing when it is not used.

    def _arm(self) -> None:
        if self._held.process:
            self._timer = threading.Timer(self.idle, _expire, (weakref.ref(self),))
            self._timer.daemon = True
            self._timer.start()

    def _disarm(self) -> None:
        if self._timer:
            self._timer.cancel()
            self._timer = None


def _expire(ref: weakref.ref) -> None:
    runner = ref()
    if runner and runner._turn.acquire(blocking=False):
        try:
            if runner._timer is threading.current_thread():  # Not one that a later call has replaced.
                runner._held.stop()
        finally:
            runner._turn.release()


def _drain(steps: Generator) -> Any:
    while True:
        try:
            next(steps)
        except StopIteration as end:
            return end.value


def _save(tensors: dict[str, Any], path: Path) -> None:
    try:
        torch.save(tensors, path)
    except (OSError, RuntimeError):  # PyTorch gives either.
        raise Problem(f"The weights could not be written to {path.parent} to run them. Check that there is free disk space.",
                      f"No s'han pogut escriure els pesos a {path.parent} per executar-los. Comprova que hi hagi espai lliure al disc.",
                      507) from None


def _own(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Copies, so that saving one that is a view does not write all that it is a view of."""
    return {k: v.detach().cpu().clone() for k, v in state.items()}


def _with_printed(en: str, ca: str, said: str, status: int = 422) -> Problem:
    more = (f"\nIt had printed:\n{said}", f"\nHavia escrit:\n{said}") if said else ("", "")
    return Problem(en + more[0], ca + more[1], status)


def _closed() -> Problem:
    return Problem("It was stopped because the network was closed.", "S'ha aturat perquè s'ha tancat la xarxa.", 409)


def _unfit(python: str) -> Problem:
    return Problem(f"The Python interpreter “{python}” cannot be run: check that it exists. It is “python” in [network] of the card.",
                   f"No es pot fer anar l'intèrpret de Python «{python}»: comprova que existeix. És «python» a [network] de la fitxa.", 422)
