"""Protocols with a `protocol.py`. Each call runs in a process of its own, so that a loop without end or an error does not
take the application with it. It is not a sandbox: the code can do whatever the user can."""
from __future__ import annotations

import ast
import json
import os
import queue
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from .context import Context
from .problem import Problem
from .protocol import Answer, Ask, Proposal, Request
from .template import Template

FILE = "protocol.py"
SECONDS = 120
CHILD = Path(__file__).with_name("child.py")
KINDS = {"request": ("Request",), "reply": ("Proposal", "Ask")}


def hooks(code: str) -> set[str]:
    """Which functions the file has, without running it."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise Problem(f"{FILE}, line {e.lineno}: {e.msg}.", f"{FILE}, línia {e.lineno}: error de sintaxi ({e.msg}).", 422) from None
    except (ValueError, RecursionError, MemoryError):
        raise Problem(f"{FILE} could not be read.", f"No s'ha pogut llegir {FILE}.", 422) from None
    found = {x.name for x in tree.body if isinstance(x, ast.FunctionDef)} & set(KINDS)
    if not found:
        raise Problem(f"{FILE} must define “request(ctx)”, “reply(ctx, answer)” or both.",
                      f"{FILE} ha de definir «request(ctx)», «reply(ctx, answer)» o totes dues.", 422)
    return found


def run(code: str, hook: str, ctx: Context, answer: str = "") -> tuple[str, dict[str, Any]]:
    """Calls one function. Returns the name of what it returned and its fields."""
    ctx.check()
    with tempfile.TemporaryDirectory(prefix="weightspace-", ignore_cleanup_errors=True) as folder:
        given, results = Path(folder, "weights.npz"), Path(folder, "results.npz")
        # NumPy does not have every type of 16 bits.
        plain = [t.detach().cpu() for t in ctx.weights.values()]
        np.savez(given, **{f"a{i}": (t.float() if t.is_floating_point() and t.element_size() < 4 else t).numpy() for i, t in enumerate(plain)})
        job = {"code": code, "hook": hook, "context": ctx.data(), "answer": answer, "weights": str(given),
               "names": list(ctx.weights), "results": str(results)}
        # The provider's keys are not for the protocol.
        env = {k: v for k, v in os.environ.items() if not re.search(r"KEY|TOKEN|SECRET|PASSWORD", k, re.I)}
        p = subprocess.Popen([sys.executable, "-P", str(CHILD)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             cwd=folder, env={**env, "PYTHONUTF8": "1"}, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), start_new_session=os.name == "posix")
        lines: queue.Queue[bytes | None] = queue.Queue()
        printed: deque[bytes] = deque(maxlen=20)

        def listen() -> None:
            for line in p.stdout:
                lines.put(line)
            lines.put(None)

        def drain() -> None:
            while piece := p.stderr.read1(4096):
                printed.append(piece)

        readers = [threading.Thread(target=f, daemon=True) for f in (listen, drain)]
        for t in readers:
            t.start()
        try:
            done = _talk(p, lines, job, ctx)
        finally:
            _kill(p)
            for t in readers:
                t.join(1)
            # A program left running by the protocol may still hold a pipe, and closing it here would wait for that program.
            for f in (p.stdin, *(f for t, f in zip(readers, (p.stdout, p.stderr)) if not t.is_alive())):
                try:
                    f.close()
                except OSError:
                    pass
        if "failed" in done:
            line, text = done["failed"]["line"], done["failed"]["text"]
            said = b"".join(printed).decode("utf-8", "replace").strip()[-1000:]
            where = (f", line {line}", f", línia {line}") if line else ("", "")
            more = (f"\nIt had printed:\n{said}", f"\nHavia escrit:\n{said}") if said else ("", "")
            raise Problem(f"{FILE}{where[0]}: {text}{more[0]}", f"{FILE}{where[1]}: {text}{more[1]}", 422)
        out = done["done"]
        if out["kind"] not in KINDS[hook]:
            names = KINDS[hook]
            raise Problem(f"{FILE}: “{hook}” must return {' or '.join(names)}, not {out['kind']}.",
                          f"{FILE}: «{hook}» ha de tornar {' o '.join(names)}, no {out['kind']}.", 422)
        data = out["data"]
        if out["kind"] == "Proposal":
            with np.load(results, allow_pickle=False) as f:
                data["weights"] = {name: f[f"a{i}"] for i, name in enumerate(data["weights"])}
        return out["kind"], data


def _kill(p: subprocess.Popen) -> None:
    """The process and those it started, as far as the system can tell."""
    if os.name == "posix":
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    elif p.poll() is None:
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, timeout=10,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired):
            pass
    p.kill()
    p.wait()


def _talk(p: subprocess.Popen, lines: queue.Queue, job: dict[str, Any], ctx: Context) -> dict[str, Any]:
    end = time.monotonic() + SECONDS

    def send(message: dict[str, Any]) -> None:
        try:
            p.stdin.write((json.dumps(message) + "\n").encode())
            p.stdin.flush()
        except OSError:
            pass  # It ended: the reading below tells.

    send(job)
    while True:
        ctx.check()
        if time.monotonic() > end:
            raise Problem(f"{FILE} was stopped: it did not finish in {SECONDS} seconds.",
                          f"S'ha aturat {FILE}: no ha acabat en {SECONDS} segons.", 422)
        try:
            line = lines.get(timeout=0.2)
        except queue.Empty:
            continue
        try:
            message = json.loads(line) if line is not None else None
            if message is None or not isinstance(message, dict) or not {"call", "done", "failed"} & set(message):
                raise ValueError
        except ValueError:
            raise Problem(f"{FILE} ended without an answer.", f"{FILE} ha acabat sense respondre.", 422) from None
        if "call" not in message:
            return message
        try:
            if message["call"] == "field":
                result: Any = ctx.field(*message["args"], **message["options"])
            elif ctx.tools_on and job["hook"] == "reply":
                result = [ctx.query(*message["args"]), ctx.left]
            else:
                raise Problem("The tools can only be used in “reply”, with “Can query and try” ticked.",
                              "Les eines només es poden fer servir a «reply», amb «Pot consultar i provar» marcat.", 422)
            send({"result": result})
        except Problem as e:
            send({"error": e.message})
        except TypeError:
            send({"error": f"Wrong options for {message['call']}."})


class Scripted(Template):
    """A template with a `protocol.py`, whose functions take the place of the template's."""
    code = True

    def __init__(self, id: str, text: str, code: str):
        code = code.removeprefix("\ufeff").replace("\r\n", "\n")
        self.hooks = hooks(code)
        super().__init__(id, text)
        self.files = {**self.files, FILE: code}
        if "reply" in self.hooks and not self.asks_tools:
            self.tools = "no"  # Its function may not know how to hold a conversation.

    def request(self, ctx: Context) -> Request:
        return Request(**run(self.files[FILE], "request", ctx)[1]) if "request" in self.hooks else super().request(ctx)

    def reply(self, ctx: Context, answer: Answer) -> Ask | Proposal:
        if "reply" not in self.hooks:
            return super().reply(ctx, answer)
        kind, data = run(self.files[FILE], "reply", ctx, answer.text)
        return Ask(data["text"]) if kind == "Ask" else Proposal(**data)
