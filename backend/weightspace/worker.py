"""Protocols with a `protocol.py`. Each call runs in a process of its own, so that a loop without end or an error does not
take the application with it. It is not a sandbox: the code can do whatever the user can."""
from __future__ import annotations

import ast
import json
import queue
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import processes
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
        data = ctx.data()
        job = {"code": code, "hook": hook, "more": data.pop("more"), "context": data, "answer": answer, "weights": str(given),
               "names": list(ctx.weights), "results": str(results)}
        p = processes.start([sys.executable, "-P", str(CHILD)], folder)
        lines, printed, readers = processes.listen(p)
        try:
            done = _talk(p, lines, job, ctx)
        finally:
            processes.stop(p, readers)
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
            send({"error": e.told or e.message})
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
