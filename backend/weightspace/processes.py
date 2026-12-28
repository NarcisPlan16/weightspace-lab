"""Child processes that run code of the user: how they are started, listened to and killed. Shared by `worker.py` and `runner.py`.
It is not a sandbox: the code can do whatever the user can."""
from __future__ import annotations

import os
import queue
import re
import signal
import subprocess
import threading
from collections import deque
from pathlib import Path

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def environment() -> dict[str, str]:
    """That of the application, without the provider's keys, which are not for the user's code."""
    env = {k: v for k, v in os.environ.items() if not re.search(r"KEY|TOKEN|SECRET|PASSWORD", k, re.I)}
    return {**env, "PYTHONUTF8": "1"}


def start(args: list[str], cwd: str | Path) -> subprocess.Popen:
    """With pipes, and in a group of its own, so that it can be killed with all it starts."""
    return subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd, env=environment(),
                            creationflags=NO_WINDOW, start_new_session=os.name == "posix")


def listen(p: subprocess.Popen, keep: int = 20) -> tuple[queue.Queue, deque, list[threading.Thread]]:
    """Reads both outputs in threads: the lines of the first one, ending with None, and the last pieces of the second."""
    lines: queue.Queue[bytes | None] = queue.Queue()
    printed: deque[bytes] = deque(maxlen=keep)

    def out() -> None:
        for line in p.stdout:
            lines.put(line)
        lines.put(None)

    def errors() -> None:
        while piece := p.stderr.read1(4096):
            printed.append(piece)

    readers = [threading.Thread(target=f, daemon=True) for f in (out, errors)]
    for t in readers:
        t.start()
    return lines, printed, readers


def kill(p: subprocess.Popen) -> None:
    """The process and those it started, as far as the system can tell."""
    if os.name == "posix":
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    elif p.poll() is None:
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, timeout=10, creationflags=NO_WINDOW)
        except (OSError, subprocess.TimeoutExpired):
            pass
    p.kill()
    p.wait()


def stop(p: subprocess.Popen, readers: list[threading.Thread]) -> None:
    """Kills it and closes its pipes."""
    kill(p)
    for t in readers:
        t.join(1)
    # A program left running by the child may still hold a pipe, and closing it here would wait for that program.
    for f in (p.stdin, *(f for t, f in zip(readers, (p.stdout, p.stderr)) if not t.is_alive())):
        try:
            f.close()
        except OSError:
            pass
