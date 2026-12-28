"""The other side of `runner.py`: a process that keeps a `Bench` and answers by lines of JSON, with the tensors in files.
It may run with any Python that has torch and numpy."""
import json
import os
import queue
import sys
import threading
import time
import traceback

# This folder has modules with common names, such as `protocol`: the user's code must not find them.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != HERE]

channel = source = None  # Those of the messages, see `main`.


def say(message):
    channel.write(json.dumps(message) + "\n")
    channel.flush()


def listen(asked):
    """Always reading, so that the end of the application is noticed even in the middle of an endless loop."""
    try:
        for line in source:
            asked.put(line)
    finally:
        if os.name == "posix":
            if os.getpgrp() == os.getpid():
                os.killpg(0, 9)
        else:
            import subprocess
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(os.getpid())], capture_output=True)
        os._exit(0)


def prepare(job):
    """Imports what the bench needs. Returns its class and that of the errors, or says what is missing."""
    sys.path[:0] = job["paths"]
    try:
        for name in ("torch", "numpy"):
            try:
                module = __import__(name)
                if name == "torch" and not hasattr(module, "func"):
                    raise ImportError("torch %s is too old: 2.0 or later is needed" % module.__version__)
            except Exception as e:
                say({"unfit": name, "text": "%s: %s" % (type(e).__name__, e)})
                sys.exit(1)
        import importlib

        from weightspace.problem import Problem
        module, name = job["bench"].split(":")
        return getattr(importlib.import_module(module), name), Problem
    finally:
        for p in job["paths"]:
            sys.path.remove(p)


def load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


def build(cls, job):
    from pathlib import Path
    weights = load(job["weights"])
    folder = None if job["folder"] is None else Path(job["folder"])
    bench = cls(job["network"], weights["state"], weights["buffers"], folder, job["evaluation"], aliases=job["aliases"])
    return bench, weights["state"]


def answer(bench, original, call):
    """Runs one method. Returns what to say, and writes the tensor of the answer, if it has one."""
    import torch
    method, args = call["method"], dict(call["args"])
    if call["tensors"]:
        given = load(call["tensors"])
        if "state" in given:
            args["state"] = {**original, **given["state"]}
        if "x" in given:
            args["x"] = given["x"]
    out = getattr(bench, method)(**args)
    if method == "evaluate":
        sent = 0.0
        while True:
            try:
                progress = next(out)
            except StopIteration as end:
                return {"done": end.value}
            if time.monotonic() - sent >= 0.05:
                sent = time.monotonic()
                say({"progress": progress})
    value = None
    if isinstance(out, tuple):
        out, value = out
    if isinstance(out, torch.Tensor):
        torch.save({"value": out.detach().cpu().clone()}, call["out"])
        return {"done": value, "tensor": True}
    return {"done": out}


def failure(e, problem, folders):
    """An error as data. Of the user's code, with the last line of theirs that it went through."""
    if problem and isinstance(e, problem):
        return {"en": e.en, "ca": e.ca, "status": e.status}
    frames = [(f.filename, f.lineno) for f in traceback.extract_tb(e.__traceback__)]
    text = str(e)
    if isinstance(e, SyntaxError) and e.filename:
        frames.append((e.filename, e.lineno))
        text = e.msg
    own = [os.path.normcase(os.path.realpath(f)) + os.sep for f in folders if f]
    file, line = next(((os.path.basename(f), n) for f, n in reversed(frames)
                       if any(os.path.normcase(os.path.realpath(f)).startswith(o) for o in own)), (None, None))
    return {"type": type(e).__name__, "text": text[:500], "file": file, "line": line}


def main():
    # What the user's code prints or reads must not get mixed with the messages: they get descriptors of their own.
    global channel, source
    channel = os.fdopen(os.dup(1), "w", encoding="utf-8")
    source = os.fdopen(os.dup(0), "r", encoding="utf-8")
    os.dup2(2, 1)
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    sys.stdout = sys.stderr
    job = json.loads(source.readline())
    cls, problem = prepare(job)
    # Only now: on Windows, importing NumPy can hang while another thread is reading.
    asked = queue.Queue()
    threading.Thread(target=listen, args=(asked,), daemon=True).start()
    say({"ready": True})
    bench = original = None
    folders = [job["folder"], (job["evaluation"] or {}).get("folder")]
    while True:
        call = json.loads(asked.get())
        try:
            from weightspace.i18n import speak
            with speak(call["lang"]):
                if call["method"] == "build":
                    bench, original = build(cls, job)
                    reply = {"done": None}
                else:
                    reply = answer(bench, original, call)
            reply["metrics"] = getattr(bench, "metrics", None)
            line = json.dumps(reply)
        except BaseException as e:
            line = json.dumps({"failed": failure(e, problem, folders)})
            # Tells the other side that what was printed before the error has all been sent.
            try:
                sys.stdout.flush()
                sys.__stderr__.flush()
            except Exception:
                pass
            try:
                os.write(2, call["mark"].encode())
            except OSError:
                pass
        channel.write(line + "\n")
        channel.flush()


# Not when a process that the user's code starts, such as those of a DataLoader on Windows, imports this file again.
if __name__ == "__main__":
    main()
