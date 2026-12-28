"""Runs one function of a `protocol.py` in a process of its own. It only talks with `worker.py`, by lines of JSON.
It imports nothing from the application, so a protocol cannot depend on what is inside."""
import dataclasses
import json
import linecache
import os
import sys
import traceback

FILE = "protocol.py"
# What the protocol prints goes to the error output: the real one is only for the messages.
channel = os.fdopen(os.dup(1), "w", encoding="utf-8")
os.dup2(2, 1)
sys.stdout = sys.stderr
source = os.fdopen(os.dup(0), "r", encoding="utf-8")


@dataclasses.dataclass
class Request:
    system: str = ""
    messages: object = dataclasses.field(default_factory=list)
    schema: object = None


@dataclasses.dataclass
class Answer:
    text: str


@dataclasses.dataclass
class Ask:
    text: str


@dataclasses.dataclass
class Proposal:
    summary: str = ""
    statements: list = dataclasses.field(default_factory=list)
    weights: dict = dataclasses.field(default_factory=dict)
    reasons: dict = dataclasses.field(default_factory=dict)


def say(message):
    channel.write(json.dumps(message) + "\n")
    channel.flush()


def call(name, *args, **options):
    say({"call": name, "args": args, "options": options})
    answer = json.loads(source.readline())
    if "error" in answer:
        raise ValueError(answer["error"])
    return answer["result"]


class Context:
    """The round, as data. `weights` is a dictionary of NumPy arrays, and `field` gives the same texts as a template.

    Besides what `data()` of the application lists, for any network:
    - `task`: {"name", "task", "description", "inputs"} of the card of the model.
    - `metric_info`: [{"id", "label", "unit", "better" ("max" or "min"), "min", "max" (None: no limit)}].
    - `blocks`: the layers nested in blocks, each {"id", "name", "kind", "params", "children"?, "layer"?}. None unless there are
      more than 30 layers.
    - `examples`: at most 200 of those that may be seen, the worst first: {"id", "x" (at most 64 values), "target", "output",
      "error", "ok"}, each key only where it is known; "id" is the number that the texts and `activations` use. Those of the built-in 2D MLP are {"x", "class", "predicted"}.
    """

    def __init__(self, data, weights):
        self.__dict__.update(data)
        self.weights = weights

    def field(self, name, **options):
        return call("field", name, **options)

    def query(self, tool, args):
        result, self.left = call("query", tool, args)
        return result

    def trial(self, statements):
        result, self.left = call("query", "try", {"statements": list(statements)})
        return result


def main():
    import numpy as np
    job = json.loads(source.readline())
    with np.load(job["weights"], allow_pickle=False) as f:
        weights = {name: f[f"a{i}"] for i, name in enumerate(job["names"])}
    linecache.cache[FILE] = (len(job["code"]), None, job["code"].splitlines(True), FILE)
    space = {"__name__": "protocol", "__file__": FILE, "Request": Request, "Answer": Answer, "Ask": Ask, "Proposal": Proposal}
    exec(compile(job["code"], FILE, "exec"), space)
    ctx = Context(job["context"], weights)
    for key, value in job["more"].items():  # Beside the rest, not in `__dict__`, which protocols may save or send whole.
        setattr(Context, key, value)
    out = space["request"](ctx) if job["hook"] == "request" else space["reply"](ctx, Answer(job["answer"]))
    kind = type(out).__name__
    if type(out) not in (Request, Ask, Proposal):
        return {"kind": kind}
    data = {f.name: getattr(out, f.name) for f in dataclasses.fields(out)}
    if isinstance(out, Proposal):
        # Tensors, arrays and lists all become arrays. Rows of different length are told as an error by NumPy.
        arrays = {str(k): np.asarray(v.detach().cpu() if hasattr(v, "detach") else v, dtype=np.float64) for k, v in dict(out.weights or {}).items()}
        np.savez(job["results"], **{f"a{i}": v for i, v in enumerate(arrays.values())})
        data["weights"] = list(arrays)
        data["statements"] = [s if isinstance(s, dict) else str(s) for s in out.statements or []]
        data["reasons"] = {str(k): str(v) for k, v in dict(out.reasons or {}).items()}
    return {"kind": kind, "data": data}


try:
    say({"done": main()})
except BaseException as e:
    line = e.lineno if isinstance(e, SyntaxError) and e.filename == FILE else next(
        (f.lineno for f in reversed(traceback.extract_tb(e.__traceback__)) if f.filename == FILE), None)
    say({"failed": {"line": line, "text": f"{type(e).__name__}: {e.msg if isinstance(e, SyntaxError) else e}"[:500]}})
