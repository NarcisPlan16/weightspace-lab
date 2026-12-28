"""What measuring some weights gives, the same for any network:

    {"split": "val", "metrics": {"error": 0.12}, "measured_with": {"network": "…", "evaluation": "…"},
     "examples": [{"id": 0, "ok": True, "output": 1}], "views": [{"kind": "boundary", …}], "part": "explore"}

Only `split` and `metrics` are always there. An example is told from the others by its `id`, its position in the split; `ok`
says whether the network gets it right. A view is data for one of the panels that the interface knows. `part` is the half of
validation it was measured on, if it was only one."""
from __future__ import annotations

import hashlib
import json
from typing import Any

import torch

Result = dict[str, Any]
BROKEN = "broken"  # The only metric that needs two results: how many examples the second one gets wrong and the first did not.


def fingerprint(value: Any, *tensors: torch.Tensor) -> str:
    """The same for the same content. It says whether two results were measured with the same thing."""
    digest = hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())
    for t in tensors:
        digest.update(t.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()[:16]


def compare(base: Result, result: Result) -> tuple[list[int], list[int], list[int]]:
    """The examples fixed, broken and still wrong, by their `id`."""
    if base.get("part") != result.get("part"):
        raise ValueError("Results on different parts of validation cannot be compared.")
    before = {x["id"]: x["ok"] for x in base["examples"]}
    now = [(x["id"], before[x["id"]], x["ok"]) for x in result["examples"]]
    return ([i for i, a, b in now if b and not a], [i for i, a, b in now if a and not b], [i for i, a, b in now if not a and not b])


def score(metric: str, base: Result, result: Result) -> float:
    """The value of a metric. KeyError if the result does not have it, like one of a version saved long ago."""
    return len(compare(base, result)[1]) if metric == BROKEN else result["metrics"][metric]


def summary(result: Result) -> Result:
    """The figures of a result, without the detail: what the log keeps and what is told of each half of validation."""
    marks = [x["ok"] for x in result.get("examples", []) if "ok" in x]
    return {"metrics": result["metrics"], **({"examples": {"ok": sum(marks), "total": len(marks)}} if marks else {})}
