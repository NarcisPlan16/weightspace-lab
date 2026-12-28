"""The built-in evaluation of the 2D MLP: points of the plane in two classes, told apart by whether the output, the
probability of class 1, reaches 0.5. Its view is the boundary between them."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch.nn import functional as F

from .i18n import tr
from .problem import Problem
from .results import Result, compare, fingerprint, summary

Data = dict[str, tuple[torch.Tensor, torch.Tensor]]  # Per split, the points and their classes.
Forward = Callable[[torch.Tensor], torch.Tensor]  # The output of the network, one number per point.
GRID = 72
NOT_FINITE = ("With these weights some activation gives non-finite values and the network cannot be evaluated.",
              "Amb aquests pesos, alguna activació dona valors no finits i la xarxa no es pot avaluar.")


class Classification:
    def __init__(self, data: Data):
        self.data = data
        x = torch.cat([data["val"][0], data["test"][0]])
        lo, hi = x.min(0).values - 0.3, x.max(0).values + 0.3
        self.bounds = [round(v, 3) for v in (*lo.tolist(), *hi.tolist())]
        self.fingerprint = fingerprint("classification-1", *(t for s in ("val", "test") for t in data[s]))

    def part_ids(self, part: str | None) -> list[int]:
        """The validation points of one half, or all of them. The halves are fixed and have the classes in equal shares."""
        y = self.data["val"][1]
        if part is None:
            return list(range(len(y)))
        if part not in ("explore", "confirm"):
            raise ValueError(f"Unknown part of validation: {part}")
        gen = torch.Generator().manual_seed(0)
        by_class = []
        for c in y.unique():
            ids = (y == c).nonzero().squeeze(1)
            by_class.append(ids[torch.randperm(len(ids), generator=gen)])
        return sorted(torch.cat(by_class)[part == "confirm"::2].tolist())

    def exploration(self) -> tuple[torch.Tensor, list[str]]:
        ids = self.part_ids("explore")
        return self.data["val"][0][ids], [f"(x, y, true class) = {self._points([i], 1)}" for i in ids]

    def mistakes(self, forward: Forward) -> tuple[torch.Tensor, torch.Tensor]:
        """The exploration points that are misclassified, and their classes."""
        ids = self.part_ids("explore")
        x, y = (t[ids] for t in self.data["val"])
        with torch.no_grad():
            wrong = (forward(x) >= 0.5).int() != y.int()
        return x[wrong], y[wrong]

    def loss(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Summed over the points."""
        return F.binary_cross_entropy_with_logits(logits.squeeze(-1), y.float(), reduction="sum")

    def view(self) -> dict[str, Any]:
        points = {
            split: {"x": [[round(v, 4) for v in p] for p in self.data[split][0].tolist()],
                    "y": self.data[split][1].int().tolist()}
            for split in ("val", "test")
        }
        return {"boundary": {"points": points, "bounds": self.bounds}}

    def _result(self, split: str, ids: list[int], pred: list[int], loss: float | None) -> Result:
        y = self.data[split][1].tolist()
        examples = [{"id": i, "ok": p == y[i], "output": p} for i, p in zip(ids, pred, strict=True)]

        def hits(side: int | None = None) -> float:
            marks = [x["ok"] for x in examples if side is None or y[x["id"]] == side]
            return sum(marks) * 100 / max(1, len(marks))

        return {"split": split, "metrics": {"accuracy": hits(), "recall0": hits(0), "recall1": hits(1), **({} if loss is None else {"loss": loss})},
                "examples": examples}

    def upgrade(self, old: dict[str, Any]) -> Result:
        return {**self._result(old["split"], list(range(len(old["pred"]))), old["pred"], old.get("loss")),
                "views": [{"kind": "boundary", "grid": old["grid"]}]}

    @torch.no_grad()
    def evaluate(self, forward: Forward, measured_with: dict[str, str], split: str, part: str | None):
        """Yields progress and returns the result, as `Adapter.evaluate` does."""
        if part is not None and split != "val":
            raise ValueError("Only validation is split into parts.")
        ids = self.part_ids(part) if split == "val" else list(range(len(self.data[split][1])))
        x, y = (t[ids] for t in self.data[split])
        p = forward(x)
        if not torch.isfinite(p).all():
            raise Problem(*NOT_FINITE, 422)
        pred = (p >= 0.5).int()
        loss = F.binary_cross_entropy(p.double().clamp(1e-7, 1 - 1e-7), y.double())
        result = {**self._result(split, ids, pred.tolist(), round(float(loss), 6)), "measured_with": measured_with,
                  **({"part": part} if part else {})}
        yield 0.1
        x0, y0, x1, y1 = self.bounds
        xs, rows = torch.linspace(x0, x1, GRID), []
        for i, yy in enumerate(torch.linspace(y0, y1, GRID)):
            line = forward(torch.stack([xs, yy.expand(GRID)], 1))
            if not torch.isfinite(line).all():
                raise Problem(*NOT_FINITE, 422)
            rows.append([round(v, 3) for v in line.tolist()])
            if i % 8 == 7:
                yield 0.1 + 0.9 * (i + 1) / GRID
        return {**result, "views": [{"kind": "boundary", "grid": rows}]}

    def metrics(self) -> list[dict[str, Any]]:
        percent = {"unit": "%", "better": "max", "min": 0, "max": 100, "integer": False, "example": 90}
        return [
            {"id": "accuracy", "label": tr("Validation accuracy", "Precisió de validació"), **percent},
            {"id": "recall0", "label": tr("Class 0 hits", "Encerts de la classe 0"), **percent},
            {"id": "recall1", "label": tr("Class 1 hits", "Encerts de la classe 1"), **percent},
            {"id": "loss", "label": tr("Loss (cross-entropy)", "Pèrdua (entropia creuada)"), "unit": "", "better": "min",
             "min": 0, "max": 100, "integer": False, "example": 0.2},
            {"id": "broken", "label": tr("Broken points", "Punts espatllats"), "unit": tr("points", "punts"), "better": "min", "min": 0,
             "max": len(self.data["val"][1]), "integer": True, "example": 3},
        ]

    def _points(self, ids: list[int], most: int) -> str:
        x, y = self.data["val"]
        more = f" and {len(ids) - most} more" if len(ids) > most else ""
        return ", ".join(f"({x[i][0]:.3f}, {x[i][1]:.3f}, {int(y[i])})" for i in ids[:most]) + more or "none"

    def llm_line(self, base: Result, result: Result) -> str:
        fixed, broken, _ = compare(base, result)
        now, before = (summary(r)["examples"] for r in (result, base))
        return (f"{now['ok']} correct out of {now['total']} (with the starting weights, {before['ok']}); "
                f"{len(fixed)} points fixed and {len(broken)} broken")

    def llm_effect(self, base: Result, result: Result) -> str:
        fixed, broken, still = compare(base, result)
        return "\n".join([f"Result: {self.llm_line(base, result)}.", "Points as (x, y, true class).",
                          f"Fixed ({len(fixed)}): {self._points(fixed, 60)}",
                          f"Broken ({len(broken)}): {self._points(broken, 60)}",
                          f"Still wrong ({len(still)}): {self._points(still, 60)}"])

    def llm_examples(self, result: Result) -> str:
        right, wrong = ([x["id"] for x in result["examples"] if x["ok"] == ok] for ok in (True, False))
        return "\n".join([f"Validation: {len(right)} correct out of {len(result['examples'])}.",
                          f"Misclassified points, as (x, y, true class): {self._points(wrong, 80)}",
                          f"Sample of correctly classified points: {self._points(right[:40], 40)}"])

    def llm_data(self, result: Result) -> list[dict[str, Any]]:
        """The points of a result as data, for a protocol in Python."""
        x, y = self.data["val"]
        return [{"x": [round(v, 4) for v in x[e["id"]].tolist()], "class": int(y[e["id"]]), "predicted": e["output"]}
                for e in result["examples"]]
