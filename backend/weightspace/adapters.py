"""Adaptadors: tot el que és específic d'una família de models viu aquí."""
from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from torch import nn

from .activations import resolve
from .architecture import CEILING, Layers, describe, params
from .problem import Problem
from .training import BROKEN, Recipe, fit, initial

State = dict[str, torch.Tensor]
Steps = Generator[float, None, dict[str, Any]]


class Adapter(Protocol):
    family: str
    state: State
    layers: Layers
    origin: dict[str, Any] | None

    def structure(self) -> dict[str, Any]: ...
    def with_network(self, layers: Layers, state: State, note: str, origin: dict[str, Any] | None) -> dict[str, Any]:
        """El fitxer d'un model nou amb una altra xarxa i les mateixes dades."""
    def evaluate(self, state: State, split: str) -> Steps:
        """Fa `yield` del progrés (0 a 1) i retorna el resultat."""
    def metrics(self) -> list[dict[str, Any]]:
        """Mètriques de validació que poden fer de criteri. `better` és "max" o "min"; la primera és la principal per defecte."""
    def score(self, metric: str, base: dict[str, Any], result: dict[str, Any]) -> float: ...
    def llm_context(self, state: State, result: dict[str, Any]) -> str: ...
    def llm_effect(self, base: dict[str, Any], result: dict[str, Any]) -> str:
        """Què ha arreglat i què ha espatllat una millora, amb detall."""
    def llm_line(self, base: dict[str, Any], result: dict[str, Any]) -> str:
        """El mateix en una línia."""


FORMAT = "weightspace-mlp-2d-1"
FORMAT_2 = "weightspace-mlp-2d-2"  # Una activació per capa, i l'origen si ve d'una proposta d'arquitectura.
GRID = 72
NOT_FINITE = "Amb aquests pesos, alguna activació dona valors no finits i la xarxa no es pot avaluar."


class MLP2D:
    family = "mlp-2d"

    def __init__(self, blob: dict[str, Any]):
        if blob.get("format") not in (FORMAT, FORMAT_2):
            raise ValueError("El fitxer no és un MLP 2D de WeightSpace Lab.")
        self.sizes: list[int] = blob["sizes"]
        hidden = self.sizes[1:-1]
        acts = blob["activations"] if blob["format"] == FORMAT_2 else [blob["activation"]] * len(hidden)
        self.layers: Layers = [{"units": n, "activation": a} for n, a in zip(hidden, acts, strict=True)]
        self._fns = [resolve(a) for a in acts]
        self.origin: dict[str, Any] | None = blob.get("origin")
        self.state: State = blob["state"]
        self.data: dict[str, tuple[torch.Tensor, torch.Tensor]] = blob["data"]
        self.note: str = blob.get("note", "")
        x = torch.cat([self.data["val"][0], self.data["test"][0]])
        lo, hi = x.min(0).values - 0.3, x.max(0).values + 0.3
        self.bounds = [round(v, 3) for v in (*lo.tolist(), *hi.tolist())]

    @classmethod
    def load(cls, path: Path) -> MLP2D:
        return cls(torch.load(path, map_location="cpu", weights_only=True))

    def with_network(self, layers: Layers, state: State, note: str, origin: dict[str, Any] | None) -> dict[str, Any]:
        """El fitxer d'un model nou amb una altra xarxa i les mateixes dades."""
        return {"format": FORMAT_2, "sizes": [self.sizes[0], *(x["units"] for x in layers), self.sizes[-1]],
                "activations": [x["activation"] for x in layers], "state": state, "data": self.data,
                "note": note, "origin": origin}

    def _logits(self, state: State, x: torch.Tensor) -> torch.Tensor:
        n = len(self.sizes) - 1
        for i in range(1, n + 1):
            x = x @ state[f"capa{i}.weight"].T + state[f"capa{i}.bias"]
            if i < n:
                x = self._fns[i - 1](x)
        return x.squeeze(-1)

    def _forward(self, state: State, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self._logits(state, x))

    def train(self, layers: Layers, recipe: Recipe) -> Steps:
        """Entrena una arquitectura des de zero, una vegada per llavor. La validació només mesura."""
        if "train" not in self.data:
            raise Problem("Aquest model no porta punts d'entrenament, i no s'hi pot entrenar cap arquitectura.", 422)
        layers = [{"units": x["units"], "activation": x["activation"]} for x in layers]
        net = MLP2D(self.with_network(layers, {}, "", None))
        (x, y), (vx, vy) = self.data["train"], self.data["val"]
        loss = nn.functional.binary_cross_entropy_with_logits
        runs, states = [], []
        for seed in range(recipe.seeds):
            steps = fit(net._logits, initial(net.sizes, seed), x, y, recipe)
            while True:
                try:
                    done = next(steps)
                except StopIteration as end:
                    state, step = end.value
                    break
                yield 0.97 * (seed + done) / recipe.seeds
            with torch.no_grad():
                out = net._logits(state, vx)
                run = {"seed": seed, "step": step, "correct": int(((out >= 0) == (vy > 0)).sum()),
                       "loss": round(float(loss(out.double(), vy.double())), 6),
                       "train_loss": round(float(loss(net._logits(state, x).double(), y.double())), 6)}
            if not np.isfinite([run["loss"], run["train_loss"]]).all():
                raise Problem(BROKEN, 422)
            runs.append(run)
            states.append(state)
        # La xarxa que es mostra és la mediana, no la millor, per no premiar la sort.
        median = sorted(range(len(runs)), key=lambda i: runs[i]["loss"])[(len(runs) - 1) // 2]
        steps = net.evaluate(states[median], "val")
        while True:
            try:
                yield 0.97 + 0.03 * next(steps)
            except StopIteration as end:
                val = end.value
                break
        hits = [r["correct"] for r in runs]
        return {"layers": layers, "params": params(layers, net.sizes[0], net.sizes[-1]), "runs": runs, "low": min(hits),
                "high": max(hits), "median": median, "state": states[median], "val": val}

    def structure(self) -> dict[str, Any]:
        n = len(self.sizes) - 1
        layers = []
        for i in range(1, n + 1):
            a, b = self.sizes[i - 1], self.sizes[i]
            layers.append({
                "id": f"capa{i}",
                "name": "Sortida" if i == n else f"Capa {i}",
                "type": "Linear",
                "inputs": a,
                "outputs": b,
                "activation": "sigmoid" if i == n else self.layers[i - 1]["activation"],
                "params": a * b + b,
                "weight": f"capa{i}.weight",
                "bias": f"capa{i}.bias",
            })
        return {
            "family": self.family,
            "inputs": ["x", "y"],
            "layers": layers,
            "params": sum(x["params"] for x in layers),
            "note": self.note,
        }

    def points(self) -> dict[str, Any]:
        return {
            split: {"x": [[round(v, 4) for v in p] for p in self.data[split][0].tolist()],
                    "y": self.data[split][1].int().tolist()}
            for split in ("val", "test")
        }

    @torch.no_grad()
    def evaluate(self, state: State, split: str) -> Steps:
        x, y = self.data[split]
        p = self._forward(state, x)
        if not torch.isfinite(p).all():
            raise Problem(NOT_FINITE, 422)
        pred = (p >= 0.5).int()
        loss = nn.functional.binary_cross_entropy(p.double().clamp(1e-7, 1 - 1e-7), y.double())
        result = {"split": split, "total": len(y), "correct": int((pred == y.int()).sum()),
                  "loss": round(float(loss), 6), "pred": pred.tolist()}
        yield 0.1
        x0, y0, x1, y1 = self.bounds
        xs, rows = torch.linspace(x0, x1, GRID), []
        for i, yy in enumerate(torch.linspace(y0, y1, GRID)):
            line = self._forward(state, torch.stack([xs, yy.expand(GRID)], 1))
            if not torch.isfinite(line).all():
                raise Problem(NOT_FINITE, 422)
            rows.append([round(v, 3) for v in line.tolist()])
            if i % 8 == 7:
                yield 0.1 + 0.9 * (i + 1) / GRID
        result["grid"] = rows
        return result

    def metrics(self) -> list[dict[str, Any]]:
        percent = {"unit": "%", "better": "max", "min": 0, "max": 100, "integer": False, "example": 90}
        return [
            {"id": "accuracy", "label": "Precisió de validació", **percent},
            {"id": "recall0", "label": "Encerts de la classe 0", **percent},
            {"id": "recall1", "label": "Encerts de la classe 1", **percent},
            {"id": "loss", "label": "Pèrdua (entropia creuada)", "unit": "", "better": "min", "min": 0, "max": 100,
             "integer": False, "example": 0.2},
            {"id": "broken", "label": "Punts espatllats", "unit": "punts", "better": "min", "min": 0,
             "max": len(self.data["val"][1]), "integer": True, "example": 3},
        ]

    def arch_metrics(self) -> list[dict[str, Any]]:
        """Les de validació i, com que canvia l'arquitectura, la mida i el que es guanya o es perd respecte de la referència."""
        cut = {"unit": "%", "better": "max", "min": 0, "max": 100, "integer": False, "example": 50}
        return [*self.metrics(),
                {"id": "params", "label": "Paràmetres", "unit": "", "better": "min", "min": 1, "max": CEILING,
                 "integer": True, "example": 40},
                {"id": "params_cut", "label": "Reducció de paràmetres", **cut},
                {"id": "ops_cut", "label": "Reducció d'operacions per predicció", **cut},
                {"id": "drop", "label": "Precisió perduda respecte de la referència", "unit": "p. p.", "better": "min",
                 "min": 0, "max": 100, "integer": False, "example": 1}]

    def score(self, metric: str, base: dict[str, Any], result: dict[str, Any]) -> float:
        if metric == "loss":
            return result["loss"]
        if metric == "broken":
            return len(self._diff(base, result)[1])
        if metric == "accuracy":
            return result["correct"] * 100 / result["total"]
        side = int(metric[-1])
        hits = [p == side for p, t in zip(result["pred"], self.data["val"][1].tolist()) if t == side]
        return sum(hits) * 100 / max(1, len(hits))

    def _diff(self, base: dict[str, Any], result: dict[str, Any]) -> tuple[list[int], list[int], list[int]]:
        ok = [(a == t, b == t) for a, b, t in zip(base["pred"], result["pred"], self.data["val"][1].tolist())]
        return ([i for i, o in enumerate(ok) if o == (False, True)], [i for i, o in enumerate(ok) if o == (True, False)],
                [i for i, o in enumerate(ok) if o == (False, False)])

    def _points(self, ids: list[int], most: int) -> str:
        x, y = self.data["val"]
        more = f" i {len(ids) - most} més" if len(ids) > most else ""
        return ", ".join(f"({x[i][0]:.3f}, {x[i][1]:.3f}, {int(y[i])})" for i in ids[:most]) + more or "cap"

    def llm_line(self, base: dict[str, Any], result: dict[str, Any]) -> str:
        fixed, broken, _ = self._diff(base, result)
        return (f"{result['correct']} encerts de {result['total']} (amb els pesos de partida, {base['correct']}); "
                f"{len(fixed)} punts arreglats i {len(broken)} espatllats")

    def llm_effect(self, base: dict[str, Any], result: dict[str, Any]) -> str:
        fixed, broken, still = self._diff(base, result)
        return "\n".join([f"Resultat: {self.llm_line(base, result)}.", "Punts com a (x, y, classe real).",
                          f"Arreglats ({len(fixed)}): {self._points(fixed, 60)}",
                          f"Espatllats ({len(broken)}): {self._points(broken, 60)}",
                          f"Encara malament ({len(still)}): {self._points(still, 60)}"])

    def arch_context(self) -> str:
        n = {k: len(v[1]) for k, v in self.data.items()}
        return ("Tasca: classificar punts (x, y) en les classes 0 i 1 amb un MLP d'entrada 2 i sortida 1, sigmoide.\n"
                f"Dades: {n.get('train', 0)} punts per entrenar i {n['val']} de validació. "
                "Tots els resultats són de validació.")

    def arch_line(self, t: dict[str, Any], known: bool = True) -> str:
        """El resultat d'entrenar una arquitectura, en una línia. Amb `known` fals no diu quina és."""
        r = t["runs"][t["median"]]
        hits = f"{t['low']} encerts" if t["low"] == t["high"] else f"entre {t['low']} i {t['high']} encerts"
        name = f"{describe(t['layers'])}, {t['params']} paràmetres: " if known else ""
        return (f"{name}{hits} de {t['val']['total']} segons la llavor; pèrdua {r['train_loss']:.4g} a l'entrenament "
                f"i {r['loss']:.4g} a validació")

    def arch_effect(self, t: dict[str, Any], ref: dict[str, Any] | None = None, known: bool = True) -> str:
        y = self.data["val"][1].tolist()
        lines = [self.arch_line(t, known) + ".", "Punts de validació com a (x, y, classe real):"]
        if ref:
            fixed, broken, _ = self._diff(ref["val"], t["val"])
            lines += [f"Arreglats respecte de la referència ({len(fixed)}): {self._points(fixed, 40)}",
                      f"Espatllats respecte de la referència ({len(broken)}): {self._points(broken, 40)}"]
        wrong = [i for i, p in enumerate(t["val"]["pred"]) if p != y[i]]
        return "\n".join([*lines, f"Mal classificats ({len(wrong)}): {self._points(wrong, 60)}"])

    def test_of(self, t: dict[str, Any]) -> dict[str, Any]:
        """La prova d'una arquitectura entrenada. Només es mesura en desar."""
        net = MLP2D(self.with_network(t["layers"], t["state"], "", None))
        steps = net.evaluate(t["state"], "test")
        while True:
            try:
                next(steps)
            except StopIteration as end:
                return end.value

    def _activations(self) -> str:
        acts = [x["activation"] for x in self.layers]
        if len(set(acts)) == 1:
            return f"activació {acts[0]}"
        return f"activacions per capa {', '.join(acts)}" if acts else "sense capes ocultes"

    def llm_context(self, state: State, result: dict[str, Any]) -> str:
        x, y = self.data["val"]
        lines = [
            f"Xarxa: MLP {'-'.join(map(str, self.sizes))}, {self._activations()}, sortida sigmoide.",
            "Tasca: classificar punts (x, y) en les classes 0 i 1. La sortida és P(classe 1), amb llindar 0,5.",
            "weight[i][j] connecta l'entrada j amb la neurona i. bias[i] és el biaix de la neurona i.",
            "", "Pesos actuals:",
        ]
        for name, t in state.items():
            vals = np.round(t.double().numpy(), 4).tolist()
            lines.append(f"{name} (forma {list(t.shape)}): {vals}")
        lines += ["", f"Validació: {result['correct']} encerts de {result['total']}.",
                  "Punts mal classificats, com a (x, y, classe real):"]
        wrong = [i for i, p in enumerate(result["pred"]) if p != int(y[i])]
        lines += [f"({x[i][0]:.3f}, {x[i][1]:.3f}, {int(y[i])})" for i in wrong[:80]]
        lines += ["", "Mostra de punts ben classificats:"]
        right = [i for i, p in enumerate(result["pred"]) if p == int(y[i])]
        lines += [f"({x[i][0]:.3f}, {x[i][1]:.3f}, {int(y[i])})" for i in right[:40]]
        return "\n".join(lines)


def moons(n: int, noise: float, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    t = rng.uniform(0, np.pi, n)
    y = np.arange(n) % 2
    x = np.where(y == 0, np.cos(t), 1 - np.cos(t))
    z = np.where(y == 0, np.sin(t), 0.5 - np.sin(t))
    pts = np.stack([x, z], 1) + rng.normal(0, noise, (n, 2))
    return torch.tensor(pts, dtype=torch.float32), torch.tensor(y, dtype=torch.int64)


def train_example(path: Path, seed: int = 7, steps: int = 150) -> None:
    """Entrena l'MLP d'exemple. S'atura aviat a propòsit perquè hi hagi marge de millora."""
    rng = np.random.default_rng(seed)
    data = {"train": moons(400, 0.2, rng), "val": moons(200, 0.2, rng), "test": moons(200, 0.2, rng)}
    sizes = [2, 8, 8, 1]
    gen = torch.Generator().manual_seed(seed)
    state: State = {}
    for i in range(1, len(sizes)):
        a, b = sizes[i - 1], sizes[i]
        state[f"capa{i}.weight"] = torch.randn(b, a, generator=gen) / a**0.5
        state[f"capa{i}.bias"] = torch.zeros(b)
    blob = {"format": FORMAT, "sizes": sizes, "activation": "tanh", "state": state, "data": data,
            "note": f"MLP d'exemple entrenat {steps} passos amb dades sintètiques (dues llunes, llavor {seed})."}
    model = MLP2D(blob)
    for p in state.values():
        p.requires_grad_(True)
    opt = torch.optim.SGD(list(state.values()), lr=0.1)
    x, y = data["train"]
    for _ in range(steps):
        opt.zero_grad()
        nn.functional.binary_cross_entropy(model._forward(state, x), y.float()).backward()
        opt.step()
    blob["state"] = {k: v.detach().clone() for k, v in state.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, path)
