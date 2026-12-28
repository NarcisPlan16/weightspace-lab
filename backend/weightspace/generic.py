"""The adapter of any file of weights: it is explored and edited, but it is not known how to run it, so nothing is measured."""
from __future__ import annotations

import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import torch

from . import card as cards
from . import package, recognise, weights
from .adapters import FAMILIES, Adapter, Can, load_model
from .blocks import outline
from .card import Card
from .problem import Problem

MAX_CARD = 1_000_000  # Bytes.
NAMED = 100  # Inputs and internal memories that the LLM is told by name.


def load_weights(path: Path) -> weights.Weights:
    out = weights.read(path)
    if path.suffix.lower() == ".safetensors":
        # They are mapped from the file, which would stay open and change the model if it was edited.
        for found in (out.state, out.kept):
            for name, t in found.items():
                found[name] = t.clone()
    return out


def own(path: Path) -> bool:
    """Whether it is a file of one of the application's own formats, without reading its tensors."""
    if path.suffix.lower() == ".safetensors":
        return False
    try:
        with zipfile.ZipFile(path) as z:  # `torch.save` compresses nothing, and `weights.read` says what is wrong with others.
            entries = z.infolist()
        if any(x.compress_type != zipfile.ZIP_STORED for x in entries) or sum(x.file_size for x in entries) > path.stat().st_size:
            return False
        blob = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        return isinstance(blob, dict) and isinstance(blob.get("format"), str) and blob["format"] in FAMILIES
    except Exception:
        return False


def open_model(path: Path, card: Path, name: str) -> Adapter:
    if own(path):
        return load_model(path)
    try:
        found = load_weights(path)
    except Problem as e:
        raise Problem(f"“{path.name}”: {e.en}", f"«{path.name}»: {e.ca}", e.status) from None
    return Generic(found, card, name, path.suffix.lower())


def _unique(nodes: list[dict[str, Any]], taken: set[str]) -> None:
    """A module with weights of its own and others inside is a layer and a block with the same id: the block changes it."""
    for n in nodes:
        if n["kind"] != "layer":
            wanted, k = n["id"], 1
            while n["id"] in taken:
                n["id"] = f"{wanted}#{(k := k + 1)}"
            taken.add(n["id"])
        _unique(n.get("children", []), taken)


def _note(level: str, en: str, ca: str) -> recognise.Note:
    return {"level": level, "en": en, "ca": ca}


class Generic:
    family = "weights"
    can = Can(run=False, measure=False)
    origin = None

    def __init__(self, found: weights.Weights, card: Path, name: str, format: str):
        self.weights, self.state, self.locked, self.format = found, found.state, set(found.buffers), format
        self.recognised, self._notes = recognise.recognise(name, found)
        self._file = recognise._file_notes(found)  # Those that hold for any card.
        self.card, self.text, self.damaged = self.recognised, cards.write(self.recognised), None
        try:
            if card.is_file():
                if card.stat().st_size > MAX_CARD:
                    raise Problem("It is too large.", "És massa gran.", 422)
                text = card.read_text("utf-8-sig")
                self.use(self.checked(cards.read(text)), text)
        except Exception as e:  # The model opens all the same.
            en, ca = (e.en, e.ca) if isinstance(e, Problem) else ("It cannot be read.", "No es pot llegir.")
            self.damaged = _note("warning", f"“{card.name}” could not be used, and the card is the recognised one. {en}",
                                  f"No s'ha pogut fer servir «{card.name}», i la fitxa és la reconeguda. {ca}")

    def checked(self, card: Card) -> Card:
        recognise.check(card, self.weights)
        return card

    def use(self, card: Card, text: str) -> None:
        self.card, self.text, self.damaged = card, text, None

    @property
    def notes(self) -> list[recognise.Note]:
        card, found = self.card, self._notes
        if (card.network, card.task) != (self.recognised.network, self.recognised.task):
            # What was guessed to recognise it says nothing of another card.
            found = list(self._file)
            if card.network.kind != "layers":
                found.append(_note("warning", "The card does not say how the pieces of this network connect, so they are only listed.",
                                   "La fitxa no diu com es connecten les peces d'aquesta xarxa, i només es llisten."))
            if any(x.source == "assumed" for x in card.network.layers):
                found.append(_note("assumed", "The card marks some layers or activations as assumed.",
                                   "La fitxa marca algunes capes o activacions com a suposades."))
        if not any(x.source == "assumed" for x in card.network.layers):
            # The interface reminds of what is assumed while there is such a note: what is left to tell of the file is not.
            found = [*({**n, "level": "warning"} for n in self._file if n["level"] == "assumed"),
                     *(n for n in found if n["level"] != "assumed")]
        return [*([self.damaged] if self.damaged else []), *found]

    def described(self) -> tuple[dict[str, Any], list[recognise.Note]]:
        return cards.to_dict(self.card), self.notes

    def layers(self) -> list[dict[str, Any]]:
        out = recognise.layers_of(self.weights, self.card)
        for x in out:
            if x["id"] != recognise.ROOT:  # Inside a block, the rest of the id is already said.
                x["name"] = x["id"].rsplit(".", 1)[-1]
        return out

    def structure(self) -> dict[str, Any]:
        layers, flow = self.layers(), "series" if self.card.network.kind == "layers" else "unknown"
        tree = outline(layers, flow)
        _unique(tree, {x["id"] for x in layers})
        return {"family": self.family, "inputs": self.card.inputs, "layers": layers, "tree": tree, "flow": flow,
                "params": sum(x["size"] for x in layers), "note": self.card.description}

    def view(self) -> dict[str, Any]:
        return {}

    def metrics(self) -> list[dict[str, Any]]:
        return []

    def llm_task(self) -> str:
        card = self.card
        out = [f"Network: {card.name}.", f"Task: {'not known' if card.task == 'other' else card.task}."]
        if card.description:
            out.append(f"Description: {card.description}")
        if card.inputs:
            out.append(f"Inputs: {', '.join(card.inputs[:NAMED])}{', …' if len(card.inputs) > NAMED else ''}")
        out.append("Layers, one after another from input to output:" if card.network.kind == "layers" else
                   "Layers, in the order of the file. It is not known how they connect: do not take it that one feeds the next.")
        for x in self.layers():
            line = f"- {x['id']}: {x['type']}"
            if x["inputs"] is not None:
                line += f" {x['inputs']} -> {x['outputs']}"
            if x["activation"]:
                line += f", activation {x['activation']}"
            if x["source"] == "assumed":
                line += " (assumed)"
            out.append(line + "; " + ", ".join(f"{p['role']} {p['shape']}" for p in x["params"]))
        notes = [n for n in self.notes if n is not self.damaged]
        if notes:
            out += ["What is assumed and what to keep in mind:", *(f"- {n['en']}" for n in notes)]
        if self.locked:
            names = [n for n in self.state if n in self.locked]
            out.append(f"Internal memories, which cannot be changed: {', '.join(names[:NAMED])}{', …' if len(names) > NAMED else ''}.")
        out += ["In a linear layer weight[i, j] connects input j to output i. In a convolution weight[i, j, ...] is output i and "
                "input j, at a position of the kernel. In an embedding weight[i] is entry i.",
                "Nothing is measured: the application cannot run this network. There are no metrics, examples or results for any "
                "weights, and nothing will measure your proposal, whatever else is said about results or an evaluation. Do not "
                "claim that it improves anything."]
        return "\n".join(out)

    def llm_examples(self, result: dict[str, Any]) -> str:
        return ""

    def llm_effect(self, base: dict[str, Any], result: dict[str, Any]) -> str:
        return "Nothing was measured: the effect of this patch is not known."

    def pack(self, state: weights.State, path: Path) -> None:
        package.pack(path, self.weights, state, self.text, self.format)

    def save_card(self, card: Card, path: Path) -> None:
        """Writes the card of a model that is open, which takes it: its weights and versions stay as they are."""
        text = cards.write(self.checked(card))
        try:
            raw = text.encode("utf-8")
        except UnicodeError:
            raise Problem("The card has characters that cannot be saved.", "La fitxa té caràcters que no es poden desar.", 422) from None
        if len(raw) > MAX_CARD:
            raise Problem("The card is too large.", "La fitxa és massa gran.", 422)
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
            os.replace(temporary, path)
        except OSError:
            raise Problem(f"{path.name} could not be written. Close it if it is open in another program and try again.",
                          f"No s'ha pogut escriure {path.name}. Tanca'l si el tens obert en un altre programa i torna-ho a provar.",
                          409) from None
        finally:
            Path(temporary).unlink(missing_ok=True)
        self.use(card, text)
