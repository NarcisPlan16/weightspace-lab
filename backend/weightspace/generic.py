"""The adapter of any file of weights: it is explored and edited, and it runs and is measured if its card says how to compute
the network and which evaluation to use.

Opening one runs no code and reads no data: what computes is built the first time it is needed, and what only it can tell (the
metrics, whether validation has halves) is kept in `info.json` for the next time."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import zipfile
from collections.abc import Generator
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from . import card as cards
from . import package, recognise, weights
from .activations import canonical
from .adapters import FAMILIES, Adapter, Can, load_model
from .allowed import Allowed
from .blocks import outline
from .card import Card
from .i18n import speak, tr
from .llm import is_local
from .network import can_run
from .problem import Problem
from .remote import Remote
from .results import BROKEN, check_metrics, compare, fingerprint, told

if TYPE_CHECKING:  # At run time it would be a cycle: the library of evaluations imports, far down, what imports this.
    from .evaluations import Evaluations

MAX_CARD = 1_000_000  # Bytes.
NAMED = 100  # Inputs and internal memories that the LLM is told by name.
SHOWN = 20  # Examples that the LLM is told one by one.
TOLD = ("These weights could not be measured: the network or its evaluation failed, or gave values that are not finite. "
        "The detail is only for the user.")
REMEMBERED = 10  # Evaluations and networks whose metrics and sizes are kept, to go back to them without running.


@dataclass
class Home:
    """What a model needs from the application to be measured."""
    evaluations: Evaluations
    allowed: Allowed
    secrets: Path | None = None
    forbidden: frozenset[str] = frozenset()  # The names of the keys of the LLM providers, which no evaluation server gets.


def _stamp(path: Path) -> list[Any]:
    try:
        found = path.stat()
    except OSError:
        return [str(path), None]
    return [str(path), found.st_size, found.st_mtime_ns]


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


def open_model(path: Path, card: Path, name: str, home: Home | None = None, sha: str = "", info: Path | None = None) -> Adapter:
    if own(path):
        return load_model(path)
    try:
        found = load_weights(path)
    except Problem as e:
        raise Problem(f"“{path.name}”: {e.en}", f"«{path.name}»: {e.ca}", e.status) from None
    return Generic(found, card, name, path.suffix.lower(), home, sha, info)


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
    origin = None

    def __init__(self, found: weights.Weights, card: Path, name: str, format: str, home: Home | None = None, sha: str = "",
                 info: Path | None = None):
        """Without `home` it cannot be run nor measured. `info` is where what was learnt by running is kept."""
        self.weights, self.state, self.locked, self.format = found, found.state, set(found.buffers), format
        self.name, self.card_path, self.home, self.sha, self._info_path = name, card, home, sha, info
        self.aliases = {other: kept for kept, others in found.shared.items() for other in others}
        self.recognised, self._notes = recognise.recognise(name, found)
        self._file = recognise._file_notes(found)  # Those that hold for any card.
        self._lock = threading.RLock()
        self._bench: Any = None
        self._built: Any = None
        self._cache: dict[str, Any] | None = None
        self._halved = False
        self._load_card()

    def _load_card(self) -> None:
        self.card, self.text, self.damaged = self.recognised, cards.write(self.recognised), None
        self._card_stamp = _stamp(self.card_path)
        card = self.card_path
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

    def _sync(self) -> None:
        """The card may be open in an editor."""
        if self.home and _stamp(self.card_path) != self._card_stamp:
            with self._lock:
                self._load_card()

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
            if card.network.kind == "python":
                found.append(_note("info", "The network is computed by its code, so its pieces are only listed.",
                                   "La xarxa la calcula el seu codi, i les peces només es llisten."))
            elif card.network.kind != "layers":
                found.append(_note("warning", "The card does not say how the pieces of this network connect, so they are only listed.",
                                   "La fitxa no diu com es connecten les peces d'aquesta xarxa, i només es llisten."))
            if any(x.source == "assumed" for x in card.network.layers):
                found.append(_note("assumed", "The card marks some layers or activations as assumed.",
                                   "La fitxa marca algunes capes o activacions com a suposades."))
        if not any(x.source == "assumed" for x in card.network.layers):
            # The interface reminds of what is assumed while there is such a note: what is left to tell of the file is not.
            found = [*({**n, "level": "info"} for n in self._file if n["level"] == "assumed"),
                     *(n for n in found if n["level"] != "assumed")]
        data = [{k: n[k] for k in ("level", "en", "ca")} for n in (self._known_info() or {}).get("notes", [])]
        return [*([self.damaged] if self.damaged else []), *found, *data]

    def described(self) -> tuple[dict[str, Any], list[recognise.Note]]:
        self._sync()
        return cards.to_dict(self.card), self.notes

    def layers(self) -> list[dict[str, Any]]:
        return recognise.layers_of(self.weights, self.card)

    def structure(self) -> dict[str, Any]:
        layers, flow = self.layers(), "series" if self.card.network.kind == "layers" else "unknown"
        # Inside a block, the rest of the id is already said.
        tree = outline([{**x, "name": x["name"].rsplit(".", 1)[-1]} for x in layers], flow)
        _unique(tree, {x["id"] for x in layers})
        return {"family": self.family, "inputs": self.card.inputs, "layers": layers, "tree": tree, "flow": flow,
                "params": sum(x["size"] for x in layers), "note": ""}

    def view(self) -> dict[str, Any]:
        return {}  # The views come with each result.

    # What is used, without running anything.

    def _network(self) -> dict[str, Any]:
        return asdict(self.card.network)

    def _unrunnable(self) -> Problem | None:
        return can_run(self._network(), {*self.state, *self.aliases})

    def _evaluation(self) -> dict[str, Any] | None:
        """The evaluation of the card as the library shows it, with `error` if it cannot be used."""
        eid = self.card.evaluation
        if not self.home or not eid:
            return None
        try:
            return self.home.evaluations.show(eid)
        except Problem as e:
            return {"id": eid, "name": eid, "kind": None, "path": "", "spec": {}, "error": e.message}

    def _usable(self) -> dict[str, Any] | None:
        found = self._evaluation()
        return found if found and not found["error"] else None

    @staticmethod
    def _endpoint(evaluation: dict[str, Any] | None) -> dict[str, str] | None:
        return evaluation["spec"].get("endpoint") if evaluation else None

    def _code(self) -> dict[str, Path]:
        """The .py files of the model: those of its folder, or only the one it enters by if it is a loose file."""
        folder = self.card_path.parent
        if self.card_path.name == cards.FILE:
            return package.code_of(folder) if folder.is_dir() else {}
        file = self.card.network.entry.rpartition(":")[0]
        found = folder / file if file and package.plain(file) else None
        return {file: found} if self.card.network.kind == "python" and found and found.is_file() else {}

    def _signature(self, evaluation: dict[str, Any] | None) -> list[Any]:
        """Changes when a file that what computes depends on does."""
        from .evaluations import files_of, is_absolute

        out = [_stamp(self.card_path), *map(_stamp, self._code().values())]
        if evaluation:
            folder = Path(evaluation["path"])
            out += [_stamp(p) for p in files_of(folder)]
            data = evaluation["spec"].get("data")
            if data and is_absolute(data):
                out.append(_stamp(Path(data)))
        return out

    def _network_print(self) -> str:
        net = self.card.network
        layers = [(x.type, x.params, canonical(x.activation) if x.activation else "") for x in net.layers]
        code = {name: p.read_bytes().replace(b"\r\n", b"\n").decode("utf-8", "replace") for name, p in self._code().items()}
        return fingerprint([net.kind, layers, net.entry, code])

    # What running has told, kept for when the model is opened again.

    def _read_cache(self) -> dict[str, Any]:
        if self._cache is None:
            try:
                self._cache = json.loads(self._info_path.read_text("utf-8"))
                assert isinstance(self._cache["signature"], list)
            except Exception:
                self._cache = {}
            self._halved = bool((self._cache.get("info") or {}).get("halves"))
        return self._cache

    def _write_cache(self, cache: dict[str, Any]) -> None:
        self._cache = cache
        if not self._info_path:
            return
        tmp = self._info_path.with_suffix(".tmp")
        with suppress(OSError):  # It is only to save time.
            self._info_path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(cache, ensure_ascii=False), "utf-8")
            os.replace(tmp, self._info_path)

    def _fingerprints(self, evaluation: dict[str, Any] | None = None) -> dict[str, str] | None:
        """What measures now, without the version of a server. The data is hashed only if something changed since it was kept."""
        evaluation = evaluation or self._usable()
        if not evaluation or (self._unrunnable() and not self._endpoint(evaluation)):
            return None
        try:
            signature = self._signature(evaluation)
            cache = self._read_cache()
            if cache.get("signature") == signature:
                return cache["prints"]
            prints = {"network": self._network_print(), "evaluation": self.home.evaluations.fingerprint(evaluation["id"])}
        except (Problem, OSError):
            return None
        if cache.get("prints") == prints:  # Only dates changed.
            self._write_cache({**cache, "signature": signature})
        else:
            known = cache.get("known", {})
            self._cache = {"signature": signature, "prints": prints, "known": known}
            if info := known.get(f"{prints['network']}-{prints['evaluation']}"):
                self._cache["info"] = info
        return prints

    def _known_info(self) -> dict[str, Any] | None:
        """What `info()` told of the network and evaluation of now, or None if it has not run since they changed."""
        if not self.home or not (cache := self._read_cache()) or not cache.get("info"):
            return None
        return cache["info"] if self._fingerprints() == cache["prints"] else None

    def _keep_info(self, evaluation: dict[str, Any], info: dict[str, Any]) -> None:
        with self._lock:
            if prints := self._fingerprints(evaluation):
                old = self._known_info() or {}
                info = {k: v for k, v in info.items() if k != "models"}
                # An evaluation.py only says that its examples have hits once it has measured: what was learnt is not forgotten.
                if broken := [m for m in old.get("metrics", []) if m["id"] == BROKEN]:
                    info["metrics"] = [*(m for m in info["metrics"] if m["id"] != BROKEN), *broken]
                self._halved = bool(info["halves"])
                key = f"{prints['network']}-{prints['evaluation']}"
                known = {k: v for k, v in self._read_cache().get("known", {}).items() if k != key}
                known = dict([*known.items(), (key, info)][-REMEMBERED:])
                self._write_cache({"signature": self._signature(evaluation), "prints": prints, "info": info, "known": known})

    @property
    def measured_with(self) -> dict[str, str] | None:
        self._sync()
        prints = self._fingerprints() if self.home else None
        if not prints:
            return None
        version = (self._read_cache().get("info") or {}).get("version") if self._read_cache().get("prints") == prints else None
        return {**prints, "evaluation": fingerprint([prints["evaluation"], version])} if version else prints

    @property
    def measured_name(self) -> str:
        found = self._evaluation()
        return found["name"] if found else ""

    @property
    def can(self) -> Can:
        if not self.home:
            return Can(run=False, measure=False)
        self._sync()
        run = self._unrunnable() is None
        evaluation = self._usable()
        endpoint = self._endpoint(evaluation)
        measure = bool(evaluation and (run or endpoint))
        known = self._known_info() if measure else None
        info = known or {}
        # Once validation had halves it goes on counting as split until something measures anew: a file edited in the middle of
        # a run must not give the confirmation half to whoever only explores.
        halves = bool(info.get("halves")) if known else measure and self._halved
        local = run and not endpoint and bool(info.get("sizes", {}).get("val"))
        return Can(run=run, measure=measure, inspect=local, examples=any(m["id"] == BROKEN for m in info.get("metrics", [])),
                   halves=halves, on_demand=True)

    def evaluating(self) -> dict[str, Any]:
        self._sync()
        found = self._evaluation()
        info = self._known_info() or {}
        key = self.measured_with if info else None
        endpoint = self._endpoint(found if found and not found["error"] else None)
        allow = None
        if endpoint and not self._allowed(endpoint["url"]):
            allow = {"url": endpoint["url"], "key_env": endpoint["key_env"],
                     "bytes": sum(t.numel() * t.element_size() for t in self.state.values())}
        sizes = info.get("sizes")
        return {"id": self.card.evaluation or None, "name": found["name"] if found else "", "kind": found["kind"] if found else None,
                "error": found["error"] if found else None, "sizes": sizes, "allow": allow,
                "key": f"{key['network']}-{key['evaluation']}" if key else None}

    def running(self) -> dict[str, Any]:
        self._sync()
        why = self._unrunnable()
        found = self._evaluation()
        kind = self.card.network.kind
        return {"kind": kind, "error": why.message if why else None,
                "code": kind == "python" or bool(found and found["kind"] == "python")}

    def known(self, original: dict[str, Any] | None) -> dict[str, Any] | None:
        """The figure of the card against the one measured of the original weights, which tells whether it is computed well."""
        k = self.card.known
        if not k:
            return None
        label = next((m["label"] for m in self.metrics() if m["id"] == k.metric), k.metric)
        value = ((original or {}).get(k.split) or {}).get("metrics", {}).get(k.metric)
        return {"metric": k.metric, "label": label, "value": k.value, "split": k.split, "measured": value,
                "ok": None if value is None else abs(value - k.value) <= k.tolerance * abs(k.value) + 1e-12}

    # What computes.

    def _built_bench(self, evaluation: dict[str, Any] | None) -> Any:
        """Here or, if there is code of the user, in a process. Built again when its files change."""
        from .bench import Bench
        from .evaluations import SECONDS
        from .runner import Runner

        evaluation = None if self._endpoint(evaluation) else evaluation
        with self._lock:
            signature = [self._signature(evaluation), bool(evaluation)]
            if self._bench is None or self._built != signature:
                self.close()
                network = None if self._unrunnable() else self._network()
                given = evaluation and {"spec": evaluation["spec"], "folder": evaluation["path"]}
                args = (network, self.state, {}, self.card_path.parent, given)  # `state` has the internal memories too.
                if self.card.network.kind == "python" or evaluation and evaluation["kind"] == "python":
                    spec = evaluation["spec"] if evaluation else {}
                    self._bench = Runner(*args, python=self.card.network.python, seconds=spec.get("seconds") or SECONDS,
                                         aliases=self.aliases)
                else:
                    self._bench = Bench(*args, aliases=self.aliases)
                self._built = signature
            return self._bench

    def close(self) -> None:
        with self._lock:
            bench, self._bench = self._bench, None
        if bench:
            bench.close()

    def _allowed(self, url: str) -> bool:
        return is_local(url) or self.home.allowed.has(self.sha, url)

    def permit(self) -> None:
        """Before anything leaves the computer."""
        self._sync()
        endpoint = self._endpoint(self._usable())
        if endpoint and not self._allowed(endpoint["url"]):
            raise Problem(f"Measuring sends the weights to {endpoint['url']}, which you have not allowed for this model.",
                          f"Mesurar envia els pesos a {endpoint['url']}, i no ho has permès per a aquest model.", 403)

    def allow(self, url: str) -> None:
        self._sync()
        endpoint = self._endpoint(self._usable())
        if not endpoint or endpoint["url"] != url.rstrip("/"):
            raise Problem("The evaluation of this model no longer uses that address. Look at it again.",
                          "L'avaluació d'aquest model ja no fa servir aquesta adreça. Torna-la a mirar.", 409)
        self.home.allowed.add(self.sha, endpoint["url"])

    def _measuring(self) -> dict[str, Any]:
        """The evaluation that measures, or why nothing does."""
        self._sync()
        found = self._evaluation()
        if not found:
            raise Problem("This model has no evaluation: choose one.", "Aquest model no té cap avaluació: tria'n una.", 422)
        if found["error"]:
            raise Problem(found["error"], found["error"], 422)
        if not self._endpoint(found):
            if why := self._unrunnable():
                raise why
        self.permit()
        return found

    def _remote(self, evaluation: dict[str, Any]) -> Remote:
        """A new one each time, so that a server that has changed says so."""
        return Remote(evaluation["spec"], self.card.name, self.sha, self.state, self.home.secrets, forbidden=self.home.forbidden)

    def info(self) -> dict[str, Any]:
        """Asks what computes about the network and the evaluation, and keeps the answer."""
        evaluation = self._measuring()
        if self._endpoint(evaluation):
            remote = self._remote(evaluation)
            try:
                info = remote.info()
            finally:
                remote.close()
        else:
            info = self._built_bench(evaluation).info()
        self._keep_info(evaluation, info)
        return info

    def prepare(self) -> None:
        """Learns, if it is not known yet, what is needed before an LLM is told anything: above all whether there are halves."""
        if self.can.measure and self._known_info() is None:
            try:
                self.info()
            except Problem as e:
                raise self._private(e, self._usable())

    def _private(self, e: Problem, evaluation: dict[str, Any] | None) -> Problem:
        """What fails may quote data that an LLM must not see: the user's code and servers in what they print or raise, and a data
        file that cannot be read in the row it names."""
        if evaluation or self.card.network.kind == "python" or self._evaluation():
            e.told = TOLD
        return e

    def evaluate(self, state: weights.State, split: str, part: str | None = None) -> Generator[float, None, dict[str, Any]]:
        yield 0.0
        evaluation = self._measuring()
        remote = self._remote(evaluation) if self._endpoint(evaluation) else None
        try:
            bench = remote or self._built_bench(evaluation)
            if remote or self._known_info() is None:  # A server is asked each time: its version is part of what measures.
                # Loading the code of the user may take as long as measuring, and has to be cancelled alike.
                self._keep_info(evaluation, remote.info() if remote else (yield from bench.informing()))
            measured_with = self.measured_with  # Before measuring: a file edited meanwhile is another one.
            raw = yield from bench.evaluate(state, split, part)
        except Problem as e:
            raise self._private(e, evaluation)
        finally:
            if remote:
                remote.close()
        self._learn(evaluation, raw)
        return {"split": split, **raw, **({"part": part} if part else {}), **({"measured_with": measured_with} if measured_with else {})}

    def _learn(self, evaluation: dict[str, Any], raw: dict[str, Any]) -> None:
        """Examples that are all right or wrong make "broken" a metric."""
        info, examples = self._known_info(), raw.get("examples")
        if not info or not examples or not all("ok" in x for x in examples) or any(m["id"] == BROKEN for m in info["metrics"]):
            return
        broken = check_metrics([{"id": "one"}])[0] | {
            "id": BROKEN, "label": {"en": "Broken examples", "ca": "Exemples espatllats"}, "unit": {"en": "examples", "ca": "exemples"},
            "better": "min", "min": 0, "max": info["sizes"].get("val"), "integer": True, "example": 3}
        self._keep_info(evaluation, {**info, "metrics": [*info["metrics"], broken]})

    def definitions(self) -> list[dict[str, Any]]:
        """The metrics with their texts in both languages."""
        with suppress(Problem):
            self.prepare()
        return self.known_definitions()

    def known_definitions(self) -> list[dict[str, Any]]:
        """As `definitions`, without running anything to learn them."""
        return (self._known_info() or {}).get("metrics", [])

    def metrics(self) -> list[dict[str, Any]]:
        """Only those already known: asking for them must not run anything."""
        return told((self._known_info() or {}).get("metrics", [])) if self.home else []

    def upgrade(self, old: dict[str, Any]) -> dict[str, Any]:
        return old  # No result of this family is older than the common shape.

    # Looking inside.

    def _inside(self) -> Any:
        return self._built_bench(self._measuring())

    def _look(self, method: str, *args: Any) -> Any:
        """What the tools of an LLM look at."""
        try:
            return getattr(self._inside(), method)(*args)
        except Problem as e:
            raise self._private(e, self._usable())

    def exploration(self) -> tuple[torch.Tensor, list[str]]:
        return self._look("exploration")

    def activations(self, state: weights.State, layer: str, x: torch.Tensor) -> torch.Tensor:
        return self._look("activations", state, layer, x)

    def influence(self, state: weights.State, layer: str) -> torch.Tensor:
        return self._look("influence", state, layer)

    def example(self, state: weights.State, layer: str, id: int) -> dict[str, Any]:
        return self._inside().example(state, layer, id)

    def change(self, state: weights.State) -> dict[str, Any]:
        """How much the output moves from that of the original weights, for a network that runs and is not measured."""
        self._sync()
        if why := self._unrunnable():
            raise why
        evaluation = self._usable()
        return self._built_bench(None if self._endpoint(evaluation) else evaluation).change(state)

    def recorded(self) -> dict[str, Any]:
        """What the log of a proposal keeps of what measured it."""
        def texts(files: dict[str, Path]) -> dict[str, str]:
            return {name: p.read_bytes().decode("utf-8", "replace") for name, p in files.items()}

        self._sync()
        try:
            out: dict[str, Any] = {"network": {"card": self.text, "code": texts(self._code())}}
            if found := self._usable():
                prints = self.measured_with or {}
                out["evaluation"] = {"id": found["id"], "name": found["name"], "fingerprint": prints.get("evaluation"),
                                     "code": texts(package.code_of(Path(found["path"])))}
        except OSError:
            return {}
        return out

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
        out.append("In a linear layer weight[i, j] connects input j to output i. In a convolution weight[i, j, ...] is output i and "
                   "input j, at a position of the kernel. In an embedding weight[i] is entry i.")
        out += self._llm_measure()
        return "\n".join(out)

    def _llm_measure(self) -> list[str]:
        if not self.can.measure:
            return ["Nothing is measured: the application cannot run this network. There are no metrics, examples or results for any "
                    "weights, and nothing will measure your proposal, whatever else is said about results or an evaluation. Do not "
                    "claim that it improves anything."]
        found = self._usable()
        how = ("a server of the user" if self._endpoint(found) else "code of the user (evaluation.py)" if found["kind"] == "python" else
               f"the built-in {found['spec']['task']} evaluation")
        with speak("en"):
            metrics = [f"- {m['id']}: {m['label']}{' (' + m['unit'] + ')' if m['unit'] else ''}, "
                       f"{'higher' if m['better'] == 'max' else 'lower'} is better" for m in self.metrics()]
        computed = ("The server computes the network in its own way, which may not be the one described here." if self._endpoint(found)
                    else "The network is computed as described here; what is marked as assumed may be wrong.")
        return [f"Measured by {how}, on validation data. {computed}", *(["Metrics:", *metrics] if metrics else [])]

    def _figures(self, result: dict[str, Any], base: dict[str, Any] | None = None) -> str:
        def one(name: str, value: float) -> str:
            before = (base or {}).get("metrics", {}).get(name)
            return f"{name} {value:.6g}" if before is None else f"{name} {before:.6g} -> {value:.6g}"

        return ", ".join(one(k, v) for k, v in result["metrics"].items())

    @staticmethod
    def _changed(base: dict[str, Any], result: dict[str, Any]) -> tuple[list[int], list[int]] | None:
        """The examples fixed and broken, or None if the results cannot tell."""
        a, b = base.get("examples") or [], result.get("examples") or []
        if not a or base.get("part") != result.get("part") or {x["id"] for x in a} != {x["id"] for x in b}:
            return None
        if not all("ok" in x for x in (*a, *b)):
            return None
        fixed, broken, _ = compare(base, result)
        return fixed, broken

    def _labels(self, result: dict[str, Any]) -> tuple[list[str], dict[int, int]]:
        """Short lines of the exploration examples, and which one each example of a result is, if that can be told. They are
        never of the confirmation half: `exploration` does not give it."""
        if not self.can.inspect:
            return [], {}
        try:
            labels = self.exploration()[1]
        except Problem:
            return [], {}
        ids = sorted(x["id"] for x in result.get("examples") or [])
        matched = (result.get("part") == "explore" or not self.can.halves) and len(ids) == len(labels)
        return labels, {i: n for n, i in enumerate(ids)} if matched else {}

    @staticmethod
    def _line(x: dict[str, Any] | None, point: int, label: str) -> str:
        said = [f"{k} {x[k]:.4g}" if isinstance(x[k], float) else f"{k} {x[k]}" for k in ("output", "error") if x and k in x]
        return f"- point {point} {label}" + (f" -> {', '.join(said)}" if said else "") + (" (wrong)" if x and x.get("ok") is False else "")

    def llm_examples(self, result: dict[str, Any]) -> str:
        if not result or result.get("split") != "val":
            return ""
        out = [f"Validation{' (exploration half)' if result.get('part') == 'explore' else ''}: {self._figures(result)}."]
        examples = result.get("examples") or []
        if marks := [x["ok"] for x in examples if "ok" in x]:
            out.append(f"{sum(marks)} correct out of {len(marks)} examples.")
        labels, points = self._labels(result)
        if points:  # The wrong ones first, and then those furthest off.
            worst = sorted((x for x in examples if x["id"] in points),
                           key=lambda x: (x.get("ok") is not False, -(x.get("error") or 0)))[:SHOWN]
            out += ["Some exploration examples:", *(self._line(x, points[x["id"]], labels[points[x["id"]]]) for x in worst)]
        elif labels:
            out += ["Some exploration examples:", *(self._line(None, n, x) for n, x in enumerate(labels[:SHOWN]))]
        return "\n".join(out)

    def llm_line(self, base: dict[str, Any], result: dict[str, Any]) -> str:
        if not result:
            return "not measured"
        line = self._figures(result, base)
        changed = self._changed(base, result)
        return line + (f"; {len(changed[0])} examples fixed and {len(changed[1])} broken" if changed else "")

    def llm_effect(self, base: dict[str, Any], result: dict[str, Any]) -> str:
        if not result or result.get("split") != "val":
            return "Nothing was measured: the effect of this patch is not known."
        out = [f"Result, with the starting weights -> with the patch: {self.llm_line(base, result)}."]
        if changed := self._changed(base, result):
            labels, points = self._labels(result)
            examples = {x["id"]: x for x in result["examples"]}
            for title, ids in zip(("Fixed", "Broken"), changed):
                if shown := [self._line(examples[i], points[i], labels[points[i]]) for i in ids if i in points][:SHOWN // 2]:
                    out += [f"{title}:", *shown]
        return "\n".join(out)

    def pack(self, state: weights.State, path: Path, data: bool = False) -> None:
        self._sync()
        evaluation = None
        if self.home and self.card.evaluation:
            with suppress(Problem):  # One that is gone or cannot be read does not go. Without its data file it still does.
                self.home.evaluations.spec(self.card.evaluation)
                evaluation = (self.home.evaluations, self.card.evaluation, data)
        package.pack(path, self.weights, state, self.text, self.format, self._code() if self.home else {}, evaluation)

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
        self._card_stamp = _stamp(path)
        self.close()
