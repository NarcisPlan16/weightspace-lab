"""The network of a card, computed with the tensors of a state: its layers one after another, or the module that a `.py` of
its folder builds. It also runs in another interpreter that has only Python 3.10, torch and numpy."""
from __future__ import annotations

import importlib.util
import itertools
import sys
import traceback
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.modules.batchnorm import _BatchNorm
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.instancenorm import _InstanceNorm

from .activations import resolve
from .i18n import tr
from .problem import Problem

if TYPE_CHECKING:
    from .card import Network

State = dict[str, torch.Tensor]
ROLES = ("weight", "bias")


class Chain:
    """A layer is told from the others by the prefix of its tensors, which is its id. Only linear ones are computed so far."""

    def __init__(self, network: Network):
        if network.kind != "layers":
            raise Problem("Networks written in Python cannot be run yet.", "Encara no es poden executar xarxes escrites en Python.", 422)
        for x in network.layers:
            if x.type != "linear":
                raise Problem(f"Layers of type “{x.type}” cannot be computed yet.",
                              f"Encara no es poden calcular les capes de tipus «{x.type}».", 422)
        self.layers = network.layers
        self.ids = [x.params for x in self.layers]
        self._fns = [resolve(x.activation) if x.activation else None for x in self.layers]

    def _run(self, state: State, x: torch.Tensor, start: int, stop: int, last: bool = True) -> torch.Tensor:
        """Through the layers from `start` to before `stop`. Without `last`, the last layer of the network is left without
        its activation."""
        for i in range(start, stop):
            x = x @ state[f"{self.ids[i]}.weight"].T + state[f"{self.ids[i]}.bias"]
            fn = self._fns[i]
            if fn and (last or i < len(self.ids) - 1):
                x = fn(x)
        return x

    def logits(self, state: State, x: torch.Tensor) -> torch.Tensor:
        """The output before the last activation."""
        return self._run(state, x, 0, len(self.ids), last=False)

    def forward(self, state: State, x: torch.Tensor) -> torch.Tensor:
        return self._run(state, x, 0, len(self.ids))

    def activations(self, state: State, layer: str, x: torch.Tensor) -> torch.Tensor:
        """The output of a layer for some inputs: one row per input."""
        return self._run(state, x, 0, self.ids.index(layer) + 1)

    def logits_from(self, state: State, layer: str, a: torch.Tensor) -> torch.Tensor:
        """The logits when the output of a layer is `a`."""
        return self._run(state, a, self.ids.index(layer) + 1, len(self.ids), last=False)

    def structure(self, state: State) -> list[dict[str, Any]]:
        """The layers of `structure()`, with the shapes that their tensors have."""
        out = []
        for i, x in enumerate(self.layers, 1):
            params = [{"name": f"{x.params}.{role}", "role": role, "shape": list(state[f"{x.params}.{role}"].shape)} for role in ROLES]
            outputs, inputs = params[0]["shape"]
            out.append({
                "id": x.params,
                "name": tr("Output", "Sortida") if i == len(self.layers) else tr(f"Layer {i}", f"Capa {i}"),
                "type": "Linear",
                "inputs": inputs,
                "outputs": outputs,
                "activation": x.activation or "identity",
                "size": sum(state[p["name"]].numel() for p in params),
                "params": params,
            })
        return out


ROOT = "(root)"  # The layer of a `weight` and a `bias` with no prefix, as `recognise` calls it.
MEMORIES = ("running_mean", "running_var", "num_batches_tracked")
COUNTER = "num_batches_tracked"  # Changes nothing in eval mode, so it may be missing on either side.
_CHANNELS_FIRST = (_ConvNd, _BatchNorm, _InstanceNorm, nn.GroupNorm)
_EPS = 1e-5
_loads = itertools.count()


def _some(names: list[str]) -> str:
    return ", ".join(names[:5]) + (f" (+{len(names) - 5})" if len(names) > 5 else "")


def _wrong(en: str, ca: str) -> Problem:
    return Problem(en, ca, 422)


def explained(path_folder: Path | None, e: BaseException) -> Problem:
    """An exception of the user's code, with the file and the line of the folder where it happened."""
    if isinstance(e, Problem):
        return e
    folder = Path(path_folder).resolve() if path_folder else None
    frames = [(f.filename, f.lineno) for f in traceback.extract_tb(e.__traceback__)]
    if isinstance(e, SyntaxError) and e.filename:
        frames.append((e.filename, e.lineno))
    ours = [(Path(f), n) for f, n in frames if folder and Path(f).is_absolute() and Path(f).resolve().is_relative_to(folder)]
    message = " ".join(str(e.msg if isinstance(e, SyntaxError) else e).split())[:500]
    what = f"{type(e).__name__}: {message}" if message else type(e).__name__
    if not ours:
        return _wrong(f"The code failed: {what}", f"El codi ha fallat: {what}")
    file, line = ours[-1][0].resolve().relative_to(folder).as_posix(), ours[-1][1]
    return _wrong(f"{file}, line {line}: {what}", f"{file}, línia {line}: {what}")


@contextmanager
def _importable(folder: Path) -> Iterator[None]:
    """With the files of a folder importable. Afterwards nothing of it stays, so another folder can have the same names."""
    path, loaded, bytecode = list(sys.path), set(sys.modules), sys.dont_write_bytecode
    sys.path.insert(0, str(folder))
    sys.dont_write_bytecode = True  # Nothing is left in the folder, and an edited file is read again.
    try:
        yield
    finally:
        sys.path[:], sys.dont_write_bytecode = path, bytecode
        for name in set(sys.modules) - loaded:
            file = getattr(sys.modules.get(name), "__file__", None)
            if file and Path(file).is_relative_to(folder) and "site-packages" not in Path(file).parts:
                del sys.modules[name]


def load_module(path: Path) -> ModuleType:
    """Executes a file of the user. What it raises goes through, for `explained`."""
    path = Path(path).resolve()
    name = f"weightspace_user_{next(_loads)}_{path.stem}"
    module = importlib.util.module_from_spec(importlib.util.spec_from_file_location(name, path))
    with _importable(path.parent):
        sys.modules[name] = module  # `dataclass` looks for it there.
        try:
            exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
        finally:
            sys.modules.pop(name, None)
    return module


def _entry(entry: str) -> tuple[str, str]:
    """The file and the function of `network.py:build`."""
    file, _, function = entry.rpartition(":")
    if not function.isidentifier() or not file.endswith(".py") or any(c in file for c in "/\\:"):
        raise _wrong(f"The entry “{entry}” must be a file of the model's folder and a function, such as “network.py:build”.",
                     f"L'entrada «{entry}» ha de ser un fitxer de la carpeta del model i una funció, com ara «network.py:build».")
    return file, function


def _key(params: str, role: str) -> str:
    return role if params == ROOT else f"{params}.{role}"


def _unknown() -> Problem:
    return _wrong("The app does not know how the pieces of this network connect. Write a network.py and set kind = \"python\" "
                  "in the card.", "L'aplicació no sap com es connecten les peces d'aquesta xarxa. Escriu un network.py i posa "
                  "kind = \"python\" a la fitxa.")


def can_run(network: dict[str, Any], names: set[str]) -> Problem | None:
    """Why a network cannot be computed with tensors of these names, or None. No code is executed."""
    try:
        if network["kind"] == "python":
            _entry(network.get("entry", ""))
            return None
        if network["kind"] != "layers":
            raise _unknown()
        for x in network["layers"]:
            kind, p = x["type"], x.get("params", "")
            if kind in ("activation", "dropout"):
                continue
            if kind not in ("linear", "normalization"):
                raise _wrong(f"Layer “{p}” is of type “{kind}”, which needs a network.py (kind = \"python\") to be computed.",
                             f"La capa «{p}» és de tipus «{kind}», i per calcular-la cal un network.py (kind = \"python\").")
            roles = ROLES if kind == "linear" else (*ROLES, *MEMORIES)
            prefix = "" if p == ROOT else f"{p}."
            own = {n[len(prefix):] for n in names if n.startswith(prefix) and "." not in n[len(prefix):]}
            if kind == "linear" and "weight" not in own or not own & {"weight", "running_mean"}:
                raise _wrong(f"Layer “{p}”: the tensor “{_key(p, 'weight')}” is missing.",
                             f"Capa «{p}»: falta el tensor «{_key(p, 'weight')}».")
            if extra := sorted(own - set(roles)):
                raise _wrong(f"Layer “{p}” also has {_some(extra)}, which a layer of type “{kind}” does not use. Write a "
                             "network.py that says what they do.", f"La capa «{p}» també té {_some(extra)}, que una capa de tipus "
                             f"«{kind}» no fa servir. Escriu un network.py que digui què fan.")
        if not any(x["type"] in ("linear", "normalization") for x in network["layers"]):
            raise _wrong("The card lists no layer with weights.", "La fitxa no té cap capa amb pesos.")
    except Problem as e:
        return e
    return None


def _linear(p: str) -> Callable[[State, Tensor], Tensor]:
    return lambda t, x: F.linear(x, t[_key(p, "weight")], t.get(_key(p, "bias")))


def _normalization(p: str) -> Callable[[State, Tensor], Tensor]:
    def run(t: State, x: Tensor) -> Tensor:
        weight, bias = t.get(_key(p, "weight")), t.get(_key(p, "bias"))
        mean, var = t.get(_key(p, "running_mean")), t.get(_key(p, "running_var"))
        if mean is not None and var is not None:
            return F.batch_norm(x, mean, var, weight, bias, eps=_EPS)
        return F.layer_norm(x, x.shape[-1:], weight, bias, _EPS)

    return run


def _first(out: Any) -> Tensor:
    """The tensor of what a module returns, which may come with others, such as the state of an LSTM."""
    items = out.values() if isinstance(out, Mapping) else out if isinstance(out, (tuple, list)) else [out]
    found = next((x for x in items if isinstance(x, Tensor)), None)
    if found is None:
        raise _wrong(f"A module returns {type(out).__name__}, not a tensor.",
                     f"Un mòdul retorna {type(out).__name__}, no un tensor.")
    return found


def _replaced(out: Any, new: Tensor) -> Any:
    """What a module returned, with its first tensor changed."""
    if isinstance(out, Tensor):
        return new
    old = _first(out)
    if isinstance(out, Mapping):
        return type(out)({k: new if v is old else v for k, v in out.items()})
    items = [new if v is old else v for v in out]
    return type(out)._make(items) if hasattr(out, "_make") else type(out)(items)


def _per_neuron(a: Tensor, n: int, channels_first: bool) -> Tensor:
    """(examples, places, neurons), whatever the other dimensions are."""
    if a.ndim == 1:
        a = a[:, None]
    if channels_first and a.ndim > 2:
        a = a.movedim(1, -1)
    if a.shape[0] % n:
        raise _wrong("The output of this layer cannot be split by example, so its neurons cannot be looked at.",
                     "La sortida d'aquesta capa no es pot repartir per exemples, i no se'n poden mirar les neurones.")
    return a.reshape(n, a.numel() // (n * a.shape[-1]), a.shape[-1])


class Net:
    """A network that can be computed with the weights of any version."""

    def __init__(self, network: dict[str, Any], state: State, buffers: State, folder: Path | None,
                 aliases: dict[str, str] | None = None):
        """`aliases`: the other names of a tensor that the state holds once, each with the name it is kept under."""
        self.network, self.folder = network, Path(folder).resolve() if folder else None
        self.state, self.buffers, self.aliases = state, buffers, aliases or {}
        self.kind = network["kind"]
        tensors = {**buffers, **state}
        names = set(tensors) | {a for a, kept in self.aliases.items() if kept in tensors}
        if problem := can_run(network, names):
            raise problem
        if self.kind == "layers":
            self._build_layers(network["layers"])
        else:
            self._build_module(network["entry"], {n: tensors[self.aliases.get(n, n)] for n in names})

    # Kind "layers": steps one after another, and after which one the output of each layer is complete.

    def _build_layers(self, layers: list[dict[str, Any]]) -> None:
        self._steps: list[tuple[str, Callable[[State, Tensor], Tensor]]] = []
        self._ends: dict[str, int] = {}
        self._first_dim: set[str] = set()
        last, activated = "", True
        for x in layers:
            kind, p, activation = x["type"], x.get("params", ""), x.get("activation", "")
            if kind == "dropout":
                continue
            if kind == "activation":
                fn = resolve(activation)
                self._steps.append((last or activation, lambda t, v, fn=fn: fn(v)))
                if not activated:  # It is part of the output of the layer before, as `recognise.layers_of` shows it.
                    self._ends[last], activated = len(self._steps), True
                continue
            self._steps.append((p, _linear(p) if kind == "linear" else _normalization(p)))
            if activation:
                fn = resolve(activation)
                self._steps.append((p, lambda t, v, fn=fn: fn(v)))
            last, activated = p, bool(activation)
            self._ends[p] = len(self._steps)
            if kind == "normalization" and any(_key(p, "running_mean") in s for s in (self.state, self.buffers)):
                self._first_dim.add(p)
        self.ids = list(self._ends)

    # Kind "python": the module of the user, and for each of its tensors the name it has in the file.

    def _build_module(self, entry: str, tensors: State) -> None:
        file, function = _entry(entry)
        if not self.folder or not (self.folder / file).is_file() or (self.folder / file).resolve().parent != self.folder:
            raise _wrong(f"{file} is not in the folder of the model. Put it next to model.toml.",
                         f"{file} no és a la carpeta del model. Posa'l al costat de model.toml.")
        try:
            with _importable(self.folder):
                build = getattr(load_module(self.folder / file), function, None)
                if not callable(build):
                    raise _wrong(f"{file} has no function “{function}”.", f"{file} no té cap funció «{function}».")
                module = build()
                if not isinstance(module, nn.Module):
                    raise _wrong(f"{function}() of {file} must return a torch.nn.Module, not {type(module).__name__}.",
                                 f"{function}() de {file} ha de retornar un torch.nn.Module, no {type(module).__name__}.")
                module.eval()
                self._match(file, module, tensors)
        except (Exception, SystemExit) as e:
            raise explained(self.folder, e) from None

    def _match(self, file: str, module: nn.Module, tensors: State) -> None:
        wanted = {n: t for n, t in module.state_dict(keep_vars=True).items() if isinstance(t, Tensor)}
        if lazy := [n for n, t in wanted.items() if isinstance(t, nn.parameter.UninitializedParameter | nn.parameter.UninitializedBuffer)]:
            raise _wrong(f"{file} has lazy layers ({_some(lazy)}). Give them their sizes.",
                         f"{file} té capes «lazy» ({_some(lazy)}). Posa'ls les mides.")
        spare = dict(module.named_buffers(remove_duplicate=False))  # Those that are not saved may be in the file or not.
        same: dict[int, list[str]] = {}  # The names of the module for each of its tensors: shared weights have several.
        for n, t in {**spare, **wanted}.items():
            same.setdefault(id(t), []).append(n)

        def fit(prefix: str) -> tuple[dict[str, str], list[str], list[str], list[str]]:
            names = {n.removeprefix(prefix): n for n in tensors}
            found, missing, shapes, used = {}, [], [], set()
            for group in same.values():
                there = [names[n] for n in group if n in names]
                if not there:
                    missing += [n for n in group if n in wanted and not n.endswith(COUNTER)]
                    continue
                t, value = {**spare, **wanted}[group[0]], tensors[there[0]]
                if value.shape != t.shape:
                    shapes.append(f"{group[0]} ({list(value.shape)} ≠ {list(t.shape)})")
                if any(tensors[n] is not value and not torch.equal(tensors[n], value) for n in there[1:]):
                    shapes.append(f"{' = '.join(group)} (" + tr("shared in the network, not in the file",
                                                                "compartits a la xarxa i no al fitxer") + ")")
                found.update(dict.fromkeys(group, there[0]))
                used.update(self.aliases.get(n, n) for n in there)
            extra = [n for n in tensors if self.aliases.get(n, n) not in used and n not in self.aliases and not n.endswith(COUNTER)]
            return found, missing, extra, shapes

        best, prefix = fit(""), ""
        if any(best[1:]):
            common = ""
            while all("." in n[len(common):] for n in tensors):
                heads = {n[len(common):].split(".", 1)[0] for n in tensors}
                if len(heads) != 1:
                    break
                common += f"{heads.pop()}."
                if not any((again := fit(common))[1:]):
                    best, prefix = again, common
                    break
        found, missing, extra, shapes = best
        if missing or extra or shapes:
            parts = [(missing, "missing in the file", "falten al fitxer"), (extra, "not in the network", "no són a la xarxa"),
                     (shapes, "different (file ≠ network)", "diferents (fitxer ≠ xarxa)")]
            en, ca = ("; ".join(f"{p[i]}: {_some(p[0])}" for p in parts if p[0]) for i in (1, 2))
            raise _wrong(f"The network of {file} does not match the file of weights. {en}. Change {file} so that its names and "
                         "shapes are those of the file.", f"La xarxa de {file} no encaixa amb el fitxer de pesos. {ca}. Canvia "
                         f"{file} perquè els noms i les formes siguin els del fitxer.")
        self.module, self._names = module, found
        self._modules: dict[str, nn.Module] = {}
        modules = dict(module.named_modules())
        own = {path: [n for n, _ in itertools.chain(m.named_parameters(recurse=False), m.named_buffers(recurse=False))
                      if (f"{path}.{n}" if path else n) in wanted] for path, m in modules.items()}
        owners = [path for path, names in own.items() if names]
        for path in owners:
            inner = any(o != path and (not path or o.startswith(f"{path}.")) for o in owners)
            plain = any(n in (*ROLES, *MEMORIES) for n in own[path])
            if plain or path and not inner:  # Free tensors of a module with others inside are layers of their own, with no output.
                self._modules[(prefix + path).rstrip(".") or ROOT] = modules[path]
        self.ids = list(self._modules)

    # Running.

    def _ready(self, state: State, x: Tensor) -> tuple[State, Tensor]:
        """Copies for the code of the user, which may write in place, with half precision computed in single."""
        tensors = {**self.buffers, **state}
        out = {n: t.float() if t.dtype in (torch.float16, torch.bfloat16) else t if self.kind == "layers" else t.clone()
               for n, t in tensors.items()}
        for alias, kept in self.aliases.items():
            if kept in out:
                out.setdefault(alias, out[kept])
        dtype = next((out[n].dtype for n in state if out[n].is_floating_point()), None)
        return out, x.to(dtype, copy=True) if dtype and x.is_floating_point() else x.clone()

    def _run(self, state: State, x: Tensor, watch: Mapping[str, Callable[[Tensor, bool], Tensor | None]] | None = None) -> Tensor:
        """The output of the network. `watch` sees the output of some layers, and may give another to go on with."""
        watch = watch or {}
        tensors, x = self._ready(state, x)
        if self.kind == "layers":
            ends = {end: layer for layer, end in self._ends.items() if layer in watch}
            for i, (name, step) in enumerate(self._steps, 1):
                try:
                    x = step(tensors, x)
                except Exception as e:
                    what = f"{type(e).__name__}: {' '.join(str(e).split())[:300]}"
                    raise _wrong(f"Layer “{name}”: {what}", f"Capa «{name}»: {what}") from None
                if i in ends:
                    new = watch[ends[i]](x, ends[i] in self._first_dim)
                    x = x if new is None else new
            return x

        def hook(see: Callable[[Tensor, bool], Tensor | None]):
            def run(module: nn.Module, _, out: Any):
                new = see(_first(out), isinstance(module, _CHANNELS_FIRST))
                return None if new is None else _replaced(out, new)

            return run

        hooks = [self._modules[layer].register_forward_hook(hook(see)) for layer, see in watch.items()]
        try:
            with _importable(self.folder):
                given = {n: tensors[file] for n, file in self._names.items()}
                given |= {n: t.clone() for n, t in self.module.named_buffers(remove_duplicate=False) if n not in given}
                return _first(torch.func.functional_call(self.module, given, (x,)))
        except (Exception, SystemExit) as e:
            raise explained(self.folder, e) from None
        finally:
            for h in hooks:
                h.remove()

    def check(self, x: Tensor) -> Tensor:
        """Runs a small batch, with the original weights, and leaves `ids` in the order they run, without those that do not."""
        order: dict[str, None] = {}
        try:
            with torch.no_grad():
                out = self._run(self.state, x, {layer: lambda *_, layer=layer: order.setdefault(layer) for layer in self.ids})
        except Problem as e:
            shape = list(x.shape[1:])
            raise _wrong(f"The network cannot be computed with an input of shape {shape}. {e.en} Check the data, or give the shape "
                         "of one input in the card ([network] shape).", f"La xarxa no es pot calcular amb una entrada de forma "
                         f"{shape}. {e.ca} Revisa les dades o posa la forma d'una entrada a la fitxa ([network] shape).") from None
        self.ids = list(order)
        return out

    def forward(self, state: State, x: Tensor) -> Tensor:
        with torch.no_grad():
            return self._run(state, x)

    def _layer(self, layer: str) -> str:
        if layer not in self.ids:
            raise Problem(f"The output of layer “{layer}” cannot be looked at.",
                          f"No es pot mirar la sortida de la capa «{layer}».", 404)
        return layer

    def activations(self, state: State, layer: str, x: Tensor) -> Tensor:
        """(examples, neurons). Other dimensions, and the calls of a layer that runs more than once, are averaged."""
        seen: list[Tensor] = []

        def see(a: Tensor, channels_first: bool) -> None:
            seen.append(_per_neuron(a.detach().clone(), len(x), channels_first).float().mean(1))

        with torch.no_grad():
            self._run(state, x, {self._layer(layer): see})
        if not seen:
            raise _not_run(layer)
        return torch.stack(seen).mean(0)

    def influence(self, state: State, layer: str, x: Tensor, loss: Callable[[Tensor], Tensor]) -> Tensor:
        """Per neuron, d loss / d activation * activation, summed over examples and every other dimension."""
        leaves: list[tuple[Tensor, bool]] = []

        def see(a: Tensor, channels_first: bool) -> Tensor:
            leaf = a.detach().clone().requires_grad_(True)
            leaves.append((leaf, channels_first))
            return leaf.clone()  # What comes next may write in place.

        with torch.enable_grad():
            out = self._run(state, x, {self._layer(layer): see})
            if not leaves:
                raise _not_run(layer)
            total = loss(out)
            grads = [None] * len(leaves)
            if total.requires_grad:
                try:
                    grads = torch.autograd.grad(total, [a for a, _ in leaves], allow_unused=True)
                except RuntimeError as e:
                    raise explained(self.folder, e) from None
        if all(g is None for g in grads):
            raise _wrong(f"The error has no gradient with respect to layer “{layer}”, so its influence cannot be computed.",
                         f"L'error no té gradient respecte de la capa «{layer}», i no se'n pot calcular la influència.")
        values = sum(_per_neuron((g * a.detach()).float(), len(x), first).sum((0, 1))
                     for g, (a, first) in zip(grads, leaves) if g is not None)
        if not torch.isfinite(values).all():
            raise _wrong("With these weights some activation gives non-finite values and the network cannot be evaluated.",
                         "Amb aquests pesos, alguna activació dona valors no finits i la xarxa no es pot avaluar.")
        return values

    def shape(self) -> list[int] | None:
        """Of one input: the card's, or what the first layer takes if the network is a chain."""
        if self.network.get("shape"):
            return list(self.network["shape"])
        tensors = {**self.buffers, **self.state}
        if self.kind == "layers":
            p = next(x["params"] for x in self.network["layers"] if x["type"] in ("linear", "normalization"))
            key = self.aliases.get(_key(p, "weight"), _key(p, "weight"))
            t = tensors[key] if key in tensors else tensors[_key(p, "running_mean")]
            return [t.shape[-1]]
        # A chain: only linear layers and normalizations, each taking what the one before gives.
        sizes: list[int] = []
        for m in self.module.modules():
            if next(m.parameters(recurse=False), None) is None:
                continue
            if isinstance(m, nn.Linear) and (not sizes or m.in_features == sizes[-1]):
                sizes += [m.out_features] if sizes else [m.in_features, m.out_features]
            elif not (sizes and isinstance(m, (nn.LayerNorm, _BatchNorm)) and m.weight.numel() == sizes[-1]):
                return None
        return sizes[:1] or None


def _not_run(layer: str) -> Problem:
    return _wrong(f"Layer “{layer}” does not run on its own in this network, so it has no output to look at.",
                  f"La capa «{layer}» no s'executa per si sola en aquesta xarxa, i no té cap sortida per mirar.")
