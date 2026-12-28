"""What a file of weights seems to be, from the names and the shapes of its tensors. Whatever is a guess is said in a note."""
from __future__ import annotations

import re
from typing import Any

import torch

from .card import Card, LayerCard, Network
from .i18n import tr
from .problem import Problem, near
from .weights import MEMORIES, NOT_A_TENSOR, OTHER_WEIGHTS, Weights

Note = dict[str, str]  # {"level": "assumed" | "warning" | "info", "en": str, "ca": str}
Groups = dict[str, list[str]]  # The tensors of each layer, by its id.
ROOT = "(root)"  # The layer of a `weight` and a `bias` with no prefix.
PLAIN = ("weight", "bias")
_EMBEDDING = re.compile(r"embed|(^|_)(emb|wte|wpe)($|_|\d)", re.IGNORECASE)
_ATTENTION = re.compile(r"(^|[._])(q_proj|k_proj|v_proj|query|key|qkv)($|[._])")
_LISTS = ("layers", "linears", "fcs", "hidden", "hiddens")  # Names of an `nn.ModuleList`, whose layers may have activations.


def _role(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def _groups(weights: Weights) -> Groups:
    """By prefix, in the order of the file."""
    out: Groups = {}
    for name in weights.state:
        prefix = name.rpartition(".")[0]
        out.setdefault(prefix or (ROOT if name in (*PLAIN, *MEMORIES) else name), []).append(name)
    # A module with others inside, such as an attention or an encoder: its free tensors go one by one, so that it stays a block.
    parents = {".".join(parts[:i]) for parts in (g.split(".") for g in out) for i in range(1, len(parts))}
    free = {n for g in out if g in parents for n in out[g] if _role(n) not in (*PLAIN, *MEMORIES)}
    split: Groups = {}
    for gid, names in out.items():
        for name in names:
            split.setdefault(name if name in free else gid, []).append(name)
    order = {name: i for i, name in enumerate(weights.state)}
    return dict(sorted(split.items(), key=lambda g: order[g[1][0]]))


def _tensors(weights: Weights, params: str) -> list[str]:
    """The tensors of a layer of a card."""
    if params == ROOT:
        return [n for n in weights.state if n in (*PLAIN, *MEMORIES)]
    return [n for n in weights.state if n == params or n.rpartition(".")[0] == params]


def _roles(weights: Weights, names: list[str]) -> dict[str, torch.Tensor]:
    return {_role(n): weights.state[n] for n in names}


def _kind(gid: str, roles: dict[str, torch.Tensor]) -> str:
    """The type of a layer, as a card says it."""
    w, b = roles.get("weight"), roles.get("bias")
    if w is None:
        mean = roles.get("running_mean")
        return "normalization" if mean is not None and mean.ndim == 1 else "other"
    if w.ndim == 1:
        fits = w.numel() > 1 and (b is None or b.shape == w.shape) and set(roles) <= {*PLAIN, *MEMORIES}
        return "normalization" if fits else "other"
    if not 2 <= w.ndim <= 5 or (b is not None and b.shape != w.shape[:1]):
        return "other"
    if w.ndim > 2:
        return "convolution"
    return "embedding" if b is None and _EMBEDDING.search(gid.rsplit(".", 1)[-1]) else "linear"


def _fits(kind: str, roles: dict[str, torch.Tensor]) -> bool:
    w = roles.get("weight", roles.get("running_mean") if kind == "normalization" else None)
    dims = {"linear": (2,), "embedding": (2,), "convolution": (3, 4, 5), "normalization": (1,)}
    return kind not in dims or (w is not None and w.ndim in dims[kind])


def _sizes(kind: str, roles: dict[str, torch.Tensor]) -> tuple[int | None, int | None]:
    """Inputs and outputs."""
    if kind == "normalization":
        n = roles.get("weight", roles.get("running_mean")).numel()
        return n, n
    if kind == "other":
        return None, None
    first, second = roles["weight"].shape[:2]
    return (first, second) if kind == "embedding" else (second, first)


def _shown(kind: str, roles: dict[str, torch.Tensor]) -> str:
    if kind == "convolution":
        return f"Conv{roles['weight'].ndim - 2}d"
    if kind == "normalization":
        return "BatchNorm" if "running_mean" in roles else "Norm"
    return {"linear": "Linear", "embedding": "Embedding"}.get(kind, "Other")


def _index(gid: str) -> tuple[str, int] | None:
    """The parent and the number of a layer that is numbered, such as one of an `nn.Sequential`."""
    parent, _, last = gid.rpartition(".")
    return (parent, int(last)) if last.isdecimal() else None


def _chain(weights: Weights, groups: Groups, kinds: dict[str, str]) -> list[int] | None:
    """The sizes that go through the layers if they follow one another, or None."""
    ids = list(groups)
    if not ids or weights.kept or any(_role(n) == "weight" for n in weights.shared):
        return None
    if kinds[ids[0]] != "linear" or kinds[ids[-1]] != "linear" or any(_ATTENTION.search(g) for g in ids):
        return None
    if not weights.ordered:  # The order is that of the names, which only numbers, encoders and decoders tell.
        if len({re.sub(r"\d+", "#", g.replace("decoder", "encoder")) for g in ids if kinds[g] == "linear"}) > 1:
            return None
    sizes: list[int] = []
    for gid in ids:
        roles = _roles(weights, groups[gid])
        allowed = PLAIN if kinds[gid] == "linear" else (*PLAIN, *MEMORIES)
        if kinds[gid] not in ("linear", "normalization") or not set(roles) <= set(allowed):
            return None
        inputs, outputs = _sizes(kinds[gid], roles)
        if sizes and inputs != sizes[-1]:
            return None
        if kinds[gid] == "linear":
            sizes += [outputs] if sizes else [inputs, outputs]
    return sizes


def _activations(groups: Groups, kinds: dict[str, str]) -> dict[str, tuple[str, str]]:
    """The activation and source of the layers of a chain. A gap in the numbers of a Sequential is where one was."""
    ids = list(groups)
    at = {g: _index(g) for g in ids}
    steps: dict[str, list[int]] = {}  # The gaps between the numbers of each parent.
    for a, b in zip(ids, ids[1:]):
        if at[a] and at[b] and at[a][0] == at[b][0]:
            steps.setdefault(at[a][0], []).append(at[b][1] - at[a][1])
    out = {}
    for i, gid in enumerate(ids):
        after = ids[i + 1] if i + 1 < len(ids) else None
        if after is None:
            out[gid] = ("", "assumed")
            continue
        parent = at[gid][0] if at[gid] and at[after] and at[gid][0] == at[after][0] else None
        if parent is not None:
            gaps = any(step > 1 for step in steps[parent])
            listed = not gaps and parent.rsplit(".", 1)[-1] in _LISTS
            if at[after][1] - at[gid][1] > 1 or listed:
                out[gid] = ("relu", "assumed")
            else:
                out[gid] = ("", "recognised" if gaps else "assumed")
        elif kinds[after] == "normalization":  # The activation goes after the normalization of its layer.
            out[gid] = ("", "recognised")
        else:
            out[gid] = ("relu", "assumed")
    return out


def _note(level: str, en: str, ca: str) -> Note:
    return {"level": level, "en": en, "ca": ca}


def _some(names: list[str]) -> str:
    return ", ".join(names[:5]) + (f" (+{len(names) - 5})" if len(names) > 5 else "")


def _file_notes(weights: Weights) -> list[Note]:
    out = []
    if weights.inside:
        out.append(_note("assumed", f"The weights were inside the key “{weights.inside}” of the file.",
                         f"Els pesos eren dins de la clau «{weights.inside}» del fitxer."))
    others = [k for k, why in weights.skipped.items() if why == OTHER_WEIGHTS]
    if others:
        out.append(_note("warning", f"The file has other sets of weights, which are left out: {_some(others)}.",
                         f"El fitxer té altres jocs de pesos, que es deixen fora: {_some(others)}."))
    keys = [k for k, why in weights.skipped.items() if why == NOT_A_TENSOR]
    if keys:
        out.append(_note("warning", f"Left out because they are not tensors: {_some(keys)}. Exports do not have them.",
                         f"Es deixen fora perquè no són tensors: {_some(keys)}. Les exportacions no els tenen."))
    if weights.kept:
        en, ca = (_some([f"{k} ({weights.skipped[k][i]})" for k in weights.kept]) for i in (0, 1))
        out.append(_note("warning", f"Not shown, and exported as they are: {en}.",
                         f"No es mostren, i s'exporten tal com són: {ca}."))
    if weights.shared:
        names = _some([" = ".join((k, *v)) for k, v in weights.shared.items()])
        out.append(_note("info", f"Shared weights are shown once, and changing them changes every name: {names}.",
                         f"Els pesos compartits es mostren un sol cop, i canviar-los canvia tots els noms: {names}."))
    if weights.buffers:
        names = _some([n for n in weights.state if n in weights.buffers])
        out.append(_note("info", f"Internal memories, which are shown but not edited: {names}.",
                         f"Memòries internes, que es mostren però no s'editen: {names}."))
    odd = [n for n, t in weights.state.items() if t.is_floating_point() and not _finite(t)]
    if odd:
        out.append(_note("warning", f"There are infinite or NaN values in {_some(odd)}.",
                         f"Hi ha valors infinits o NaN a {_some(odd)}."))
    return out


def _finite(t: torch.Tensor) -> bool:
    wide = t.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    low, high = (t if wide else t.float()).aminmax()  # Far quicker than looking at each value, and NaN goes through.
    return bool(torch.isfinite(low) and torch.isfinite(high))


def recognise(name: str, weights: Weights) -> tuple[Card, list[Note]]:
    groups = _groups(weights)
    kinds = {g: _kind(g, _roles(weights, names)) for g, names in groups.items()}
    notes = _file_notes(weights)
    sizes = _chain(weights, groups, kinds)
    task, activations = "other", {}
    if sizes is None:
        notes.append(_note("warning", "The app does not know how the pieces of this network connect, so it only lists them.",
                           "L'aplicació no sap com es connecten les peces d'aquesta xarxa, i només les llista."))
    else:
        activations = _activations(groups, kinds)
        notes.append(_note("assumed", "The layers are read as a chain, one after another, because their sizes follow on.",
                           "Les capes es llegeixen com una cadena, l'una darrere l'altra, perquè les mides encaixen."))
        if not weights.ordered and len(groups) > 1:
            notes.append(_note("assumed", "safetensors does not keep the order of the layers: it comes from their names.",
                               "safetensors no conserva l'ordre de les capes: surt dels seus noms."))
        notes.append(_note("assumed", "The weights do not say the activations: ReLU is assumed where one is expected, and none "
                           "after the last layer.", "Els pesos no diuen les activacions: se suposa ReLU on se n'espera una, i "
                           "cap després de l'última capa."))
        if len(sizes) > 2 and sizes == sizes[::-1]:
            task = "reconstruction"
            notes.append(_note("assumed", "The sizes are symmetric and return to the input, so it is taken to reconstruct it.",
                               "Les mides són simètriques i tornen a la d'entrada, i es pren per una reconstrucció."))
    layers = [LayerCard(type=kinds[g], params=g, activation=activations.get(g, ("", ""))[0],
                        source=activations.get(g, ("", "recognised"))[1]) for g in groups]
    network = Network(kind="unknown" if sizes is None else "layers", layers=layers)
    return Card(name=name, task=task, network=network), notes


def _wrong(params: str, en: str, ca: str) -> Problem:
    return Problem(f"Layer “{params}”: {en}", f"Capa «{params}»: {ca}", 422)


def check(card: Card, weights: Weights) -> None:
    """That the card can be of these weights."""
    taken: set[str] = set()
    width = None
    for x in card.network.layers:
        if x.type in ("activation", "dropout"):
            continue
        names = _tensors(weights, x.params)
        if not names:
            en, ca = near(x.params, list(_groups(weights))[:40])
            raise _wrong(x.params, f"the file has no tensors with this name.{en}",
                         f"el fitxer no té cap tensor amb aquest nom.{ca}")
        if taken & set(names):
            raise _wrong(x.params, "its tensors are already in another layer.", "els seus tensors ja són en una altra capa.")
        taken |= set(names)
        roles = _roles(weights, names)
        if not _fits(x.type, roles):
            raise _wrong(x.params, f"its tensors do not have the shape of a layer of type “{x.type}”.",
                         f"els seus tensors no tenen la forma d'una capa de tipus «{x.type}».")
        if card.network.kind != "layers":
            continue
        inputs, outputs = _sizes(x.type, roles)
        if inputs is None:
            raise _wrong(x.params, "a layer of type “other” cannot be part of a chain. Use kind = \"unknown\".",
                         "una capa de tipus «other» no pot formar part d'una cadena. Fes servir kind = \"unknown\".")
        if width is not None and inputs != width:
            raise _wrong(x.params, f"it takes {inputs} values and the layer before gives {width}.",
                         f"rep {inputs} valors i la capa anterior en dona {width}.")
        width = outputs
    left = [n for n in weights.state if n not in taken]
    if card.network.kind == "layers" and left:
        raise Problem(f"A network of kind “layers” must list every tensor, and these are in no layer: {_some(left)}.",
                      f"Una xarxa de tipus «layers» ha d'incloure tots els tensors, i aquests no són a cap capa: {_some(left)}.",
                      422)


def _param(weights: Weights, name: str) -> dict[str, Any]:
    out = {"name": name, "role": _role(name), "shape": list(weights.state[name].shape)}
    if name in weights.buffers:
        out["buffer"] = True
    if name in weights.shared:
        out["shared"] = weights.shared[name]
    return out


def _layer(weights: Weights, gid: str, names: list[str], kind: str, activation: str, source: str) -> dict[str, Any]:
    roles = _roles(weights, names)
    inputs, outputs = _sizes(kind, roles)
    return {"id": gid, "name": tr("Layer", "Capa") if gid == ROOT else gid, "type": _shown(kind, roles),
            "inputs": inputs, "outputs": outputs, "activation": activation,
            "size": sum(weights.state[n].numel() for n in names if n not in weights.buffers),
            "params": [_param(weights, n) for n in names], "source": source}


def layers_of(weights: Weights, card: Card) -> list[dict[str, Any]]:
    """The layers of `structure()`: those of the card, and as recognised the tensors that it says nothing of. A chain goes in
    the order of the card, and anything else in that of the file."""
    out: list[dict[str, Any]] = []
    taken: set[str] = set()
    for x in card.network.layers:
        if x.type == "activation":
            if out and not out[-1]["activation"]:  # It follows the layer before.
                out[-1].update(activation=x.activation, source=x.source or "user")
        elif x.type != "dropout":
            names = _tensors(weights, x.params)
            taken.update(names)
            out.append(_layer(weights, x.params, names, x.type, x.activation, x.source or "user"))
    for gid, names in _groups(weights).items():
        names = [n for n in names if n not in taken]
        if names:
            out.append(_layer(weights, gid, names, _kind(gid, _roles(weights, names)), "", "recognised"))
    if card.network.kind != "layers":
        order = {name: i for i, name in enumerate(weights.state)}
        out.sort(key=lambda x: order[x["params"][0]["name"]])
    return out
