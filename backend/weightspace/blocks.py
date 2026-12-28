"""The model as nested blocks, so that a large one can be opened level by level."""
from __future__ import annotations

from typing import Any

Node = dict[str, Any]
LEAST = 3  # Fewer identical blocks in a row are shown one by one.


def outline(layers: list[dict[str, Any]], flow: str = "unknown") -> list[Node]:
    """Nests the layers of `structure()` by the dots in their identifiers and folds the repeated blocks.

    Every node has `id`, `name`, `kind` and `params`. A "layer" points to its layer with `layer`; a "block" and a
    "repeat" have `children` and `flow`. A "repeat" stands for `len(children)` identical blocks. Names do not say how
    data moves: `flow` is "series" only when the adapter knows it. An adapter can also set `residual` on a node.
    """
    return _public(_fold(_nest(layers, 0, flow), flow))


def _nest(layers: list[dict[str, Any]], depth: int, flow: str) -> list[Node]:
    groups: list[tuple[str, list[dict[str, Any]]]] = []
    for x in layers:
        parts = x["id"].split(".")
        head = ".".join(parts[:depth + 1])
        if groups and groups[-1][0] == head:
            groups[-1][1].append(x)
        else:
            groups.append((head, [x]))
    out: list[Node] = []
    for head, inside in groups:
        if len(inside) == 1 and inside[0]["id"] == head:
            x = inside[0]
            out.append({"id": head, "name": x["name"], "kind": "layer", "params": x["size"], "layer": x["id"]})
            continue
        children = _nest(inside, depth + 1, flow)
        if all(c["kind"] == "block" and c["id"].rsplit(".", 1)[-1].isdigit() for c in children):
            # A numbered list of blocks, such as `layers.0`, `layers.1`: the list itself says nothing.
            name = head.rsplit(".", 1)[-1]
            out += [{**c, "name": f"{name} {c['name']}"} for c in children]
            continue
        out.append({"id": head, "name": head.rsplit(".", 1)[-1], "kind": "block", "flow": flow,
                    "params": sum(c["params"] for c in children), "children": _fold(children, flow)})
    # The shape decides which blocks are identical, and only the layers know it.
    shapes = {x["id"]: (x["type"], x["inputs"], x["outputs"], x["activation"],
                       tuple((p["role"], *p["shape"]) for p in x["params"])) for x in layers}
    for n in out:
        n.setdefault("shape", _shape(n, shapes))
    return out


def _shape(n: Node, shapes: dict[str, tuple]) -> tuple:
    if n["kind"] == "layer":
        return shapes[n["layer"]]
    return tuple((c["name"] if c["kind"] != "repeat" else len(c["children"]), c["shape"]) for c in n["children"])


def _fold(nodes: list[Node], flow: str) -> list[Node]:
    out: list[Node] = []
    i = 0
    while i < len(nodes):
        j = i + 1
        while j < len(nodes) and nodes[j]["shape"] == nodes[i]["shape"]:
            j += 1
        same = nodes[i:j]
        if len(same) < LEAST:
            out += same
        else:
            out.append({"id": f"{same[0]['id']}..{same[-1]['id']}", "name": f"{same[0]['name']} – {same[-1]['name']}",
                        "kind": "repeat", "flow": flow, "params": sum(n["params"] for n in same), "children": same,
                        "shape": (len(same), same[0]["shape"])})
        i = j
    return out


def _public(nodes: list[Node]) -> list[Node]:
    """Without the internal `shape`."""
    return [{**{k: v for k, v in n.items() if k != "shape"}, **({"children": _public(n["children"])} if "children" in n else {})}
            for n in nodes]
