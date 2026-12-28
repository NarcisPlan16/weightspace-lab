from weightspace.adapters import EXAMPLE, MLP2D
from weightspace.blocks import outline


def layer(id, a=4, b=4, act="relu"):
    return {"id": id, "name": id.rsplit(".", 1)[-1], "type": "Linear", "inputs": a, "outputs": b, "activation": act, "size": a * b + b,
            "params": [{"name": f"{id}.weight", "role": "weight", "shape": [b, a]}, {"name": f"{id}.bias", "role": "bias", "shape": [b]}]}


def transformer(n, odd=None):
    out = [layer("embed", 100, 8)]
    for i in range(n):
        out += [layer(f"layers.{i}.attn.qkv", 8, 24), layer(f"layers.{i}.attn.proj", 24, 8),
                layer(f"layers.{i}.mlp.up", 8, 64 if i == odd else 32), layer(f"layers.{i}.mlp.down", 64 if i == odd else 32, 8)]
    return [*out, layer("head", 8, 100)]


def leaves(nodes):
    return [x for n in nodes for x in (leaves(n["children"]) if "children" in n else [n["layer"]])]


def test_repeated_blocks_are_folded():
    layers = transformer(12)
    tree = outline(layers)
    assert [n["kind"] for n in tree] == ["layer", "repeat", "layer"]
    blocks = tree[1]["children"]
    assert len(blocks) == 12 and tree[1]["name"] == "layers 0 – layers 11" and blocks[4]["id"] == "layers.4"
    assert [n["name"] for n in blocks[4]["children"]] == ["attn", "mlp"]
    assert leaves(tree) == [x["id"] for x in layers]
    assert sum(n["params"] for n in tree) == sum(x["size"] for x in layers)
    assert tree[1]["flow"] == "unknown" and "shape" not in str(tree)


def test_a_different_block_splits_the_group():
    tree = outline(transformer(9, odd=4))
    assert [(n["kind"], len(n.get("children", []))) for n in tree[1:-1]] == [("repeat", 4), ("block", 2), ("repeat", 4)]


def test_two_equal_blocks_are_not_folded():
    assert [n["kind"] for n in outline(transformer(2))] == ["layer", "block", "block", "layer"]


def test_identifiers_are_unique():
    seen = []
    walk = lambda ns: [seen.append(n["id"]) or walk(n.get("children", [])) for n in ns]
    walk(outline(transformer(12)))
    assert len(seen) == len(set(seen))


def test_a_block_of_numbered_layers_is_kept():
    tree = outline([layer("encoder.0", 52, 16), layer("encoder.2", 16, 4), layer("decoder.0", 4, 16), layer("decoder.2", 16, 52)])
    assert [(n["kind"], n["name"]) for n in tree] == [("block", "encoder"), ("block", "decoder")]
    assert leaves(tree) == ["encoder.0", "encoder.2", "decoder.0", "decoder.2"]


def test_the_example_is_a_flat_series():
    s = MLP2D.load(EXAMPLE).structure()
    assert s["flow"] == "series"
    assert [n["layer"] for n in s["tree"]] == [x["id"] for x in s["layers"]] and all(n["kind"] == "layer" for n in s["tree"])
