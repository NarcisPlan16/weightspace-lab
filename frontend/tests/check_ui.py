"""Checks the interface against a running app, in a real browser and without any LLM.

    python check_ui.py --data DIR     writes the models it needs in DIR/models (start the app with WEIGHTSPACE_DATA=DIR)
    python check_ui.py BASE_URL       runs the checks; screenshots go to shots/ next to this file
"""
import copy
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
import torch

from weightspace.adapters import EXAMPLE, MLP2D
from weightspace import matrices
from weightspace.blocks import outline
from weightspace.edits import apply_ops, whole
from weightspace.maps import differences, summarise

SHOTS = Path(__file__).parent / "shots"


PROPOSED = ("capa2.weight", "capa2.bias")


def proposed(t):
    """The matrix that takes the place of `t` in the check: its first half by 0.5, and 7 in one weight."""
    t = t.clone()
    t[:len(t) // 2] *= 0.5
    t[(2, 4)[:t.dim()]] = 7.0
    return t


def weights(sizes, seed=3):
    g = torch.Generator().manual_seed(seed)
    uniform = lambda *shape: (torch.rand(*shape, generator=g) * 2 - 1) / shape[-1] ** 0.5
    state = {}
    for i, (a, b) in enumerate(zip(sizes, sizes[1:]), 1):
        state[f"capa{i}.weight"], state[f"capa{i}.bias"] = uniform(b, a), uniform(b) * (b / a) ** 0.5
    return state


def proposed_origin(base, layers):
    """What a model saved from an architecture proposal says of where it comes from."""
    def side(layers, correct):
        sizes = [2, *(x["units"] for x in layers), 1]
        figures = {"correct": correct, "total": 200, "loss": 0.21}
        return {"layers": layers, "params": sum(a * b + b for a, b in zip(sizes, sizes[1:])), "low": correct - 2, "high": correct + 2, "median": 0,
                "runs": [{"seed": 0, "step": 900, "correct": correct, "loss": 0.21, "train_loss": 0.2}], "val": figures, "test": {**figures, "correct": correct - 3}}
    log = {"id": "d" * 32, "provider": "Claude", "model": "haiku", "url": "https://api.anthropic.com/v1/messages", "goal": "Fewer units", "summary": "s",
           "sent": "data", "created": "2026-12-25T10:00:00+0100", "mode": "architecture", "model_name": "mlp-2d"}
    return {"model": "mlp-2d", "model_sha256": "0" * 64, "version": "original", "version_name": "Original", "objective": "improve", "base": None,
            "recipe": {"seeds": 5, "steps": 3000, "watch": "loss", "patience": 500, "delta": 0.0001, "held": 80}, **side(layers, 186),
            "reference": side(base.layers, 181), "verdict": {"kind": "tie", "p": 0.4, "fixed": 6, "broken": 2}, "proposals": [log],
            "app_version": "0.3.0", "created": "2026-12-25T10:05:00+0100"}


def any_weights():
    """The weights of a network that is not the MLP of the app, with some that are not finite. Its output shares the tensor of
    its embedding."""
    torch.manual_seed(5)
    nn = torch.nn
    net = nn.ModuleDict({"emb": nn.Embedding(100, 16), "conv": nn.Conv2d(2, 80, 3), "bn": nn.BatchNorm2d(80),
                         "fc": nn.Linear(16, 16), "out": nn.Linear(16, 100, bias=False)})
    net["out"].weight = net["emb"].weight
    with torch.no_grad():
        net["conv"].weight[0, 0, 0, 0], net["fc"].weight[0, 0], net["fc"].bias[1] = float("nan"), float("inf"), float("-inf")
    return net.state_dict()


def make_data(data):
    path = data / "models" / "mlp-2d.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(any_weights(), path.parent / "zz-any.pt")  # Last in the list: another model opens first.
    shutil.copyfile(EXAMPLE, path)
    base = MLP2D.load(path)
    drafts = matrices.Drafts(data / "drafts")
    for name in PROPOSED:  # The matrices a reply of the LLM would have left.
        drafts.put(proposed(base.state[name]))
    drafts.put(torch.ones(600, 500))  # One of a round that nobody has any more.
    drafts.hold("nobody", [])  # Without notes, everything would be kept for a day.
    (data / "proposals").mkdir(exist_ok=True)
    for i in range(130):  # A log longer than what the list shows at first.
        f = data / "proposals" / f"{i:032x}.json"
        f.write_text(json.dumps({"model_name": "mlp-2d", "provider": "Claude", "model": "haiku", "goal": f"Goal {i}", "sent": "x" * 40 * i, "reply": "y",
                                 "created": f"2026-12-2{i % 6}T10:00:{i % 60:02d}+0100", "mode": "architecture" if i == 129 else "weights", "error": "bad" if i % 9 == 0 else None, "results": []}), "utf-8")
        os.utime(f, (1.7e9 + i, 1.7e9 + i))
    for name, hidden in (("medium", [64, 32]), ("wide", [256, 256, 256])):
        layers = [{"units": n, "activation": "tanh"} for n in hidden]
        torch.save(base.with_network(layers, weights([2, *hidden, 1]), f"Test MLP {name}.", None), data / "models" / f"{name}.pt")
    layers = [{"units": 8, "activation": "tanh"}, {"units": 6, "activation": "relu"}]
    torch.save(base.with_network(layers, weights([2, 8, 6, 1]), "Test MLP from a proposal.", proposed_origin(base, layers)), data / "models" / "proposed.pt")


def sample_layer(i, kind, a, b, act="none", roles=("weight", "bias")):
    """A layer of a served sample. The weights of a normalization are a vector, like its biases."""
    shapes = {"weight": [b] if kind == "LayerNorm" else [b, a], "bias": [b]}
    params = [{"name": f"{i}.{r}", "role": r, "shape": shapes[r]} for r in roles]
    return {"id": i, "name": i.rsplit(".", 1)[-1], "type": kind, "inputs": a, "outputs": b, "activation": act,
            "size": sum(torch.Size(p["shape"]).numel() for p in params), "params": params}


def transformer():
    """A sample of 12 blocks."""
    def layer(i, a, b, act="none"):
        return sample_layer(i, "Linear", a, b, act)
    layers = [layer("embed", 512, 256)]
    for n in range(12):
        layers += [layer(f"layers.{n}.attn.qkv", 256, 768), layer(f"layers.{n}.attn.proj", 768, 256),
                   layer(f"layers.{n}.mlp.up", 256, 1024, "gelu"), layer(f"layers.{n}.mlp.down", 1024, 256)]
    layers.append(layer("head", 256, 3072))
    tree = outline(layers)
    for block in tree[1]["children"]:
        for part in block["children"]:
            part["residual"] = True
    return layers, tree


def generic(i, kind, a, b, shapes, act="", **extra):
    """A layer of a served sample of any kind: `shapes` are its tensors, by role. A shape ending in "!" is an internal memory."""
    params = [{"name": f"{i}.{r}", "role": r, "shape": [n for n in shape if n != "!"], **({"buffer": True} if "!" in shape else {})} for r, shape in shapes.items()]
    return {"id": i, "name": i, "type": kind, "inputs": a, "outputs": b, "activation": act, "source": "recognised",
            "size": sum(torch.Size(p["shape"]).numel() for p in params), "params": params, **extra}


def generics():
    """A small CNN, a model with an LSTM, an embedding that shares its tensor with the head, and a model without layers."""
    cnn = [generic("conv1", "Conv2d", 3, 8, {"weight": [8, 3, 3, 3], "bias": [8]}, "relu"),
           generic("bn1", "BatchNorm", 8, 8, {"weight": [8], "bias": [8], "running_mean": [8, "!"], "running_var": [8, "!"], "num_batches_tracked": ["!"]}),
           generic("conv2", "Conv2d", 40, 64, {"weight": [64, 40, 3, 3], "bias": [64]}),
           generic("head", "Linear", 64, 10, {"weight": [10, 64], "bias": [10]})]
    lstm = [generic("conv", "Conv1d", 4, 16, {"weight": [16, 4, 5]}),
            generic("lstm", "Other", None, None, {"weight_ih_l0": [64, 16], "weight_hh_l0": [64, 16], "bias_ih_l0": [64]}),
            generic("out", "Linear", 16, 2, {"weight": [2, 16]})]
    tied = [generic("embed", "Embedding", 100, 16, {"weight": [100, 16]}),
            generic("fc", "Linear", 16, 16, {"weight": [16, 16]}, "gelu", source="assumed"),
            generic("head", "Linear", 16, 100, {})]
    tied[0]["params"][0]["shared"] = ["head.weight"]
    return {name: ([], layers, outline(layers), "unknown") for name, layers in (("cnn", cnn), ("lstm", lstm), ("tied", tied), ("empty", []))}


def samples():
    """The models only served to the browser: the names of their inputs, their layers, their tree and how these connect."""
    dense = sample_layer("dense", "Linear", 4, 3, "relu", roles=("weight",))  # Without bias.
    head = sample_layer("head", "Linear", 3, 2)
    bare, normalised = [dense, head], [dense, sample_layer("norm", "LayerNorm", 3, 3), head]
    return {"transformer": ([f"t{i}" for i in range(512)], *transformer(), "unknown"),
            "unbiased": (list("abcd"), bare, outline(bare, "series"), "series"),
            "normalised": (list("abcd"), normalised, outline(normalised, "series"), "series"), **generics()}


def spans(op):
    return tuple(slice(*r) for r in (op["rows"], op["cols"], *op.get("rest", [])) if r is not None)


def mock(page, base, asked=None):
    """Serves the samples as more models, from the answers of the example one. It also does what the samples need of a backend
    for tensors of more than two dimensions: `at`, `rest` and stored matrices. `asked` collects the bodies of `/diff`."""
    real = json.load(urlopen(base + "/api/models/mlp-2d"))
    original = real["versions"][0]
    changed = {"id": "v1", "name": "Version 1", "parent": "original", "created": None, "evaluation": original["evaluation"],
               "changes": [{"param": "layers.4.mlp.down.weight", "index": [2, 900], "before": 0.1, "after": 7.0,
                            "author": "manual", "proposed": None, "reason": ""}]}
    served, shapes = {}, {}
    for name, (inputs, layers, tree, flow) in samples().items():
        served[name] = {**copy.deepcopy(real), "name": name, "sha256": hashlib.sha256(name.encode()).hexdigest(), "origin": None,
                        "versions": [original, changed] if name == "transformer" else [original],
                        "structure": {"inputs": inputs, "layers": layers, "tree": tree, "flow": flow,
                                      "params": sum(x["size"] for x in layers), "note": "Sample with random weights."}}
        shapes[name] = {p["name"]: tuple(p["shape"]) for x in layers for p in x["params"]}
    cache = {}

    def tensor(model, vid, name):
        if (model, vid, name) not in cache:
            g = torch.Generator().manual_seed(sum(map(ord, name)))
            t = torch.randn(shapes[model][name], generator=g) * 0.2
            if vid == "v1" and name == "layers.4.mlp.down.weight":
                t[2, 900] = 7.0
            cache[model, vid, name] = t
        return cache[model, vid, name]

    def stored(model, vid, name):
        """The matrix that takes the place of a parameter: all of it doubled."""
        return tensor(model, vid, name) * 2

    def sliced(t, at):
        return t[(slice(None), slice(None), *at)] if t.dim() > 2 else t.reshape(1) if not t.dim() else t

    def patched(model, body):
        state = {k: tensor(model, body["base"], k).clone() for k in shapes[model]}
        for op in body.get("ops", []):
            if op["op"] == "matrix":
                state[op["param"]] = stored(model, body["base"], op["param"])
            elif "rest" in op:
                part = state[op["param"]][spans(op)]
                part.copy_(torch.full_like(part, op["value"]) if op["op"] == "set" else part * op["value"] if op["op"] == "mul" else part + op["value"])
            else:
                state = apply_ops(state, [op])
        for c in body.get("changes", []):
            state[c["param"]][tuple(c["index"])] = c["after"]
        return state

    def handle(route):
        url = urlparse(route.request.url)
        parts = url.path.split("/")[2:]
        if parts == ["models"]:
            return route.fulfill(json=[*json.load(urlopen(base + "/api/models")), *served])
        model = parts[1]
        if len(parts) == 2:
            return route.fulfill(json=served[model])
        if parts[-1] == "run":
            return route.fulfill(json=None)
        q = parse_qs(url.query)
        if parts[-1] == "diff":  # A patch with operations: the backend counts what it changes, and zones the slice asked for.
            body = route.request.post_data_json
            if asked is not None:
                asked.append(body)
            found = {}
            for k, v in patched(model, body).items():
                old = tensor(model, body["against"], k)
                if int((old != v).sum()):
                    at = body.get("at", {}).get(k, [0] * max(v.dim() - 2, 0))
                    found[k] = {"count": int((old != v).sum()), "zones": differences(sliced(old, at), sliced(v, at))["zones"]}
            return route.fulfill(json={"params": found})
        is_map = parts[-1] == "map"
        if parts[2] == "matrices":  # The only stored matrices are those of `conv1.weight`.
            t = stored(model, "original", "conv1.weight")
        elif parts[2] == "versions":
            t = tensor(model, parts[3], parts[5])
        else:
            return route.continue_()
        t = sliced(t, [int(x) for x in q["at"][0].split(",")] if "at" in q else [0] * max(t.dim() - 2, 0))
        if is_map:
            return route.fulfill(json=summarise(t, 32, 32))
        t = t.reshape(t.shape[0], -1)
        row, col = int(q.get("row", [0])[0]), int(q.get("col", [0])[0])
        route.fulfill(json={"shape": list(t.shape), "row": row, "col": col, "window": 32, "max": float(t.abs().max()),
                            "values": t[row:row + 32, col:col + 32].tolist()})

    page.route(lambda u: u.endswith("/api/models") or any(f"/api/models/{m}" in u for m in served), handle)


def checks(base):
    from playwright.sync_api import expect, sync_playwright
    SHOTS.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        for width, height in ((1400, 900), (400, 850)):
            page = browser.new_page(viewport={"width": width, "height": height}, locale="en-US")
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: m.type == "error" and errors.append(m.text))
            mock(page, base)
            flow(page, expect, width)
            assert not errors, errors
            page.close()
            for review in (not_finite, convolutions, other_kinds, bare_layers, welcome, without_examples, old_drafts, origin, focus_while_loading, ranges, contrast, unknown_flow, sidebar_reveals, edit_evaluate_save, blocks_by_hand, query_and_try, protocols, whole_matrices, settings, manage, importing, unmeasured):
                page = browser.new_page(viewport={"width": width, "height": height}, locale="en-US")
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                mock(page, base)
                review(page, expect)
                assert not errors, errors
                page.close()
        browser.close()
    print("All checks passed.")


def flow(page, expect, width):
    narrow = width < 640
    focused = lambda: page.evaluate("document.activeElement.dataset.id || document.activeElement.dataset.cell || document.activeElement.getAttribute('aria-label') || document.activeElement.textContent")

    def shot(name):
        page.wait_for_timeout(350)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"{name}: the page scrolls sideways"
        if not narrow and width > 1240:
            assert page.evaluate("document.documentElement.scrollHeight <= innerHeight"), f"{name}: the page grows below the app"
        page.screenshot(path=str(SHOTS / f"{name}-{width}.png"), full_page=True)

    def model(name):
        page.locator(".model select").select_option(name)
        expect(page.locator(".model select")).to_have_value(name)  # Loaded.
        expect(page.locator(".current")).to_have_count(1)
        page.get_by_role("tab", name="Structure").click()

    def sidebar():
        if page.locator(".side-toggle").is_visible() and page.locator(".side-toggle").get_attribute("aria-expanded") == "false":
            page.locator(".side-toggle").click()

    page.goto(BASE)
    expect(page.locator("svg.net")).to_be_visible()

    # The example: the same neuron view as before.
    model("mlp-2d")
    expect(page.locator("svg.net")).to_have_attribute("viewBox", "0 0 1000 388")
    expect(page.locator("svg.net .node")).to_have_count(19)
    expect(page.locator("svg.net line")).to_have_count(88)
    expect(page.get_by_label("Neurons and connections", exact=True)).to_be_checked()
    expect(page.locator(".blocks")).to_have_count(0)
    shot("example")

    # 2-64-32-1: still every neuron, without overlaps.
    model("medium")
    expect(page.locator("svg.net .node")).to_have_count(99)
    expect(page.locator("svg.net line")).to_have_count(2 * 64 + 64 * 32 + 32)
    ys = sorted(float(c.get_attribute("cy")) for c in page.locator("svg.net .node circle").all()[2:66])
    assert min(b - a for a, b in zip(ys, ys[1:])) >= 26, "neurons overlap"
    shot("medium")

    # 256-256-256: by blocks.
    model("wide")
    cards = page.locator(".block-main")
    expect(cards).to_have_count(4)
    expect(page.locator("svg.net")).to_have_count(0)
    expect(page.get_by_label("Neurons and connections", exact=True)).to_have_count(0)
    expect(page.locator(".flow-arrow:not([data-none])")).to_have_count(3)
    cards.nth(1).click()
    expect(page.locator(".facts")).to_contain_text("65,792")
    shot("wide-top")

    # The whole way down and back with the keyboard.
    cards.nth(1).focus()
    page.keyboard.press("Enter")
    expect(page.locator(".heat").first.locator("[role=gridcell]")).to_have_count(32 * 32)
    expect(page.locator(".heat[data-vector=true] [role=gridcell]")).to_have_count(32)
    expect(page.locator("[data-cell='capa2.weight:0,0']")).to_be_focused()
    page.keyboard.press("ArrowDown")
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowRight")
    expect(page.locator("[data-cell='capa2.weight:1,2']")).to_be_focused()
    label = page.locator(":focus").get_attribute("aria-label")
    assert label.startswith("Rows 9–16, columns 17–24: mean ") and "largest absolute value" in label, label
    expect(page.locator(".heat .readout").first).to_have_text(label + ".")
    shot("wide-map")
    page.keyboard.press("Enter")
    expect(page.locator("svg.net .node")).to_have_count(16)
    expect(page.locator("svg.net line")).to_have_count(64)
    expect(page.locator(".crumbs [aria-current=location]")).to_have_text("Rows 9–16, columns 17–24")
    assert "neuron 9." in focused(), focused()
    shot("wide-zone")
    page.get_by_role("button", name="Next columns").focus()
    page.keyboard.press("Enter")
    expect(page.locator(".crumbs [aria-current]")).to_have_text("Rows 9–16, columns 25–32")
    page.keyboard.press("Enter")
    page.get_by_role("button", name="Next rows").click()
    expect(page.locator(".crumbs [aria-current]")).to_have_text("Rows 17–24, columns 33–40")
    page.keyboard.press("Escape")
    expect(page.locator("[data-cell='capa2.weight:2,4']")).to_be_focused()
    page.keyboard.press("Escape")
    expect(page.locator(".block-main[data-id=capa2]")).to_be_focused()
    expect(page.locator(".block-main[data-id=capa2]")).to_have_attribute("aria-pressed", "true")

    # A neuron opens its row in the matrix, and the view is there on the way back.
    page.keyboard.press("Enter")
    expect(page.locator("[data-cell='capa2.weight:0,0']")).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.locator("svg.net .node")).to_have_count(16)
    page.keyboard.press("Enter")
    expect(page.get_by_role("tab", name="Matrix")).to_have_attribute("aria-selected", "true")
    expect(page.locator(".matrix tr[data-focus=true] th").first).to_have_text("1")
    page.get_by_role("tab", name="Structure").click()
    expect(page.locator(".crumbs [aria-current]")).to_have_text("Rows 1–8, columns 1–8")

    # A change of weight shows at every level.
    page.get_by_role("tab", name="Matrix").click()
    cell = page.locator(".matrix table").first.locator("tbody tr").nth(1).locator("td").nth(2)
    cell.dblclick()
    cell.locator("input").fill("5")
    cell.locator("input").press("Enter")
    page.get_by_role("tab", name="Structure").click()
    expect(page.locator("svg.net line.mod")).to_have_count(1)
    page.locator(".crumbs").get_by_role("button", name="Model").click()
    expect(page.locator(".block").nth(1).locator(".badge")).to_have_text("1 weight changed")
    expect(page.locator(".block .badge")).to_have_count(1)
    shot("wide-changed")
    page.locator(".block").nth(1).get_by_role("button", name="Open Layer 2").click()
    expect(page.locator(".cells [data-mod=true]")).to_have_count(1)
    expect(page.locator("[data-cell='capa2.weight:0,0']")).to_have_text("1")
    shot("wide-changed-map")

    # Changing language keeps the level.
    page.locator(".top .language").select_option("ca")
    expect(page.locator(".crumbs [aria-current]")).to_have_text("Capa 2")
    expect(page.locator(".heat h3").first).to_contain_text("Pesos")
    expect(page.locator(".cells [data-mod=true]")).to_have_count(1)
    shot("wide-catalan")
    page.locator(".siblings [data-side='1']").click()
    expect(page.locator(".crumbs [aria-current]")).to_have_text("Capa 3")
    page.locator(".top .language").select_option("en")

    # A layer picked in the sidebar is shown in its place.
    sidebar()
    page.locator(".tree button[title]").first.wait_for()
    page.locator(".side nav").first.get_by_role("button", name="Output").first.click()
    expect(page.locator(".block-main[data-id=capa4]")).to_have_attribute("aria-pressed", "true")

    # The sample transformer.
    model("transformer")
    sidebar()
    tree = page.locator(".side nav").first
    expect(tree.locator("button[aria-expanded]")).to_have_count(1)
    expect(tree.locator("button[aria-expanded=false]")).to_have_count(1)
    expect(page.locator(".block-main")).to_have_count(3)
    expect(page.get_by_text("The names do not say how these parts are connected.")).to_be_visible()
    expect(page.locator(".flow-arrow")).to_have_count(0)
    expect(page.locator(".block .times")).to_have_text("×12")
    shot("transformer-top")
    tree.get_by_role("button", name="layers 0 – layers 11 ×12").click()
    tree.get_by_role("button", name="layers 4", exact=True).click()
    tree.get_by_role("button", name="mlp", exact=True).click()
    shot("transformer-sidebar")
    tree.get_by_role("button", name="down", exact=True).click()
    expect(page.locator(".block-main[data-id='layers.4.mlp.down']")).to_have_attribute("aria-pressed", "true")
    expect(page.locator(".crumbs [aria-current]")).to_have_text("mlp")
    if page.locator(".side-toggle").is_visible():
        page.locator(".side-toggle").click()
    page.locator(".crumbs").get_by_role("button", name="Model").click()
    expect(page.locator(".block .badge")).to_have_count(0)
    sidebar()
    page.locator(".versions button").first.click()  # The newest, with a change.
    if page.locator(".side-toggle").is_visible():
        page.locator(".side-toggle").click()
    expect(page.locator(".block .badge")).to_have_text("1 weight changed")
    page.locator(".block-main").nth(1).dblclick()
    expect(page.locator(".block-main")).to_have_count(12)
    expect(page.locator(".block .badge")).to_have_count(1)
    shot("transformer-repeat")
    page.locator(".block-main[data-id='layers.4']").focus()
    page.keyboard.press("Enter")
    expect(page.locator(".block-main[data-id='layers.4.attn']")).to_be_focused()
    expect(page.locator(".block-main").first).to_contain_text("+ input")
    expect(page.locator(".siblings .btn")).to_have_count(2)
    shot("transformer-block")
    page.locator(".block-main[data-id='layers.4.mlp']").focus()
    page.keyboard.press("Enter")
    page.locator(".block-main[data-id='layers.4.mlp.down']").focus()
    page.keyboard.press("Enter")
    expect(page.locator(".cells [data-mod=true]")).to_have_count(1)
    expect(page.locator(".crumbs li")).to_have_count(5)
    shot("transformer-map")
    page.locator(".cells [data-mod=true]").dblclick()
    expect(page.locator("svg.net line.mod")).to_have_count(1)
    expect(page.locator("svg.net .node")).to_have_count(32 + 8)
    shot("transformer-zone")
    # A zone larger than a view is walked in pieces.
    for _ in range(3):
        page.keyboard.press("Escape")
    page.locator(".crumbs").get_by_role("button", name="Model").click()
    page.locator(".block-main[data-id=head]").focus()
    page.keyboard.press("Enter")
    expect(page.locator("[data-cell='head.weight:0,0']")).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.locator(".crumbs [aria-current]")).to_have_text("Rows 1–32, columns 1–8")
    page.get_by_role("button", name="Next rows").click()
    expect(page.locator(".crumbs [aria-current]")).to_have_text("Rows 33–64, columns 1–8")
    page.get_by_role("button", name="Next rows").click()
    page.get_by_role("button", name="Next rows").click()
    expect(page.locator(".crumbs [aria-current]")).to_have_text("Rows 97–128, columns 1–8")
    assert page.get_by_role("button", name="Previous columns").get_attribute("aria-disabled") == "true"
    page.keyboard.press("Escape")
    expect(page.locator("[data-cell='head.weight:1,0']")).to_be_focused()


def start(page, expect, name):
    page.goto(BASE)
    expect(page.locator("svg.net")).to_be_visible()
    page.locator(".model select").select_option(name)
    expect(page.locator(".model select")).to_have_value(name)  # Loaded.
    page.get_by_role("tab", name="Structure").click()
    expect(page.locator(".block-main").first).to_be_visible()


def open_block(page, key):
    page.locator(f".block-main[data-id='{key}']").focus()
    page.keyboard.press("Enter")


def bare_layers(page, expect):
    """Layers without bias and a normalization, whose weights are a vector."""
    width = page.viewport_size["width"]

    def shot(name):
        page.wait_for_timeout(350)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"{name}: the page scrolls sideways"
        page.screenshot(path=str(SHOTS / f"{name}-{width}.png"), full_page=True)

    def form(where):
        box = page.locator(f"{where} details.by-hand")
        if box.get_attribute("open") is None:
            box.locator("summary").click()
        return box

    def edit(cell, value):
        cell.dblclick()
        cell.locator("input").fill(value)
        cell.locator("input").press("Enter")

    # A chain of matrices keeps its drawing: without bias there is none to show.
    page.goto(BASE)
    expect(page.locator("svg.net")).to_be_visible()
    page.locator(".model select").select_option("unbiased")
    expect(page.locator(".model select")).to_have_value("unbiased")  # Loaded.
    expect(page.locator("svg.net .node")).to_have_count(4 + 3 + 2)
    expect(page.locator("svg.net line")).to_have_count(12 + 6)
    expect(page.locator(".layer-main").first).to_contain_text("12 parameters")
    page.get_by_role("tab", name="Matrix").click()
    expect(page.locator(".matrix h3")).to_have_text(["Weights 3 × 4"])
    edit(page.locator(".matrix td").first, "5")
    page.get_by_role("tab", name="Structure").click()
    expect(page.locator("svg.net line.mod")).to_have_count(1)
    expect(page.locator(".layer .badge")).to_have_text("1 weight changed")
    expect(page.get_by_role("button", name="dense, neuron 1. Open the matrix.", exact=True)).to_have_count(1)
    shot("bare-diagram")

    # With a normalization there are no chains to draw: blocks.
    start(page, expect, "normalised")
    expect(page.locator(".block-main")).to_have_count(3)
    expect(page.locator("svg.net")).to_have_count(0)
    expect(page.get_by_label("Neurons and connections", exact=True)).to_have_count(0)
    expect(page.locator(".block-main[data-id=norm]")).to_contain_text("LayerNorm, 3 → 3")
    expect(page.locator(".block-main[data-id=norm]")).to_contain_text("6 parameters")
    dims = page.locator(".side .dims")
    expect(dims.nth(0)).to_have_attribute("title", "Open the matrix: weights 3 × 4")
    expect(dims.nth(1)).to_have_attribute("title", "Open the matrix: weights 3, biases 3")
    shot("bare-blocks")

    open_block(page, "dense")
    expect(page.locator("svg.net .node")).to_have_count(7)
    expect(page.locator("svg.net line")).to_have_count(12)
    expect(page.locator(".heat")).to_have_count(0)
    box = form(".facts")
    box.get_by_label("Value").fill("2")
    expect(box).to_contain_text("Touches 12 weights.")
    page.keyboard.press("Escape")

    # The maps of a normalization: two columns of values, each with its own name.
    open_block(page, "norm")
    expect(page.locator(".heat h3")).to_have_text(["Weights 3", "Biases 3"])
    expect(page.locator(".heat[data-vector=true] [role=gridcell]")).to_have_count(6)
    first = page.locator("[data-cell='norm.weight:0,0']")
    expect(first).to_be_focused()
    expect(first).to_have_attribute("aria-label", re.compile(r"^Row 1, weight: mean "))
    expect(page.locator("[data-cell='norm.bias:0,0']")).to_have_attribute("aria-label", re.compile(r"^Row 1, bias: mean "))
    shot("bare-map")
    page.keyboard.press("Enter")
    expect(page.locator(".crumbs [aria-current]")).to_have_text("Row 1")
    expect(page.locator(".window [role=status]")).to_have_text("Row 1 of 3")
    expect(page.locator(".window button")).to_have_count(2)
    expect(page.locator("svg.net")).to_have_count(0)
    expect(page.locator(".blocks").get_by_role("button", name="Open the matrix of norm")).to_be_focused()
    box = form(".blocks")
    box.get_by_label("Value").fill("2")
    expect(box).to_contain_text("Touches 1 weight.")
    box.get_by_role("button", name="Add to the patch").click()
    page.keyboard.press("Escape")
    expect(first).to_be_focused()
    expect(first).to_have_text("1")

    # The matrix tab, and changes by hand to the whole layer and to one weight.
    page.locator(".side .dims").nth(1).evaluate("e => e.click()")  # The sidebar may be folded.
    expect(page.locator(".matrix h3")).to_have_text(["Weights 3", "Biases 3"])
    weights_, biases = page.locator(".matrix table").nth(0), page.locator(".matrix table").nth(1)
    expect(weights_.locator("thead th")).to_have_text(["Neuron", "weight"])
    expect(biases.locator("thead th")).to_have_text(["Neuron", "bias"])
    box = form("#panel")
    expect(box).to_contain_text("Touches 6 weights.")
    box.get_by_label("Applies to").select_option("one")
    box.get_by_label("Neuron", exact=True).fill("2")
    expect(box).to_contain_text("Touches 2 weights.")
    edit(weights_.locator("td").nth(2), "5")
    expect(weights_.locator("td").nth(2)).to_have_attribute("data-state", "on")
    shot("bare-matrix")
    page.get_by_role("tab", name="Proposal").click()
    expect(page.locator(".changes tr[data-op]")).to_contain_text("norm, neuron 1, weight: × 2")
    expect(page.locator(".changes tr[data-op]")).to_contain_text("norm.weight[0] *= 2")
    page.get_by_role("tab", name="Structure").click()
    page.locator(".crumbs").get_by_role("button", name="Model").click()
    expect(page.locator(".block .badge")).to_have_text("2 weights changed")
    page.locator(".top .language").select_option("ca")
    open_block(page, "norm")
    expect(page.locator(".heat h3")).to_have_text(["Pesos 3", "Biaixos 3"])
    expect(page.locator("[data-cell='norm.weight:0,0']")).to_have_attribute("aria-label", re.compile(r"^Fila 1, pes: mitjana "))
    page.locator(".top .language").select_option("en")


def convolutions(page, expect):
    """Tensors of more than two dimensions: one slice at a time, shared by the map, the zone and the matrix, and internal memories."""
    width = page.viewport_size["width"]
    asked = []
    mock(page, BASE, asked)

    def shot(name):
        page.wait_for_timeout(350)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"{name}: the page scrolls sideways"
        page.screenshot(path=str(SHOTS / f"{name}-{width}.png"), full_page=True)

    def form(where):
        box = page.locator(f"{where} details.by-hand")
        if box.get_attribute("open") is None:
            box.locator("summary").click()
        return box

    def matrix_of(layer):
        page.locator(".side button.dims").nth(layer).evaluate("e => e.click()")  # The sidebar may be folded.

    spin = lambda where, name: page.locator(where).first.get_by_role("spinbutton", name=name)
    cell = lambda: page.locator(".matrix table").first.locator("tbody tr").nth(1).locator("td").nth(2)

    start(page, expect, "cnn")
    expect(page.locator(".block-main[data-id=conv1]")).to_contain_text("Conv2d, 3 → 8")
    expect(page.locator("svg.net")).to_have_count(0)
    open_block(page, "conv1")
    weights_ = page.locator(".heat").first
    expect(weights_.locator("h3")).to_have_text("Weights 8 × 3 × 3 × 3")
    expect(weights_.locator("[role=gridcell]")).to_have_count(8 * 3)
    expect(weights_.get_by_role("spinbutton")).to_have_count(2)
    expect(page.locator(".heat[data-vector=true]").get_by_role("spinbutton")).to_have_count(0)
    first = page.locator("[data-cell='conv1.weight:0,0']")
    expect(first).to_be_focused()

    # A selector with the keyboard: arrows, a typed number, the ends and the buttons. Out of range stays inside.
    before = first.get_attribute("aria-label")
    row = spin(".heat", "Kernel row")
    expect(row).to_have_attribute("aria-valuemax", "3")
    row.focus()
    page.keyboard.press("ArrowUp")
    expect(row).to_have_value("2")
    expect(first).not_to_have_attribute("aria-label", before)
    expect(row).to_be_focused()
    page.keyboard.press("End")
    expect(row).to_have_value("3")
    row.fill("9")
    row.press("Enter")
    expect(row).to_have_value("3")
    row.fill("x")
    row.press("Enter")
    expect(row).to_have_value("3")
    previous = weights_.get_by_role("button", name="Previous: kernel row")
    previous.focus()
    page.keyboard.press("Enter")
    expect(row).to_have_value("2")
    expect(previous).to_be_focused()
    spin(".heat", "Kernel column").fill("2")
    spin(".heat", "Kernel column").press("Enter")
    shot("cnn-map")

    # The matrix of the same parameter shows the same slice. A change in it is of that slice only.
    matrix_of(0)
    expect(spin(".matrix", "Kernel row")).to_have_value("2")
    expect(spin(".matrix", "Kernel column")).to_have_value("2")
    expect(page.locator(".matrix table").first.locator("thead th")).to_have_text(["Output channel", "input channel 1", "input channel 2", "input channel 3"])
    old = cell().inner_text()
    cell().dblclick()
    expect(cell().locator("input")).to_have_attribute("aria-label", "New value, output channel 2, input channel 3")
    cell().locator("input").fill("5")
    cell().locator("input").press("Enter")
    expect(cell()).to_have_attribute("data-state", "on")
    expect(cell()).to_contain_text(old)
    expect(page.locator(".matrix .elsewhere")).to_have_count(1)
    expect(page.locator(".matrix .elsewhere")).to_have_text("")
    spin(".matrix", "Kernel column").press("ArrowUp")
    expect(page.locator(".matrix .elsewhere")).to_have_text("1 change in other slices")
    expect(cell()).not_to_have_attribute("data-state", "on")
    expect(cell()).not_to_contain_text("5.000")
    shot("cnn-matrix")
    page.get_by_role("tab", name="Proposal").click()
    expect(page.locator(".changes tbody tr")).to_contain_text("conv1, output channel 2")
    expect(page.locator(".changes tbody tr")).to_contain_text("weight, input channel 3, kernel row 2, kernel column 2")
    expect(page.locator(".changes code")).to_have_text("conv1.weight[1,2,1,1]")

    # The map marks the change only in its slice.
    page.get_by_role("tab", name="Structure").click()
    expect(spin(".heat", "Kernel column")).to_have_value("3")
    expect(page.locator(".cells [data-mod=true]")).to_have_count(0)
    expect(weights_.locator(".elsewhere")).to_have_text("1 change in other slices")
    spin(".heat", "Kernel column").press("ArrowDown")
    expect(page.locator(".cells [data-mod=true]")).to_have_count(1)
    expect(page.locator("[data-cell='conv1.weight:1,2']")).to_have_attribute("data-mod", "true")
    expect(weights_.locator(".elsewhere")).to_have_text("")

    # By hand on a zone: its ranges and only the slice shown, said in words.
    page.locator(".crumbs").get_by_role("button", name="Model").click()
    open_block(page, "conv2")
    spin(".heat", "Kernel row").press("ArrowUp")
    spin(".heat", "Kernel column").press("ArrowUp")
    zone = page.locator("[data-cell='conv2.weight:0,0']")
    expect(zone).to_have_attribute("aria-label", re.compile(r"^Output channels 1–2, input channel 1: "))
    zone.focus()
    page.keyboard.press("Enter")
    expect(page.locator(".crumbs [aria-current]")).to_have_text("Output channels 1–2, input channel 1")
    expect(page.locator(".blocks").get_by_role("spinbutton", name="Kernel row")).to_have_value("2")
    box = form(".blocks")
    expect(box.locator("summary")).to_contain_text("Weights, output channels 1–2, input channel 1, kernel row 2, kernel column 2")
    box.get_by_label("Value").fill("2")
    expect(box).to_contain_text("Touches 2 weights.")
    box.get_by_role("button", name="Add to the patch").click()
    expect(page.locator("footer.bar")).to_contain_text("Added to the patch.")
    shot("cnn-zone")
    page.locator(".blocks").get_by_role("spinbutton", name="Kernel row").press("ArrowDown")
    expect(page.locator(".blocks .elsewhere")).to_have_text("2 changes in other slices")
    page.locator(".blocks").get_by_role("spinbutton", name="Kernel row").press("ArrowUp")
    expect(page.locator(".blocks .elsewhere")).to_have_text("")
    assert asked[-1]["at"]["conv2.weight"] == [1, 1], asked[-1].get("at")
    assert asked[-1]["ops"] == [{"param": "conv2.weight", "rows": [0, 2], "cols": [0, 1], "rest": [[1, 2], [1, 2]], "op": "mul", "value": 2, "author": "manual", "reason": ""}], asked[-1]["ops"]
    page.locator(".crumbs").get_by_role("button", name="conv2").click()
    expect(zone).to_have_attribute("data-mod", "true")
    expect(zone).to_have_text("2")

    # On the whole layer, all its slices; on one output channel, the whole first index.
    page.locator(".crumbs").get_by_role("button", name="Model").click()
    expect(page.locator(".block .badge")).to_have_text(["1 weight changed", "2 weights changed"])
    page.locator(".block-main[data-id=conv2]").click()
    box = form(".facts")
    box.get_by_label("Value").fill("2")
    expect(box).to_contain_text("Touches 23,104 weights.")
    box.get_by_label("Applies to").select_option(label="One output channel")
    box.get_by_label("Output channel", exact=True).fill("65")
    box.get_by_role("button", name="Add to the patch").click()
    expect(box.get_by_role("alert")).to_have_text("Enter an output channel between 1 and 64.")
    box.get_by_label("Output channel", exact=True).fill("3")
    expect(box).to_contain_text("Touches 361 weights.")
    box.get_by_role("button", name="Add to the patch").click()
    page.get_by_role("tab", name="Proposal").click()
    ops = page.locator(".changes tr[data-op]")
    expect(ops).to_have_count(3)
    expect(ops.nth(0)).to_contain_text("conv2, output channels 1–2, input channel 1, kernel row 2, kernel column 2: × 2")
    expect(ops.nth(0)).to_contain_text("conv2.weight[0:2, 0, 1, 1] *= 2")
    expect(ops.nth(1)).to_contain_text("conv2, output channel 3: × 2")
    expect(ops.nth(1)).to_contain_text("conv2.weight[2, :, :, :] *= 2")
    expect(ops.nth(1)).to_contain_text("360 weights")

    # Internal memories: seen, not edited, and left out of the changes by hand.
    page.get_by_role("tab", name="Structure").click()
    open_block(page, "bn1")
    expect(page.locator(".heat h3")).to_have_text(["Weights 8", "Biases 8", "running_mean 8", "running_var 8", "num_batches_tracked 1"])
    expect(page.get_by_text("Internal memory: it can be seen but not edited.")).to_have_count(3)
    box = form(".facts")
    expect(box).to_contain_text("Touches 16 weights.")
    page.locator("[data-cell='bn1.running_mean:0,0']").focus()
    page.keyboard.press("Enter")
    expect(page.locator(".crumbs [aria-current]")).to_have_text("Row 1")
    expect(page.locator(".blocks details.by-hand")).to_have_count(0)
    matrix_of(1)
    memory = page.locator(".matrix table").nth(2)
    expect(memory).to_have_attribute("aria-readonly", "true")
    expect(memory.locator("td[aria-readonly=true]")).to_have_count(8)
    memory.locator("td").first.focus()
    page.keyboard.press("Enter")
    page.keyboard.press("5")
    memory.locator("td").first.dblclick()
    expect(memory.locator("input")).to_have_count(0)
    expect(page.locator(".matrix table").first.locator("[aria-readonly]")).to_have_count(0)
    shot("cnn-memories")

    # The draft survives a reload, with its slices counted from the first one.
    start(page, expect, "cnn")
    expect(page.locator(".block .badge")).to_have_count(2)
    page.get_by_role("tab", name="Proposal").click()
    expect(ops).to_have_count(3)
    expect(page.locator(".changes code").last).to_have_text("conv1.weight[1,2,1,1]")
    page.locator(".top .language").select_option("ca")
    expect(ops.nth(0)).to_contain_text("conv2, canals de sortida 1–2, canal d'entrada 1, fila 2 del nucli, columna 2 del nucli: × 2")
    expect(page.locator(".changes tbody tr").last).to_contain_text("conv1, canal de sortida 2")
    matrix_of(0)
    expect(spin(".matrix", "Fila del nucli")).to_have_value("1")
    expect(page.locator(".matrix .elsewhere")).to_have_text("1 canvi en altres talls")
    shot("cnn-catalan")
    page.locator(".top .language").select_option("en")

    # A stored matrix for a tensor of four dimensions: before and after, slice by slice.
    page.evaluate("""sha => localStorage.setItem(`weightspace-drafts-${sha}`, JSON.stringify({ original: { changes: [], chain: [], library: {}, rounds: [],
        ops: [{ param: 'conv1.weight', rows: [0, 8], cols: [0, 3], rest: [[0, 3], [0, 3]], op: 'matrix', value: null, ref: 'sample', author: 'llm', reason: '', on: true }] } }))""",
                  hashlib.sha256(b"cnn").hexdigest())
    start(page, expect, "cnn")
    page.get_by_role("tab", name="Proposal").click()
    expect(ops).to_contain_text("conv1.weight (8 × 3 × 3 × 3)")
    page.get_by_role("button", name=re.compile("^See before and after")).click()
    twin = page.locator(".twin")
    expect(twin.locator(".cells")).to_have_count(2)
    expect(twin).to_contain_text("Rows: output channels. Columns: input channels.")
    paint = lambda: twin.locator(".cells").first.inner_html()
    old = paint()
    twin.get_by_role("spinbutton", name="Kernel column").press("ArrowUp")
    expect(twin.get_by_role("spinbutton", name="Kernel column")).to_have_value("2")
    page.wait_for_function("old => document.querySelector('.twin .cells').innerHTML !== old", arg=old)
    shot("cnn-before-after")
    matrix_of(0)
    expect(spin(".matrix", "Kernel column")).to_have_value("2")
    expect(cell()).to_have_attribute("data-state", "on")
    now, was = page.evaluate("""() => { const td = document.querySelector('.matrix td'), n = x => Number(x.replace('−', '-'))
        return [n(td.firstChild.textContent), n(td.querySelector('s').textContent)] }""")
    assert abs(now - 2 * was) < 0.002, (now, was)


def other_kinds(page, expect):
    """Layers that are not a chain of Linear ones: any size, shared tensors, a guessed activation and models with no layers."""
    width = page.viewport_size["width"]

    def shot(name):
        page.wait_for_timeout(350)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"{name}: the page scrolls sideways"
        page.screenshot(path=str(SHOTS / f"{name}-{width}.png"), full_page=True)

    def matrix_of(layer):
        page.locator(".side button.dims").nth(layer).evaluate("e => e.click()")

    start(page, expect, "lstm")
    card = page.locator(".block-main[data-id=lstm]")
    expect(card).to_contain_text("Other, 64 × 16, 64 × 16, 64")
    expect(card).not_to_contain_text("→")
    card.click()
    expect(page.locator(".facts dt")).to_have_text(["Identifier", "Type", "Size", "Parameters"])
    shot("lstm-blocks")
    matrix_of(1)
    expect(page.locator(".pane-head p").first).to_have_text("Other, 64 × 16, 64 × 16, 64. Double-click or press Enter to edit a weight.")
    expect(page.locator(".matrix table").first.locator("thead th").first).to_have_text("Row")
    box = page.locator("#panel details.by-hand")
    box.locator("summary").click()
    box.get_by_label("Applies to").select_option(label="One row")
    expect(box).to_contain_text("Touches 33 weights.")
    box.get_by_label("Value").fill("2")
    box.get_by_role("button", name="Add to the patch").click()
    page.get_by_role("tab", name="Proposal").click()
    expect(page.locator(".changes tr[data-op]").first).to_contain_text("lstm, row 1, weight_ih_l0: × 2")
    matrix_of(0)
    selector = page.locator(".matrix .slices").get_by_role("spinbutton")
    expect(selector).to_have_attribute("aria-label", "Dimension 3")
    expect(selector).to_have_attribute("aria-valuemax", "5")
    shot("lstm-conv1d")

    start(page, expect, "tied")
    expect(page.locator(".block-main[data-id=fc]")).to_contain_text("Linear, 16 → 16")
    page.locator(".block-main[data-id=fc]").click()
    expect(page.locator(".facts")).to_contain_text("gelu (assumed)")
    expect(page.locator(".facts")).to_contain_text("the file of weights does not say which activation follows")
    shot("tied-blocks")
    open_block(page, "embed")
    expect(page.get_by_text("Shared with head.weight: a change applies to both.")).to_be_visible()
    expect(page.locator("svg.net")).to_have_count(0)
    matrix_of(0)
    expect(page.get_by_text("Shared with head.weight: a change applies to both.")).to_be_visible()
    expect(page.locator(".matrix table thead th").first).to_have_text("Entry")
    expect(page.locator(".matrix table thead th").nth(1)).to_have_text("column 1")
    expect(page.locator(".window span").first).to_have_text("Entries 1–32 of 100, columns 1–16 of 16")
    expect(page.locator("#panel details.by-hand option").nth(1)).to_have_text("One entry")
    shot("tied-matrix")
    expect(page.locator(".side button.dims")).to_have_count(2)  # The head has no tensor of its own.
    toggle = page.locator(".side-toggle")
    if toggle.is_visible():
        toggle.click()
    page.locator(".side nav").first.get_by_role("button", name="head", exact=True).click()
    if toggle.is_visible():
        toggle.click()
    page.get_by_role("tab", name="Matrix").click()
    expect(page.locator(".pane-head p").first).to_have_text("Linear, 16 → 100. This layer has no parameters of its own.")
    expect(page.locator("#panel details.by-hand")).to_have_count(0)

    page.locator(".model select").select_option("empty")
    expect(page.get_by_text("This model has no layers to show.")).to_be_visible()
    page.get_by_role("tab", name="Matrix").click()
    expect(page.locator("#panel table")).to_have_count(0)


def not_finite(page, expect):
    """A real file with weights that are not finite, opened by the backend: seen, set by hand, and never in the way."""
    width = page.viewport_size["width"]

    def shot(name):
        page.wait_for_timeout(350)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"{name}: the page scrolls sideways"
        page.screenshot(path=str(SHOTS / f"{name}-{width}.png"), full_page=True)

    def form(where):
        box = page.locator(f"{where} details.by-hand")
        if box.get_attribute("open") is None:
            box.locator("summary").click()
        return box

    def matrix_of(name):
        page.locator(".side button.dims").filter(has_text=f"open the matrix of {name}").evaluate("e => e.click()")

    # What it needs of the backend for tensors of more than two dimensions, shared ones and internal memories.
    real = json.load(urlopen(BASE + "/api/models/zz-any"))
    layers = {x["id"]: x for x in real["structure"]["layers"]}
    params = {p["name"]: p for x in layers.values() for p in x["params"]}
    assert params["emb.weight"]["shared"] == ["out.weight"] and "out.weight" not in params, params
    assert "out" not in layers  # All it has is shared: it is not listed.
    assert params["bn.num_batches_tracked"] == {"name": "bn.num_batches_tracked", "role": "num_batches_tracked", "shape": [], "buffer": True}
    at = f"{BASE}/api/models/zz-any/versions/original/params"
    assert json.load(urlopen(f"{at}/bn.num_batches_tracked"))["values"] == [[0]]
    assert json.load(urlopen(f"{at}/bn.num_batches_tracked/map"))["shape"] == [1, 1]
    assert json.load(urlopen(f"{at}/conv.weight?at=0,0"))["values"][0][0] == "NaN"
    assert json.load(urlopen(f"{at}/conv.weight?at=1,2"))["shape"] == [80, 2]

    start(page, expect, "zz-any")
    open_block(page, "conv")
    zone = page.locator("[data-cell='conv.weight:0,0']")
    expect(zone).to_have_text("!")
    expect(zone).to_have_attribute("aria-label", re.compile(r"^Output channels 1–2, input channel 1: has values that are not finite$"))
    assert zone.evaluate("e => e.style.background") == ""
    assert "NaN%" not in page.locator(".heats").inner_html()
    shot("notfinite-map")
    page.locator(".heat").first.get_by_role("spinbutton", name="Kernel row").press("ArrowUp")
    expect(zone).not_to_have_text("!")
    page.locator(".heat").first.get_by_role("spinbutton", name="Kernel row").press("ArrowDown")
    expect(zone).to_have_text("!")

    # Multiplying over them is refused with the reason; setting them works, and only that counts as a change.
    zone.focus()
    page.keyboard.press("Enter")
    box = form(".blocks")
    box.get_by_label("Value").fill("2")
    box.get_by_role("button", name="Add to the patch").click()
    expect(page.locator("footer.bar [role=alert]")).to_contain_text("some value is not finite")
    page.locator("footer.bar").get_by_role("button", name="Discard").click()
    box = form(".blocks")
    box.get_by_label("Change", exact=True).select_option("set")
    box.get_by_role("button", name="Add to the patch").click()
    expect(page.locator("footer.bar [role=alert]")).to_have_count(0)
    page.locator(".crumbs").get_by_role("button", name="conv").click()
    expect(zone).to_have_text("2")
    page.locator(".crumbs").get_by_role("button", name="Model").click()
    expect(page.locator(".block .badge")).to_have_text("2 weights changed")

    # The matrix: written, without colour, and editable to a finite value.
    matrix_of("fc")
    weights_, biases = page.locator(".matrix table").nth(0), page.locator(".matrix table").nth(1)
    first, second = weights_.locator("tbody td").first, biases.locator("tbody td").nth(1)
    expect(first).to_have_text("∞")
    expect(second).to_have_text("−∞")
    expect(first).not_to_have_attribute("data-state", "on")
    assert "%" not in (first.get_attribute("style") or "").replace(" 0%", ""), first.get_attribute("style")
    first.dblclick()
    expect(first.locator("input")).to_have_value("")
    first.locator("input").press("Enter")
    expect(first.locator("input")).to_have_count(0)
    expect(first).not_to_have_attribute("data-state", "on")
    first.dblclick()
    first.locator("input").fill("0.5")
    first.locator("input").press("Enter")
    expect(first).to_have_attribute("data-state", "on")
    expect(first).to_contain_text("0.500")
    expect(first.locator("s")).to_have_text("∞")
    shot("notfinite-matrix")
    page.get_by_role("tab", name="Proposal").click()
    row = page.locator(".changes tbody tr:not([data-op])")
    expect(row).to_contain_text("∞")
    expect(row).not_to_contain_text("Infinity")

    # The neuron diagram of the layer, and the draft after a reload.
    start(page, expect, "zz-any")
    open_block(page, "fc")
    expect(page.locator("svg.net line")).to_have_count(256)
    assert not re.search(r'="(NaN|Infinity)', page.locator("svg.net").inner_html())
    shot("notfinite-neurons")
    matrix_of("fc")
    expect(first.locator("s")).to_have_text("∞")
    expect(second).to_have_text("−∞")

    # A shared tensor, the internal memory of no dimensions and the output without tensors of its own.
    matrix_of("emb")
    expect(page.get_by_text("Shared with out.weight: a change applies to both.")).to_be_visible()
    matrix_of("bn")
    expect(page.locator(".matrix h3").last).to_have_text("num_batches_tracked 1")
    expect(page.locator(".matrix table").last.locator("td")).to_have_text("0.000")
    page.locator("footer.bar").get_by_role("button", name="Discard").click()


def welcome(page, expect):
    """Without models, the example is offered and opens at once."""
    width = page.viewport_size["width"]
    asked = []

    def example(route):
        asked.append(route.request.method)
        route.continue_()

    page.route(lambda u: u.endswith("/api/models"), lambda r: r.fallback() if asked else r.fulfill(json=[]))
    page.route("**/api/models/example", example)
    page.goto(BASE)
    expect(page.get_by_text("Open the example MLP, which classifies points into two classes. It is already trained and stays on this computer.")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "welcome: the page scrolls sideways"
    page.screenshot(path=str(SHOTS / f"welcome-{width}.png"), full_page=True)
    page.locator(".language").select_option("ca")
    expect(page.get_by_text("Obre l'MLP d'exemple, que classifica punts en dues classes. Ja ve entrenat i es queda en aquest ordinador.")).to_be_visible()
    expect(page.get_by_role("button", name="Obre l'MLP d'exemple")).to_be_visible()
    page.locator(".language").select_option("en")
    page.get_by_role("button", name="Open the example MLP").click()
    expect(page.locator("svg.net")).to_be_visible()
    assert asked == ["POST"], asked


ODD = "tiny net #1 50%"  # A name that only works encoded.


def opened(count=2):
    """What the backend says of an imported network of `count` linear layers, the first activation and every fifth one assumed."""
    sizes = [4, *([3] * (count - 1)), 2]
    layers = [sample_layer(f"net.{n}", "Linear", a, b, "relu" if n < count - 1 else "") for n, (a, b) in enumerate(zip(sizes, sizes[1:]))]
    cards = [{"type": "linear", "params": x["id"], "activation": x["activation"], "source": "assumed" if n % 5 == 0 else "recognised"} for n, x in enumerate(layers)]
    for x, c in zip(layers, cards):
        x["source"] = c["source"]
    return {"card": {"name": "tiny", "task": "other", "description": "", "network": {"kind": "layers", "layers": cards}},
            "structure": {"inputs": list("abcd"), "layers": layers, "tree": outline(layers, "series"), "flow": "series",
                          "params": sum(x["size"] for x in layers), "note": ""},
            "notes": [{"level": "assumed", "text": "The file does not say which activations there are: ReLU is assumed."},
                      {"level": "warning", "text": "One tensor is not a number and was left out."}]}


def fits(page, where):
    """Nothing sticks out of the page or of the open dialog."""
    wide = page.evaluate("""() => { const d = document.querySelector('dialog[open]')
        return [document.documentElement.scrollWidth - innerWidth, d ? d.scrollWidth - d.clientWidth : 0] }""")
    assert max(wide) <= 0, (where, wide)


def both(page, name):
    fits(page, name)
    page.screenshot(path=str(SHOTS / f"{name}-{page.viewport_size['width']}.png"))


def importing(page, expect):
    """Choosing, sending, reviewing and saving a model, with the backend made up."""
    seen = {"files": [], "deleted": 0, "saved": [], "hold": False, "fail": "", "count": 2, "exists": False}
    held = []

    def handle(route):
        request = route.request
        path = urlparse(request.url).path.split("/api/imports")[1].split("/")[1:]
        if request.method == "DELETE":
            seen["deleted"] += 1
            return route.fulfill(json={})
        if not path:
            return route.fulfill(json={"id": "i1"})
        if len(path) > 1 and path[1] == "files":
            seen["files"].append(unquote(path[2]))
            return held.append(route) if seen["hold"] else route.fulfill(json={"files": []})
        if path[-1] == "inspect":
            if seen["fail"]:
                return route.fulfill(status=422, json={"error": seen["fail"]})
            info = {"name": "mlp-2d", "exists": True, "free_name": "mlp-2d-2", "files": seen["files"], "bytes": 2_400_000, "card": None,
                    "structure": opened()["structure"], "notes": []} if seen["exists"] else {
                    "name": "tiny", "exists": False, "free_name": "tiny", "files": seen["files"], "bytes": 2_400_000, **opened(seen["count"])}
            return route.fulfill(json=info)
        seen["saved"].append(request.post_data_json)
        refused, seen["fail_save"] = seen["fail_save"], ""
        if refused:
            return route.fulfill(status=422, json={"error": refused})
        route.fulfill(json={"name": "mlp-2d"})

    seen["fail_save"] = ""
    page.route("**/api/imports**", handle)
    folder = Path(tempfile.mkdtemp()) / "autoencoder"
    (folder / "runs").mkdir(parents=True)
    for name in ("model.toml", "weights.safetensors", "notes.txt", "runs/old.pt"):
        (folder / name).write_text("x")
    file = {"name": "my net #2.pt", "mimeType": "application/octet-stream", "buffer": b"x" * 100_000}
    page.goto(BASE)
    expect(page.locator("svg.net")).to_be_visible()
    button = page.get_by_role("button", name="Import a model")
    dialog = page.get_by_role("dialog", name="Import a model")
    inputs = dialog.locator("input[type=file]")
    # With the keyboard: the dialog opens on choosing a file, and Escape leaves it.
    button.focus()
    page.keyboard.press("Enter")
    expect(dialog.get_by_role("button", name="Choose a file")).to_be_focused()
    both(page, "import-choose")
    page.keyboard.press("Escape")
    expect(dialog).to_have_count(0)
    expect(button).to_be_focused()
    assert not seen["deleted"], "there was nothing to delete"
    button.click()
    # What cannot be imported is not sent.
    inputs.first.set_input_files({"name": "notes.txt", "mimeType": "text/plain", "buffer": b"x"})
    expect(dialog.get_by_role("alert")).to_contain_text("cannot be imported")
    dialog.locator(".drop").evaluate("""el => { const data = new DataTransfer(); for (const n of ['a.pt', 'b.pth']) data.items.add(new File(['x'], n))
        el.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: data })) }""")
    expect(dialog.get_by_role("alert")).to_contain_text("A model has one file of weights, and there are 2")
    assert not seen["files"]
    # Sending can be cancelled.
    seen["hold"] = True
    inputs.first.set_input_files(file)
    expect(dialog.get_by_role("progressbar")).to_be_visible()
    both(page, "import-sending")
    dialog.get_by_role("button", name="Cancel").click()
    expect(dialog.get_by_role("button", name="Choose a file")).to_be_focused()
    page.wait_for_timeout(100)
    assert seen["deleted"] == 1 and seen["files"] == ["my net #2.pt"], seen
    for r in held:
        r.abort()
    # What the backend refuses is said, and the import is deleted.
    seen.update(hold=False, files=[], fail="The file holds a whole model, not only its weights.")
    inputs.first.set_input_files(file)
    expect(dialog.get_by_role("alert")).to_contain_text("holds a whole model")
    page.wait_for_timeout(100)
    assert seen["deleted"] == 2, seen
    # Of a folder, only the card and the weights are sent.
    seen.update(files=[], fail="")
    inputs.nth(1).set_input_files(folder)
    expect(dialog.get_by_label("Name", exact=True)).to_be_focused()
    assert sorted(seen["files"]) == ["model.toml", "weights.safetensors"], seen["files"]
    expect(dialog).to_contain_text("2 layers and 23 weights.")
    expect(dialog).to_contain_text("ReLU is assumed.")
    expect(dialog.locator(".card-layers tbody tr")).to_have_count(2)
    expect(dialog.locator(".source").first).to_have_text("Assumed")
    both(page, "import-review")
    dialog.get_by_label("Type of net.1").select_option("other")
    expect(dialog.locator(".source").nth(1)).to_have_text("Set by you")
    dialog.get_by_role("button", name="Everything is right").click()
    expect(dialog.get_by_text("Nothing is left as assumed.")).to_be_focused()
    expect(dialog.locator(".source").first).to_have_text("Set by you")
    dialog.get_by_label("Activation of net.0").fill("tanh")
    dialog.get_by_label("Activation of net.0").press("Enter")  # It does not save.
    dialog.get_by_label("Task").select_option("regression")
    dialog.get_by_label("Name of input 2").fill("height")
    dialog.get_by_label("Description").fill("Guesses a price.")
    assert not seen["saved"]
    seen["fail_save"] = "That name cannot be a file."
    dialog.get_by_role("button", name="Save the model").click()
    expect(dialog.get_by_role("alert")).to_have_text("That name cannot be a file.")
    dialog.get_by_role("button", name="Save the model").click()
    expect(dialog).to_have_count(0)
    card = seen["saved"][-1]["card"]
    assert seen["saved"][-1]["name"] == "tiny" and card["task"] == "regression" and card["description"] == "Guesses a price." and card["inputs"] == ["a", "height", "c", "d"], card
    assert [(x["type"], x.get("activation"), x["source"]) for x in card["network"]["layers"]] == [("linear", "tanh", "user"), ("other", None, "user")], card
    assert seen["deleted"] == 2, "a saved import is not deleted"
    expect(page.locator(".top .model select")).to_be_focused()
    # A large network shows what is assumed, and the rest folded. Dropped, and in Catalan.
    seen.update(count=200, files=[])
    page.locator(".language").select_option("ca")
    page.get_by_role("button", name="Importa un model").click()
    dialog = page.get_by_role("dialog", name="Importa un model")
    both(page, "import-choose-ca")
    dialog.locator(".drop").evaluate("""el => { const data = new DataTransfer(); data.items.add(new File(['x'], 'big.safetensors'))
        el.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: data })) }""")
    expect(dialog.locator(".card-layers tbody tr")).to_have_count(40)
    expect(dialog.get_by_text("Les altres 160 capes")).to_be_visible()
    both(page, "import-large-ca")
    dialog.get_by_text("Les altres 160 capes").click()
    expect(dialog.locator(".card-layers tbody tr")).to_have_count(90)
    dialog.get_by_role("button", name="Mostra'n 50 més de 110").click()
    expect(dialog.locator(".card-layers tbody tr")).to_have_count(140)
    dialog.locator(".card-layers").first.scroll_into_view_if_needed()
    fits(page, "large")
    dialog.get_by_role("button", name="Cancel·la").click()
    expect(dialog).to_have_count(0)
    page.wait_for_timeout(100)
    assert seen["deleted"] == 3, seen
    # A 2D MLP has no card, and its name is taken.
    seen.update(exists=True, files=[])
    page.get_by_role("button", name="Importa un model").click()
    dialog.locator("input[type=file]").first.set_input_files(file)
    expect(dialog.get_by_label("Nom", exact=True)).to_have_value("mlp-2d-2")
    expect(dialog).to_contain_text("Ja hi ha un model que es diu «mlp-2d»")
    expect(dialog.locator(".card-layers")).to_have_count(0)
    both(page, "import-mlp-ca")
    page.keyboard.press("Escape")
    page.wait_for_timeout(100)
    assert seen["deleted"] == 4, seen
    shutil.rmtree(folder.parent)


def unmeasured(page, expect):
    """A model that is not measured: its card, saving without evaluating, and rounds with an LLM."""
    real = json.load(urlopen(BASE + "/api/models/mlp-2d"))
    original = {**real["versions"][0], "evaluation": {}}
    info = {**real, "name": ODD, "sha256": "b" * 64, "view": {}, "metrics": [], "versions": [original], "origin": None, "weight_tokens": 100,
            "can": {"run": False, "measure": False, "inspect": False, "examples": False, "halves": False}, **opened()}
    asked = {"evaluate": [], "preview": [], "versions": [], "card": []}
    change = {"param": "net.1.bias", "index": [0], "before": 0, "after": 1, "author": "llm", "proposed": None, "reason": "r"}
    made_up_llm(page, expect, change)

    def handle(route):
        request = route.request
        url = urlparse(request.url)
        path = unquote(url.path).split(f"/api/models/{ODD}")[1]
        if not path:
            return route.fulfill(json=info)
        if path == "/run":
            return route.fulfill(json=None)
        if path == "/card":
            asked["card"].append(request.post_data_json["card"])
            info.update(card=asked["card"][-1], notes=info["notes"][1:])
            return route.fulfill(json=info)
        if path == "/preview":
            asked["preview"].append(request.post_data_json)
            return route.fulfill(json={"id": "p", "local": False, "url": "https://api.anthropic.com/v1/messages", "request": {"messages": []}})
        if path == "/evaluate":
            asked["evaluate"].append(request.post_data_json)
            return route.fulfill(json={"id": "e", "status": "done", "progress": 1, "error": None,
                                       "result": {"evaluation": f"{len(asked['evaluate']):032x}", "val": None}})
        if path == "/versions":
            asked["versions"].append(request.post_data_json)
            v = {**original, "id": f"v{len(info['versions'])}", "name": request.post_data_json["name"] or f"Version {len(info['versions'])}",
                 "parent": "original", "changes": [change]}
            info["versions"] = [*info["versions"], v]
            return route.fulfill(json=v)
        if path == "/diff":
            return route.fulfill(json={"params": {}})
        shape = next(p["shape"] for x in info["structure"]["layers"] for p in x["params"] if p["name"] == path.split("/")[4])
        t = torch.full(shape, 0.1)
        if path.endswith("/map"):
            return route.fulfill(json=summarise(t, 32, 32))
        t = t.reshape(len(t), -1)
        route.fulfill(json={"shape": list(t.shape), "row": 0, "col": 0, "window": 32, "max": 0.1, "values": t.tolist()})

    page.route(lambda u: u.endswith("/api/models"), lambda r: r.fulfill(json=["mlp-2d", ODD]))
    page.route(lambda u: f"/api/models/{ODD}" in unquote(u), handle)
    page.goto(BASE)
    expect(page.locator("svg.net")).to_be_visible()
    expect(page.get_by_role("button", name="Card")).to_have_count(0)  # The 2D MLP has none.
    page.locator(".model select").select_option(ODD)
    evaluation = page.locator(".evaluation")
    expect(evaluation.get_by_text("Not measured", exact=True)).to_be_visible()
    expect(evaluation.locator("table")).to_have_count(0)
    expect(page.locator(".vscore")).to_have_count(0)
    expect(page.locator(".card-bar")).to_contain_text("Some of what is shown of this network is assumed.")
    both(page, "unmeasured-structure")
    # The card, from the keyboard. A confirmed one leaves no note about what is assumed.
    page.get_by_role("button", name="Review it").focus()
    page.keyboard.press("Enter")
    dialog = page.get_by_role("dialog", name=f"Card of {ODD}")
    expect(dialog.get_by_role("button", name="Save the card")).to_be_disabled()
    both(page, "card")
    dialog.get_by_role("button", name="Everything is right").click()
    dialog.get_by_role("button", name="Save the card").click()
    expect(dialog).to_have_count(0)
    assert asked["card"][0]["network"]["layers"][0]["source"] == "user", asked["card"]
    expect(page.locator(".card-bar p")).to_have_count(0)
    # A round with an LLM: nothing to automate, and it says what goes and that its effect is not measured.
    page.get_by_role("tab", name="Proposal").click()
    ask = page.locator(".ask-slot")
    expect(ask.get_by_role("button", name="Automatic")).to_have_count(0)
    expect(ask.get_by_text("Criteria")).to_have_count(0)
    ask.get_by_label("Goal for the LLM").fill("Halve it")
    ask.get_by_role("button", name="Review the request").click()
    expect(ask.locator(".preview")).to_contain_text("The network is not run, so no effect of any change is measured or sent.")
    ask.get_by_role("button", name="Send to api.anthropic.com").click()
    rounds = page.locator(".rounds tbody tr")
    expect(rounds).to_have_count(1)
    expect(page.get_by_role("heading", name="Rounds", exact=True)).to_be_visible()
    assert asked["preview"][0]["auto"] is None and asked["preview"][0]["evaluation"] is None and len(asked["evaluate"]) == 1, asked
    bar = page.locator("footer.bar")
    expect(bar).to_contain_text("Nothing has been measured.")
    expect(bar.get_by_role("button", name=re.compile("Evaluate"))).to_have_count(0)
    expect(evaluation.locator("h2")).to_have_text("Evaluation of the patch")
    expect(evaluation.locator(".warn")).to_have_count(0)
    both(page, "unmeasured-proposal")
    # The next one carries the current patch and the earlier round.
    expect(ask).to_contain_text("The LLM will get the current patch, whose effect is not measured.")
    ask.get_by_role("button", name="Review another round").click()
    expect(ask.locator(".preview")).to_contain_text("the current patch")
    body = asked["preview"][1]
    assert body["evaluation"] == f"{2:032x}" and body["history"] == [f"{1:032x}"] or body["history"] == [body["evaluation"]], body
    ask.get_by_role("button", name="Don't send it").click()
    # Restoring a round.
    page.get_by_role("button", name=re.compile("^Remove .* from the patch$")).click()
    page.get_by_role("button", name="Restore round 1").click()
    expect(bar).to_contain_text("Round restored.")
    expect(bar).not_to_contain_text("Evaluate it again")
    # Ctrl + Enter does nothing; Ctrl + S saves.
    before = len(asked["evaluate"])
    page.get_by_role("tab", name="Proposal").focus()
    page.keyboard.press("Control+Enter")
    page.wait_for_timeout(100)
    assert len(asked["evaluate"]) == before and not asked["versions"], asked
    page.keyboard.press("Control+s")
    expect(bar).to_contain_text("Version 1 saved. Nothing has been measured.")
    assert asked["versions"][0]["evaluation"] == f"{before + 1:032x}", asked
    expect(page.locator(".vscore")).to_have_count(0)
    both(page, "unmeasured-saved")
    page.locator(".language").select_option("ca")
    expect(evaluation.get_by_text("Sense mesurar", exact=True)).to_be_visible()
    page.get_by_role("tab", name="Estructura").click()
    page.get_by_role("button", name="Fitxa").click()
    both(page, "card-ca")
    page.keyboard.press("Escape")
    page.get_by_role("tab", name="Proposta").click()
    fits(page, "proposal-ca")
    both(page, "unmeasured-proposal-ca")


def made_up_llm(page, expect, change):
    """An LLM whose every reply proposes `change`. Returns how to ask it for one."""
    proposal = {"provider": "Claude", "model": "m", "url": "https://api.anthropic.com/v1/messages", "goal": "Try", "summary": "s",
                "sent": "data", "created": "2026-12-26T00:00:00", "mode": "weights", "base": "original"}
    provider = {"id": "claude", "label": "Claude", "local": False, "host": "api.anthropic.com", "error": None,
                "models": [{"id": "m", "name": "M", "price": None, "max_tokens": None, "context": None, "efforts": []}]}
    asked = []

    def send(route):
        asked.append(1)
        route.fulfill(json={"id": "j", "status": "done", "progress": 1, "error": None,
                            "result": {**proposal, "id": f"{len(asked):032x}", "changes": [change], "ops": []}})

    page.route("**/api/llm", lambda r: r.fulfill(json=[provider]))
    page.route("**/preview", lambda r: r.fulfill(json={"id": "p", "local": False, "url": proposal["url"], "request": {"messages": []}}))
    page.route("**/api/previews/p/send", send)


def without_examples(page, expect):
    """A model whose results are only metrics, such as an autoencoder, served to the browser from the answers of the example."""
    width = page.viewport_size["width"]
    real = json.load(urlopen(BASE + "/api/models/mlp-2d"))
    error = {"id": "error", "label": "Reconstruction error", "unit": "", "better": "min", "min": 0, "max": 100, "integer": False, "example": 0.01}
    kept = {"id": "kept", "label": "Variance kept", "unit": "%", "better": "max", "min": 0, "max": 100, "integer": False, "example": 90}
    result = lambda split, e, k: {"split": split, "metrics": {"error": e, "kept": k}, "views": [{"kind": "of the future"}]}
    original = {**real["versions"][0], "evaluation": {"val": result("val", 0.0421, 71.2), "test": result("test", 0.0457, 69.8)}}
    info = {**real, "name": "autoencoder", "sha256": "a" * 64, "view": {}, "metrics": [error, kept], "versions": [original],
            "can": {**real["can"], "inspect": False, "examples": False, "halves": False}}
    change = {"param": "capa3.bias", "index": [0], "before": 0, "after": 1, "author": "llm", "proposed": 1, "reason": "r"}
    made_up_llm(page, expect, change)
    page.route(lambda u: u.endswith("/api/models"), lambda r: r.fulfill(json=["mlp-2d", "autoencoder"]))

    def handle(route):
        path = urlparse(route.request.url).path.split("/api/models/autoencoder")[1]
        if not path:
            return route.fulfill(json=info)
        if path == "/run":
            return route.fulfill(json=None)
        if path == "/preview":
            return route.fallback()
        if path == "/evaluate":
            return route.fulfill(json={"id": "e", "status": "done", "progress": 1, "error": None,
                                       "result": {"evaluation": "e" * 32, "val": result("val", 0.0398, 70.5)}})
        if path == "/versions":
            v = {**original, "id": f"v{len(info['versions'])}", "name": route.request.post_data_json["name"], "parent": "original",
                 "changes": [change], "evaluation": {"val": result("val", 0.0398, 70.5), "test": result("test", 0.0466, 69.8)}}
            info["versions"] = [*info["versions"], v]
            return route.fulfill(json=v)
        route.continue_(url=route.request.url.replace("/autoencoder/", "/mlp-2d/"))

    page.route("**/api/models/autoencoder**", handle)
    page.goto(BASE)
    expect(page.locator("svg.net")).to_be_visible()
    page.locator(".model select").select_option("autoencoder")
    expect(page.locator(".model select")).to_have_value("autoencoder")  # Loaded.
    bar, panel = page.locator("footer.bar"), page.locator(".evaluation")

    def side():
        if page.locator(".side-toggle").is_visible():
            page.locator(".side-toggle").click()

    def fits(name):
        page.wait_for_timeout(350)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"{name}: the page scrolls sideways"
        page.screenshot(path=str(SHOTS / f"{name}-{width}.png"), full_page=True)

    for language in ("en", "ca"):
        page.locator(".top .language").select_option(language)
        say = lambda en, ca: en if language == "en" else ca
        number = lambda x: x if language == "en" else x.replace(".", ",")
        rows = panel.locator(".summary.metrics tbody tr")
        side()
        page.locator(".versions button").last.click()  # The original.
        expect(page.locator(".versions button").last.locator(".vscore")).to_have_text(number("0.0421"))
        expect(page.locator(".versions + p")).to_have_text("Reconstruction error")
        side()
        expect(panel.locator("thead th")).to_have_text([say("Metric", "Mètrica"), say("Now", "Ara")])
        expect(rows).to_have_text([say("Validation", "Validació"), re.compile(f"Reconstruction error.*{number('0.0421')}"), re.compile(number("71.2")),
                                   say("Test", "Prova"), re.compile(number("0.0457")), re.compile(number("69.8"))])
        expect(panel.locator(".effects, .plot")).to_have_count(0)

        page.get_by_role("tab", name=say("Proposal", "Proposta")).click()
        page.locator("#goal").fill("Try")
        page.get_by_role("button", name=say("Review the request", "Revisa la petició")).click()
        expect(page.locator(".preview > p").first).to_have_text(say(
            "The version's weights, the validation figures listed and your goal. The test set is not included.",
            "Els pesos de la versió, les xifres de validació de la llista i el teu objectiu. La prova no hi és."))
        page.get_by_role("button", name=say("Send to api.anthropic.com", "Envia a api.anthropic.com")).click()
        bar.get_by_role("button", name=re.compile(say("^Evaluate 1 change", "^Avalua 1 canvi"))).click()
        expect(bar).to_contain_text(say("Patch evaluated. Reconstruction error: 0.0398.", "Millora avaluada. Reconstruction error: 0,0398."))
        expect(panel.locator("thead th")).to_have_text([say("Metric", "Mètrica"), "Original", say("Now", "Ara"), "Dif."])
        expect(rows.nth(1).locator("td")).to_have_text([number("0.0421"), number("0.0398"), re.compile(number("−0.0023") + say("better", "millor"))])
        expect(rows.nth(1).locator("td").last).to_have_class("num good")
        expect(rows.nth(2).locator("td").last).to_have_class("num bad")
        expect(rows.nth(2).locator("td").last).to_contain_text(say("worse", "pitjor"))
        expect(rows.nth(4).locator("td")).to_have_text([number("0.0457"), say("on saving", "en desar")])
        rounds = page.locator(".changes.rounds")
        expect(rounds.locator("thead th")).to_have_text([say("Round", "Ronda"), "Reconstruction error", say("Changes", "Canvis"), say("Actions", "Accions")])
        expect(rounds.locator("tbody td").first).to_have_text(number("0.0398"))
        fits(f"metrics-round-{language}")

        name = say("Smaller", "Menor")
        bar.get_by_label(say("Version name", "Nom de la versió")).fill(name)
        bar.get_by_role("button", name=re.compile(say("^Save the version", "^Desa la versió"))).click()
        expect(bar).to_contain_text(say(f"{name} saved. Reconstruction error: 0.0398 on validation and 0.0466 on test.",
                                        f"{name} desada. Reconstruction error: 0,0398 a validació i 0,0466 a la prova."))
        expect(page.locator(".versions [aria-current] .vscore")).to_have_text(number("0.0398 (−0.0023)"))
        expect(rows.nth(4).locator("td")).to_have_text([number("0.0457"), number("0.0466"), re.compile(say("worse", "pitjor"))])
        fits(f"metrics-saved-{language}")


def old_drafts(page, expect):
    """Rounds stored by 0.3.0, which counted hits as `correct` out of `total`, show as before."""
    width = page.viewport_size["width"]
    sha = json.load(urlopen(BASE + "/api/models/mlp-2d"))["sha256"]
    change = {"param": "capa3.bias", "index": [0], "before": 0, "after": 1, "author": "llm", "proposed": 1, "reason": "r", "on": True}
    pid = "c" * 32
    log = {"id": pid, "provider": "Claude", "model": "m", "url": "https://api.anthropic.com/v1/messages", "goal": "Try", "summary": "s",
           "sent": "data", "created": "2026-12-26T00:00:00"}
    round_ = lambda after, more: {"sig": f"capa3.bias[0]={after}", "chain": [pid], "changes": [{**change, "after": after}], "ops": [], "auto": False, **more}
    halves = {"explore": {"correct": 91, "total": 100}, "confirm": {"correct": 87, "total": 100}}
    rounds = [round_(1, {"correct": 178, "total": 200, "fixed": 3, "broken": 1, "parts": halves}),
              round_(2, {"correct": 175, "total": 200, "fixed": 0, "broken": 0})]
    drafts = {"original": {"changes": [], "ops": [], "chain": [], "library": {pid: log}, "rounds": rounds}}
    page.goto(BASE)
    page.evaluate("([k, v]) => localStorage.setItem(k, v)", [f"weightspace-drafts-{sha}", json.dumps(drafts)])
    # The second time, what is read is what the first one has written again.
    for _ in range(2):
        page.goto(BASE)
        expect(page.locator("svg.net")).to_be_visible()
        page.locator(".model select").select_option("mlp-2d")
        expect(page.locator(".model select")).to_have_value("mlp-2d")  # Loaded.
        page.get_by_role("tab", name="Proposal").click()
        table = page.locator(".changes.rounds")
        expect(table.locator("thead th")).to_have_text(["Round", "Correct", "Fixed", "Broken", "Changes", "Actions"])
        cells = lambda i: table.locator("tbody tr").nth(i).locator("td")
        expect(cells(0)).to_have_text(["178/200Most correctExploration 91/100 · Confirmation 87/100", "+3", "−1", "1", "Restore"])
        expect(cells(1)).to_have_text(["175/200", "0", "0", "1", "Restore"])
        expect(page.get_by_text("With 100 points in each half")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "old drafts: the page scrolls sideways"
    page.screenshot(path=str(SHOTS / f"old-drafts-{width}.png"), full_page=True)


def origin(page, expect):
    """A model made from an architecture proposal says where it comes from, and nothing left of those proposals gets in the way."""
    width = page.viewport_size["width"]
    sha = json.load(urlopen(BASE + "/api/models/proposed"))["sha256"]
    page.goto(BASE)
    page.evaluate("""sha => {
        localStorage.setItem('weightspace-arch-settings', '{not json')
        localStorage.setItem(`weightspace-arch-${sha}`, JSON.stringify({ original: { proposal: { layers: [] }, chain: ['x'], rounds: [{}] } }))
        localStorage.setItem('weightspace-llm', JSON.stringify({ mode: 'architecture' }))
    }""", sha)
    page.goto(BASE)
    page.locator(".model select").select_option("proposed")
    expect(page.locator(".model select")).to_have_value("proposed")  # Loaded.
    page.get_by_role("tab", name="Proposal").click()
    panel = page.locator(".history").filter(has_text="Where proposed comes from")
    expect(panel).to_contain_text("Improved architecture from mlp-2d, version Original. Result on validation: tie.")
    expect(panel.locator("tbody tr")).to_have_count(2)
    expect(panel.locator("tbody tr").first).to_contain_text("2-8-6-1")
    expect(panel.locator("tbody tr").first).to_contain_text("184–188 of 200")
    expect(panel).to_contain_text("5 seeds, up to 3000 steps, stopping after 500 steps")
    expect(panel.locator(".provenance summary").first).to_have_text("Proposal by haiku, via Claude")
    expect(page.locator(".ask .segmented button")).to_have_text(["Round by round", "Automatic"])
    expect(page.get_by_role("button", name="Architecture")).to_have_count(0)
    expect(page.get_by_label("Goal for the LLM")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "origin: the page scrolls sideways"
    page.screenshot(path=str(SHOTS / f"proposal-{width}.png"), full_page=True)
    panel.scroll_into_view_if_needed()
    panel.screenshot(path=str(SHOTS / f"origin-{width}.png"))


def focus_while_loading(page, expect):
    held = []
    page.route("**/params/*/map", lambda r: held.append(r))
    start(page, expect, "wide")
    name, card = page.locator(".crumbs [aria-current]"), page.locator(".block-main[data-id=capa2]")
    cell = page.locator("[data-cell='capa2.weight:0,0']")

    def answer(how):
        while len(held) < 2:
            page.wait_for_timeout(50)
        for r in held:
            r.continue_() if how == "continue" else r.abort()
        held.clear()

    open_block(page, "capa2")
    expect(name).to_have_text("Layer 2")
    expect(name).to_be_focused()
    page.keyboard.press("Escape")  # Works while loading.
    expect(card).to_be_focused()
    answer("continue")  # What the level left behind asked for.
    page.wait_for_timeout(200)
    expect(card).to_be_focused()
    page.keyboard.press("Enter")
    expect(name).to_be_focused()
    answer("continue")
    expect(cell).to_be_focused()
    page.keyboard.press("Escape")
    # Focus that has moved elsewhere is not taken back.
    page.keyboard.press("Enter")
    expect(name).to_be_focused()
    tab = page.get_by_role("tab", name="Structure")
    tab.focus()
    answer("continue")
    expect(cell).to_be_visible()
    page.wait_for_timeout(200)
    expect(tab).to_be_focused()
    page.locator(".crumbs").get_by_role("button", name="Model").click()
    expect(card).to_be_focused()
    # A request that fails leaves the focus where it was.
    page.keyboard.press("Enter")
    expect(name).to_be_focused()
    answer("abort")
    expect(page.locator(".blocks .error").first).to_be_visible()
    expect(name).to_be_focused()
    page.keyboard.press("Escape")
    expect(card).to_be_focused()


SINGLE = r"(?<![\d.,])(\d[\d.,]*)–\1(?![\d.,]*\d)"


def no_single_ranges(page):
    text = page.evaluate("""() => [document.body.innerText,
        ...[...document.querySelectorAll('[aria-label], [title], title')].map(e => `${e.getAttribute('aria-label')} ${e.getAttribute('title')} ${e.tagName === 'title' ? e.textContent : ''}`)].join('\\n')""")
    found = re.search(SINGLE, text)
    assert not found, text[max(0, found.start() - 40):found.end() + 20]


def ranges(page, expect):
    start(page, expect, "wide")
    name = page.locator(".crumbs [aria-current]")
    open_block(page, "capa4")  # 256 → 1.
    cell = page.locator("[data-cell='capa4.weight:0,0']")
    expect(cell).to_be_focused()
    expect(cell).to_have_attribute("aria-label", re.compile(r"^Row 1, columns 1–8: "))
    no_single_ranges(page)
    page.keyboard.press("Enter")
    expect(name).to_have_text("Row 1, columns 1–8")
    expect(page.locator(".window [role=status]")).to_have_text("Row 1, columns 1–8 of 1 × 256")
    expect(page.locator("svg.net .node")).to_have_count(9)
    no_single_ranges(page)
    page.get_by_role("tab", name="Matrix").click()
    expect(page.locator(".window span").first).to_have_text("Row 1 of 1, columns 1–32 of 256")
    expect(page.locator(".matrix table")).to_have_count(2)
    no_single_ranges(page)
    page.get_by_role("tab", name="Structure").click()
    page.locator(".top .language").select_option("ca")
    expect(name).to_have_text("Fila 1, columnes 1–8")
    page.locator(".crumbs").get_by_role("button", name="Model").click()
    open_block(page, "capa1")  # 2 → 256.
    expect(page.locator("[data-cell='capa1.weight:0,0']")).to_have_attribute("aria-label", re.compile(r"^Files 1–8, columna 1: "))
    page.keyboard.press("Enter")
    expect(name).to_have_text("Files 1–8, columna 1")
    no_single_ranges(page)
    page.locator(".top .language").select_option("en")
    expect(name).to_have_text("Rows 1–8, column 1")


# The colours as the browser paints them, and their contrast.
CONTRAST = """([background, ink]) => {
  const c = document.createElement('canvas').getContext('2d', { willReadFrequently: true })
  const lum = colour => {
    c.fillStyle = colour; c.fillRect(0, 0, 1, 1)
    const [r, g, b] = [...c.getImageData(0, 0, 1, 1).data].map(v => v / 255).map(v => v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b
  }
  const [a, b] = [lum(background), lum(ink)].sort((x, y) => y - x)
  return (a + 0.05) / (b + 0.05)
}"""


def contrast(page, expect):
    cap = int(re.search(r"const STRONGEST = (\d+)", (ROOT / "frontend/src/Heatmap.tsx").read_text()).group(1))
    start(page, expect, "wide")
    open_block(page, "capa2")
    expect(page.locator(".cells [role=gridcell]")).to_have_count(32 * 32 + 32)
    seen = page.evaluate(f"""() => {{ const ratio = {CONTRAST}
        return [...document.querySelectorAll('.cells button')].filter(b => b.textContent === '−')
            .map(b => ratio([getComputedStyle(b).backgroundColor, getComputedStyle(b).color])) }}""")
    assert seen and min(seen) >= 4.5, min(seen)
    whole = page.evaluate(f"""cap => {{ const ratio = {CONTRAST}
        const probe = document.querySelector('.blocks').appendChild(document.createElement('i'))
        probe.style.color = 'var(--ink)'
        const out = []
        for (const colour of ['--c0', '--c1']) for (let p = 0; p <= cap; p++) {{
            probe.style.background = `color-mix(in oklab, var(${{colour}}) ${{p}}%, var(--surface))`
            out.push(ratio([getComputedStyle(probe).backgroundColor, getComputedStyle(probe).color]))
        }}
        probe.remove()
        return out }}""", cap)
    assert min(whole) >= 4.5 and max(whole) > 15, (min(whole), max(whole))
    print(f"Lowest contrast of the dark ink up to {cap}%: {min(whole):.2f}")


def unknown_flow(page, expect):
    def unknown(route):
        answer = route.fetch()
        info = answer.json()
        assert info["structure"]["flow"] == "series"
        info["structure"]["flow"] = "unknown"
        route.fulfill(response=answer, json=info)

    page.route("**/api/models/wide", unknown)
    start(page, expect, "wide")
    expect(page.locator(".block-main")).to_have_count(4)
    expect(page.locator(".flow-arrow")).to_have_count(0)
    expect(page.get_by_text("The names do not say how these parts are connected.")).to_be_visible()


def sidebar_reveals(page, expect):
    start(page, expect, "transformer")
    tree = page.locator(".side nav").first
    group = lambda label: tree.locator("button[aria-expanded]").filter(has_text=re.compile(rf"^{label}"))
    marked = tree.locator("[aria-current]")
    expect(tree.locator("button[aria-expanded=true]")).to_have_count(0)
    repeat = page.locator(".block[data-kind=repeat] .block-main")
    repeat.click()
    expect(marked).to_have_text(re.compile("^layers 0 – layers 11"))
    repeat.dblclick()
    open_block(page, "layers.4")
    expect(group("layers 0 –")).to_have_attribute("aria-expanded", "true")
    expect(marked).to_have_count(1)
    open_block(page, "layers.4.mlp")
    expect(group("layers 4")).to_have_attribute("aria-expanded", "true")
    open_block(page, "layers.4.mlp.down")
    expect(group("mlp")).to_have_attribute("aria-expanded", "true")
    expect(marked).to_have_count(1)
    expect(marked).to_contain_text("down")


def blocks_by_hand(page, expect):
    """An operation by hand on a large model: add, undo, evaluate, save, open again."""
    width = page.viewport_size["width"]
    bar = page.locator("footer.bar")

    def shot(name):
        page.wait_for_timeout(350)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"{name}: the page scrolls sideways"
        page.screenshot(path=str(SHOTS / f"{name}-{width}.png"), full_page=True)

    def form(where):
        box = page.locator(f"{where} details.by-hand")
        if box.get_attribute("open") is None:
            box.locator("summary").click()
        return box

    def one_neuron(box, n):
        box.get_by_label("Applies to").select_option("one")
        box.get_by_label("Neuron", exact=True).fill(n)

    start(page, expect, "wide")
    card = page.locator(".block").nth(1)
    card.locator(".block-main").click()
    box = form(".facts")
    box.get_by_label("Value").fill("0.5")
    expect(box).to_contain_text("Touches 65,792 weights.")
    shot("by-hand-form")
    box.get_by_role("button", name="Add to the patch").click()
    expect(bar).to_contain_text("Added to the patch.")
    expect(card.locator(".badge")).to_contain_text(re.compile(r"^65[0-9]{3} weights changed"))
    bar.get_by_role("button", name="Undo").click()
    expect(page.locator(".block .badge")).to_have_count(0)

    one_neuron(box, "7")
    box.get_by_label("Change", exact=True).select_option("set")
    expect(box).to_contain_text("Touches 257 weights.")
    box.get_by_role("button", name="Add to the patch").click()
    changed = re.compile(r"^25[67] weights changed")  # A bias may already be zero.
    expect(card.locator(".badge")).to_contain_text(changed)

    page.get_by_role("tab", name="Proposal").click()
    rows = page.locator(".changes tr[data-op]")
    expect(rows).to_have_count(2)
    expect(rows.first).to_contain_text("Layer 2, neuron 7: = 0")
    expect(rows.first).to_contain_text("capa2.weight[6, :] = 0")
    expect(rows.first).to_contain_text("256 weights")
    expect(rows.nth(1)).to_contain_text("Layer 2, neuron 7, bias: = 0")
    shot("by-hand-proposal")
    page.locator(".top .language").select_option("ca")
    expect(rows.first).to_contain_text("Capa 2, neurona 7: = 0")
    shot("by-hand-catalan")
    page.locator(".top .language").select_option("en")

    bar.get_by_role("button", name=re.compile("^Evaluate 2 changes")).click()
    expect(bar).to_contain_text("Patch evaluated:")
    bar.get_by_label("Version name").fill(f"Blocks {width}")
    bar.get_by_role("button", name=re.compile("^Save the version")).click()
    expect(bar).to_contain_text(f"Blocks {width} saved.")

    # Opened again from scratch, the version has the same changes.
    start(page, expect, "wide")
    toggle = page.locator(".side-toggle")
    if toggle.is_visible():
        toggle.click()
    page.locator(".versions button").filter(has_text=f"Blocks {width}").click()
    if toggle.is_visible():
        toggle.click()
    expect(page.locator(".block").nth(1).locator(".badge")).to_contain_text(changed)
    shot("by-hand-saved")
    page.get_by_role("tab", name="Proposal").click()
    expect(page.locator(".history")).to_contain_text("Layer 2, neuron 7: = 0 (by hand)")

    # On a zone of a map, and removing it from the patch.
    page.get_by_role("tab", name="Structure").click()
    open_block(page, "capa3")
    expect(page.locator("[data-cell='capa3.weight:0,0']")).to_be_focused()
    page.keyboard.press("Enter")
    box = form(".blocks")
    box.get_by_label("Change", exact=True).select_option("add")
    box.get_by_label("Value").fill("1")
    expect(box).to_contain_text("Touches 64 weights.")
    box.get_by_role("button", name="Add to the patch").click()
    expect(page.locator("svg.net line.mod")).to_have_count(64)
    shot("by-hand-zone")
    page.get_by_role("tab", name="Proposal").click()
    page.get_by_role("button", name=re.compile("^Remove .* from the patch")).click()
    expect(rows).to_have_count(0)

    # The matrix of a small layer shows what an operation makes of each value.
    start_small = page.locator(".model select")
    start_small.select_option("mlp-2d")
    expect(page.locator(".model select")).to_have_value("mlp-2d")  # Loaded.
    expect(page.locator("svg.net")).to_be_visible()  # Loading a model goes back to the structure.
    page.get_by_role("tab", name="Matrix").click()
    cell = page.locator(".matrix table").first.locator("tbody tr").first.locator("td").first
    box = form("#panel")
    box.get_by_label("Change", exact=True).select_option("set")
    box.get_by_role("button", name="Add to the patch").click()
    expect(cell).to_have_attribute("data-state", "on")
    expect(cell).to_contain_text("0.000")
    shot("by-hand-matrix")


def query_and_try(page, expect):
    """A round with queries and trials, and an automatic one. Every answer of the LLM API is made up here."""
    width = page.viewport_size["width"]
    budget = {"queries": 20, "trials": 5, "threshold": 50000}
    steps = [{"n": 1, "tool": "stats", "args": '{"target": "capa1.weight"}', "result": "mean 0.1", "reply": "{}",
              "left": {"queries": 19, "trials": 5}},
             {"n": 2, "tool": "try", "args": '{"statements": ["capa3.bias[0] = 1"]}', "result": "Weights changed: 1", "reply": "{}",
              "left": {"queries": 19, "trials": 4}}]
    halves = {p: {"metrics": {}, "examples": {"ok": n, "total": 100}} for p, n in (("explore", 91), ("confirm", 87))}
    proposal = {"id": "a" * 32, "provider": "Claude", "model": "m", "url": "https://api.anthropic.com/v1/messages", "goal": "Try",
                "summary": "s", "sent": "data", "created": "2026-12-26T00:00:00", "mode": "weights", "base": "original",
                "tools": budget, "steps": steps}
    change = {"param": "capa3.bias", "index": [0], "before": 0, "after": 1, "author": "llm", "proposed": 1, "reason": "r"}

    def shot(name):
        page.wait_for_timeout(350)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"{name}: the page scrolls sideways"
        page.screenshot(path=str(SHOTS / f"{name}-{width}.png"), full_page=True)

    def post(path, body):
        return json.load(urlopen(Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})))

    job = post("/api/models/mlp-2d/evaluate", {"base": "original", "changes": [{k: change[k] for k in ("param", "index", "after", "author")}]})
    while job["status"] == "running":
        page.wait_for_timeout(100)
        job = json.load(urlopen(f"{BASE}/api/jobs/{job['id']}"))
    metric = json.load(urlopen(BASE + "/api/models/mlp-2d"))["metrics"][0]
    sent, polls = [], []
    provider = {"id": "claude", "label": "Claude", "local": False, "host": "api.anthropic.com", "error": None,
                "models": [{"id": "m", "name": "M", "price": None, "max_tokens": None, "context": None, "efforts": []}]}

    def preview(route):
        sent.append(route.request.post_data_json)
        route.fulfill(json={"id": "p", "local": False, "url": proposal["url"], "request": {"messages": []}})

    def poll(route):
        polls.append(1)
        done = len(polls) > 12
        route.fulfill(json={"id": "j", "status": "done" if done else "running", "progress": 0.5, "error": None,
                            "data": {"steps": steps, "budget": budget},
                            "result": {**proposal, "changes": [change], "ops": []} if done else None})

    entry = {"n": 1, "error": None, "changes": [change], "ops": [], "evaluation": job["result"]["evaluation"], "val": job["result"]["val"],
             "trained": None, "scores": [{"id": metric["id"], "value": 87, "ok": False}], "parts": halves,
             "proposal": {**proposal, "id": "b" * 32}}

    def view(status, rounds):
        return {"id": "r", "mode": "weights", "base": "original", "status": status, "reason": None, "message": "Round limit reached.",
                "warning": "", "criteria": [{**metric, "value": 87, "ok": False, "target": metric["max"]}],
                "limits": {"rounds": 1, "seconds": None, "usd": None, "stalled": None, "invalid": 2, "errors": 1, "wait": 300},
                "model": "m", "provider": "Claude", "chain": [], "total": len(rounds), "best": 1 if rounds else None,
                "tokens": {"input": 10, "output": 5}, "cost": None, "elapsed": 1, "rounds": rounds, "tools": budget,
                "steps": [] if rounds else steps}

    finish = []
    page.route("**/api/llm", lambda r: r.fulfill(json=[provider]))
    page.route("**/preview", preview)
    page.route("**/api/previews/p/send", lambda r: r.fulfill(json={"id": "j", "status": "running", "progress": 0, "result": None, "error": None}))
    page.route("**/api/jobs/j", poll)
    page.route("**/api/previews/p/start", lambda r: r.fulfill(json=view("running", [])))
    page.route("**/api/runs/r*", lambda r: r.fulfill(json=view("done", [entry]) if finish else view("running", [])))

    start(page, expect, "wide")
    page.get_by_role("tab", name="Proposal").click()
    box = page.get_by_label("Can query and try")
    expect(box).to_be_checked()  # A large model.
    page.locator(".model select").select_option("mlp-2d")
    expect(page.locator(".model select")).to_have_value("mlp-2d")
    page.get_by_role("tab", name="Proposal").click()
    expect(box).not_to_be_checked()
    box.check()
    page.get_by_label("Goal for the LLM").fill("Try")
    page.get_by_role("button", name="Review the request").click()
    expect(page.locator(".preview")).to_contain_text("You authorize the whole round")
    expect(page.locator(".preview")).to_contain_text("confirmation half and the test points are not included")
    assert sent[-1]["tools"] == budget, sent[-1]
    shot("tools-preview")
    page.get_by_role("button", name="Send to api.anthropic.com").click()
    ask = page.locator(".ask")
    expect(ask.locator(".steps li")).to_have_count(2)
    expect(ask.locator(".steps")).to_contain_text("1 of 20 queries and 1 of 5 trials used.")
    shot("tools-steps")
    expect(page.locator(".changes tbody tr")).not_to_have_count(0)
    page.locator("footer.bar").get_by_role("button", name=re.compile("^Evaluate 1 change")).click()
    expect(page.locator(".evaluation .parts")).to_contain_text("margin of error")
    expect(page.locator(".changes.rounds")).to_contain_text("Confirmation")
    shot("tools-evaluated")

    page.get_by_role("button", name="Automatic", exact=True).click()
    page.locator(".criterion input").first.fill(str(metric["max"]))
    page.get_by_role("button", name="Review and start").click()
    expect(page.locator(".preview")).to_contain_text("queries and trials of each round")
    page.get_by_role("button", name=re.compile("^Authorize and start")).click()
    run = page.locator("section.run")
    expect(run.locator(".steps li")).to_have_count(2)
    shot("tools-run")
    finish.append(1)
    expect(run).to_contain_text("Round 1: Exploration 91/100 · Confirmation 87/100")
    expect(run).to_contain_text("measured on the confirmation half")
    shot("tools-run-done")


CODE = """def reply(ctx, answer):
    return Proposal(summary="Nothing", statements=[answer.text])
"""


def protocols(page, expect):
    """The manager of protocols: see, duplicate, try a reply, use, and upload with and without code."""
    width = page.viewport_size["width"]
    pane = page.locator(".managing")

    def shot(name):
        page.wait_for_timeout(350)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"{name}: the page scrolls sideways"
        assert width < 1240 or page.evaluate("document.documentElement.scrollHeight <= innerHeight"), f"{name}: the page grows below the app"
        page.screenshot(path=str(SHOTS / f"{name}-{width}.png"), full_page=True)

    def proposal():
        page.goto(BASE)
        expect(page.locator("svg.net")).to_be_visible()
        page.locator(".model select").select_option("mlp-2d")
        expect(page.locator(".model select")).to_have_value("mlp-2d")  # Loaded.
        page.get_by_role("tab", name="Proposal").click()

    def upload(name, content):
        pane.locator("input[type=file]").set_input_files({"name": name, "mimeType": "application/octet-stream", "buffer": content})
        expect(pane.locator(".drop strong")).to_have_text(name)

    proposal()
    picker, link = page.get_by_role("combobox", name="Protocol", exact=True), page.get_by_role("button", name="View and manage")
    expect(picker).to_have_value("default")
    expect(page.locator(".ask .settings summary").last).to_contain_text("64 changes")
    page.get_by_label("Goal for the LLM").fill("Keep the goal")
    shot("protocol-form")
    link.focus()
    page.keyboard.press("Enter")
    expect(pane.get_by_role("heading", name="Protocols")).to_be_focused()
    expect(page.locator(".ask #goal")).to_be_hidden()
    expect(pane.get_by_label("Exact request", exact=True)).to_contain_text("Keep the goal")
    expect(pane).to_contain_text(re.compile(r"With mlp-2d, Original: about [\d,]+ tokens\. .*Nothing has been sent\."))
    expect(pane).to_contain_text("It comes with the app and cannot be modified.")
    shot("protocol-request")

    # A copy of one's own. Its name does not have to be known.
    before = pane.locator(".protocols nav li strong").all_text_contents()
    pane.get_by_role("button", name="Duplicate").click()
    expect(pane.locator(".protocols nav li")).to_have_count(len(before) + 1)
    title = pane.locator("[data-name]")
    expect(title).to_be_focused()
    copied = title.text_content()
    assert copied not in before, copied
    expect(pane).to_contain_text("open this folder in VS Code")

    pane.get_by_role("button", name="Reading test").click()
    reply = pane.get_by_label("Paste a reply to see how it is read")
    reply.fill('{"summary": "Less", "edits": [{"statement": "capa2.weight[6:8, :] *= 0.5", "reason": "Too heavy"}]}')
    pane.get_by_role("button", name="Check the reading").click()
    expect(pane.locator(".read")).to_contain_text("It would change 16 weights, all in capa2.weight.")
    expect(pane.locator(".read")).to_contain_text("Nothing has been sent or evaluated")
    shot("protocol-reading")
    reply.fill("Sorry, no.")
    expect(pane.locator(".read")).to_have_count(0)
    pane.get_by_role("button", name="Check the reading").click()
    expect(pane.get_by_role("alert")).to_contain_text("Nothing has been sent or evaluated")

    # Upload what was downloaded: the name is taken.
    link_ = pane.get_by_role("link", name=re.compile("^Download"))
    expect(link_).to_have_text("Download .md")
    text = urlopen(BASE + link_.get_attribute("href")).read()
    pane.get_by_role("button", name="Upload a protocol").click()
    expect(pane.get_by_role("heading", name="Upload")).to_be_focused()
    expect(pane.get_by_role("button", name="Save", exact=True)).to_be_disabled()
    upload("edited.md", text)
    expect(pane.locator("legend")).to_have_text(f"You already have a protocol called “{copied}”")
    expect(pane.locator(".warn")).to_have_count(0)
    expect(pane.get_by_role("button", name="Replace", exact=True)).to_be_enabled()
    pane.get_by_label("Save a copy").check()
    pane.get_by_label("Name of the copy").fill(f"Uploaded {width}")
    shot("protocol-upload")
    pane.get_by_role("button", name="Save the copy", exact=True).click()
    expect(title).to_have_text(f"Uploaded {width}")
    expect(title).to_be_focused()

    # With code, it is shown before accepting it.
    pack = io.BytesIO()
    with zipfile.ZipFile(pack, "w") as z:
        z.writestr("protocol.md", re.sub(rb"(?m)^name:.*$", f"name: With code {width}".encode(), text, count=1))
        z.writestr("protocol.py", CODE)
    pane.get_by_role("button", name="Upload a protocol").click()
    upload("code.zip", pack.getvalue())
    expect(pane.get_by_label("Contents of protocol.py")).to_contain_text("def reply(ctx, answer):")
    expect(pane.locator(".warn")).to_contain_text("without isolation")
    expect(pane.get_by_role("button", name="Save and allow the code")).to_be_enabled()
    shot("protocol-upload-code")
    page.locator(".top .language").select_option("ca")
    expect(pane.get_by_role("button", name="Desa i permet el codi")).to_be_visible()
    shot("protocol-upload-catalan")
    page.locator(".top .language").select_option("en")
    pane.get_by_role("button", name="Cancel").click()
    expect(pane.get_by_role("button", name="Upload a protocol")).to_be_focused()
    expect(pane.locator(".protocols nav li strong").filter(has_text=f"With code {width}")).to_have_count(0)

    # Using one goes back to the form as it was, and is remembered.
    pane.locator(".protocols nav li button").filter(has_text=f"Uploaded {width}").click()
    pane.get_by_role("button", name="Use this one").click()
    expect(link).to_be_focused()
    expect(page.get_by_label("Goal for the LLM")).to_have_value("Keep the goal")
    chosen = picker.input_value()
    assert chosen != "default"
    proposal()
    expect(picker).to_have_value(chosen)
    link.click()
    pane.locator(".crumbs").get_by_role("button", name="Proposal").click()
    expect(link).to_be_focused()

    # What each protocol allows, and one that is gone.
    def variants(route):
        listed = json.load(urlopen(BASE + "/api/protocols"))
        extra = [{**listed[0], "id": i, "name": i, "builtin": False, **more} for i, more in (
            ("whole", {"reply": "matrices", "tools": "no"}), ("talks", {"tools": "always", "max_statements": 8}),
            ("broken", {"error": "protocol.md, line 3: no."}))]
        route.fulfill(json=[*listed, *extra])

    page.route("**/api/protocols", variants)
    page.evaluate("localStorage.setItem('weightspace-llm', JSON.stringify({ protocol: 'gone' }))")
    proposal()
    expect(picker).to_have_value("default")
    summary, box = page.locator(".ask .settings summary").last, page.get_by_label("Can query and try")
    picker.select_option("whole")
    expect(box).to_have_count(0)
    expect(summary).not_to_contain_text("changes")
    picker.select_option("talks")
    expect(box).to_be_checked()
    expect(box).to_be_disabled()
    expect(summary).to_contain_text("8 changes")
    picker.select_option("broken")
    expect(page.locator(".ask .protocol")).to_contain_text("protocol.md, line 3: no.")
    expect(page.locator(".ask .actions .btn").first).to_be_disabled()
    shot("protocol-error")


def settings(page, expect):
    """Where the matrices wait, with what limit, and freeing space without losing what is in a draft."""
    width = page.viewport_size["width"]

    def shot(name):
        page.wait_for_timeout(350)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"{name}: the page scrolls sideways"
        box = page.locator("dialog").bounding_box()
        assert box["x"] >= 0 and box["x"] + box["width"] <= width and page.locator("dialog").evaluate("e => e.scrollWidth <= e.clientWidth"), name
        page.screenshot(path=str(SHOTS / f"{name}-{width}.png"))

    page.goto(BASE)
    page.get_by_role("tab", name="Proposal").click()
    page.get_by_label("Goal for the LLM").fill("Keep this")
    gear = page.get_by_role("button", name="Settings")
    gear.focus()
    page.keyboard.press("Enter")
    dialog = page.get_by_role("dialog", name="Settings")
    save = dialog.get_by_role("button", name="Save", exact=True)
    limit = dialog.locator("[aria-describedby=limit-hint]")
    expect(limit).to_have_value("2")
    expect(save).to_be_disabled()
    shot("settings")
    limit.fill("-1")
    save.click()
    expect(dialog.get_by_role("alert")).to_contain_text("greater than 0")
    dialog.get_by_label("Only in memory").check()
    limit.fill("")
    save.click()
    expect(dialog.get_by_role("status")).to_have_text("Settings saved.")
    page.keyboard.press("Escape")
    expect(dialog).to_be_hidden()
    expect(gear).to_be_focused()
    expect(page.get_by_label("Goal for the LLM")).to_have_value("Keep this")
    gear.click()
    expect(dialog.get_by_label("Only in memory")).to_be_checked()
    expect(limit).to_have_value("")
    dialog.get_by_label("Keep them on disk").check()
    limit.fill("2")
    save.click()
    expect(dialog.get_by_role("status")).to_have_text("Settings saved.")
    free = dialog.get_by_role("button", name="Free up space")
    if width == 1400:  # Then there is nothing left to delete.
        free.click()
        delete = dialog.get_by_role("button", name="Delete them")
        expect(dialog.get_by_role("button", name="Cancel")).to_be_focused()  # What cannot be undone needs a second decision.
        shot("settings-free")
        dialog.get_by_role("button", name="Cancel").click()
        expect(free).to_be_focused()
        free.click()
        delete.click()
        expect(dialog.get_by_role("status")).to_contain_text("deleted: ")
        expect(dialog.get_by_role("status")).to_be_focused()
    expect(free).to_be_disabled()
    shot("settings-empty")
    dialog.get_by_role("button", name="Close").click()
    page.get_by_label("Language / Idioma").select_option("ca")
    page.get_by_role("button", name="Configuració").click()
    expect(page.get_by_role("dialog")).to_contain_text("Matrius sense desar")
    shot("settings-catalan")


def manage(page, expect):
    """The list of what is stored: delete some, all of a filter, and versions that others come from."""
    width = page.viewport_size["width"]

    def shot(name):
        page.wait_for_timeout(350)
        assert page.locator("dialog").evaluate("e => e.scrollWidth <= e.clientWidth"), f"{name}: the dialog scrolls sideways"
        page.screenshot(path=str(SHOTS / f"{name}-{width}.png"))

    def version(base, index, name):
        change = {"param": "capa1.bias", "index": [index], "after": 1.5, "author": "manual"}
        job = page.request.post(f"{BASE}/api/models/mlp-2d/evaluate", data={"base": base, "changes": [change]}).json()
        while job["status"] == "running":
            job = page.request.get(f"{BASE}/api/jobs/{job['id']}").json()
        return page.request.post(f"{BASE}/api/models/mlp-2d/versions", data={"evaluation": job["result"]["evaluation"], "name": name}).json()["id"]

    version(version("original", 0, f"Mother {width}"), 1, f"Daughter {width}")
    page.goto(BASE)
    expect(page.locator("svg.net")).to_be_visible()
    page.locator(".model select").select_option("mlp-2d")
    expect(page.locator(".model select")).to_have_value("mlp-2d")  # Loaded.
    toggle = page.locator(".side-toggle")
    if toggle.is_visible():
        toggle.click()
    page.locator(".versions button").filter(has_text=f"Daughter {width}").click()
    expect(page.locator(".current")).to_contain_text("Daughter")
    page.get_by_role("button", name="Settings").click()
    dialog = page.get_by_role("dialog")
    dialog.get_by_role("button", name="Manage what is stored").click()
    expect(dialog.get_by_role("heading", name="What is stored")).to_be_focused()
    rows, status = dialog.locator(".stored li"), dialog.get_by_role("status")
    delete, sure = dialog.get_by_role("button", name="Delete", exact=True), dialog.get_by_role("button", name="Delete them")
    expect(delete).to_be_disabled()
    before = int(re.search(r"\d+", dialog.get_by_role("button", name="Log (").inner_text())[0])
    expect(rows).to_have_count(min(before, 100))
    dialog.get_by_label("Order").select_option("big")
    if width == 1400:  # The largest one, of an architecture, is listed like any other (and deleted below).
        expect(rows.first).to_contain_text("Goal 129")
    rows.first.locator("input").check()
    rows.nth(1).locator("input").focus()
    page.keyboard.press("Space")
    expect(dialog.locator(".manage-bar")).to_contain_text("2 entries selected")
    shot("manage-log")
    delete.click()
    expect(dialog.get_by_role("button", name="Cancel")).to_be_focused()
    expect(dialog.locator(".sure")).to_contain_text("2 entries will be deleted")
    sure.click()
    expect(status).to_contain_text("2 entries deleted")
    expect(dialog.get_by_role("button", name=f"Log ({before - 2})")).to_be_visible()

    dialog.get_by_role("button", name=re.compile(r"^Versions \(")).click()
    mother = rows.filter(has=page.locator("strong", has_text=f"Mother {width}"))
    mother.locator("input").check()
    delete.click()
    expect(dialog.locator(".sure")).to_contain_text(f"“Daughter {width}” will still work")
    shot("manage-versions")
    sure.click()
    expect(status).to_contain_text("1 version deleted")
    expect(rows.filter(has_text=f"Daughter {width}")).to_contain_text(f"from Mother {width} (deleted)")
    page.keyboard.press("Escape")
    expect(page.locator(".versions button").filter(has_text=f"Daughter {width}")).to_contain_text(f"1 change on Mother {width} (deleted)")
    expect(page.locator(".current")).to_contain_text("Daughter")
    page.get_by_role("tab", name="Proposal").click()
    expect(page.locator(".trace")).to_contain_text(f"Mother {width} (deleted): 1 change")

    # The open one: the original takes its place.
    page.get_by_role("button", name="Settings").click()
    dialog.get_by_role("button", name="Manage what is stored").click()
    dialog.get_by_role("button", name=re.compile(r"^Versions \(")).click()
    rows.filter(has_text=f"Daughter {width}").locator("input").check()
    delete.click()
    sure.click()
    expect(status).to_contain_text("1 version deleted")
    dialog.get_by_role("button", name="Storage").click()
    expect(dialog.get_by_role("button", name="Manage what is stored")).to_be_focused()
    page.keyboard.press("Escape")
    expect(page.locator(".current")).to_contain_text("Original")


def whole_matrices(page, expect):
    """A reply with whole matrices: review, see them everywhere, change one weight on top, evaluate and save."""
    width = page.viewport_size["width"]

    def shot(name):
        page.wait_for_timeout(350)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"{name}: the page scrolls sideways"
        assert width < 1240 or page.evaluate("document.documentElement.scrollHeight <= innerHeight"), f"{name}: the page grows below the app"
        assert "NaN" not in page.content(), name
        page.screenshot(path=str(SHOTS / f"{name}-{width}.png"), full_page=True)

    state = {}
    for name in PROPOSED:
        t = torch.tensor(json.load(urlopen(f"{BASE}/api/models/mlp-2d/versions/original/params/{name}"))["values"])
        state[name] = t[:, 0] if name.endswith("bias") else t
    ops = []
    for name, t in state.items():
        with tempfile.TemporaryDirectory() as folder:
            ops.append(whole(state, name, matrices.Drafts(Path(folder)).put(proposed(t)), {"author": "llm", "reason": "r"}))
    proposal = {"id": "c" * 32, "provider": "Claude", "model": "m", "url": "https://api.anthropic.com/v1/messages", "goal": "Try",
                "summary": "s", "sent": "data", "created": "2026-12-26T00:00:00", "mode": "weights", "base": "original",
                "protocol": {"id": "whole", "name": "Whole matrix", "sha256": "0" * 64, "files": {"protocol.md": "The text of the file"}},
                "system": "The instructions"}
    provider = {"id": "claude", "label": "Claude", "local": False, "host": "api.anthropic.com", "error": None,
                "models": [{"id": "m", "name": "M", "price": None, "max_tokens": None, "context": None, "efforts": []}]}
    sent = []

    def preview(route):
        sent.append(route.request.post_data_json)
        route.fulfill(json={"id": "p", "local": False, "url": proposal["url"], "request": {"messages": []}})

    page.route("**/api/llm", lambda r: r.fulfill(json=[provider]))
    page.route("**/api/models/mlp-2d/preview", preview)
    page.route("**/api/previews/p/send", lambda r: r.fulfill(json={
        "id": "j", "status": "done", "progress": 1, "error": None, "result": {**proposal, "changes": [], "ops": ops}}))
    page.goto(BASE)
    expect(page.locator("svg.net")).to_be_visible()
    page.locator(".model select").select_option("mlp-2d")
    expect(page.locator(".model select")).to_have_value("mlp-2d")  # Loaded.
    page.get_by_role("tab", name="Proposal").click()
    page.get_by_label("Goal for the LLM").fill("Try")
    page.get_by_role("button", name="Review the request").click()
    page.get_by_role("button", name="Send to api.anthropic.com").click()
    assert sent[-1]["protocol"] == "default", sent[-1]

    rows = page.locator(".changes tr[data-op]")
    expect(rows).to_have_count(2)
    expect(rows.first).to_contain_text("Layer 2, all weights")
    expect(rows.first).to_contain_text("capa2.weight (8 × 8)")
    expect(rows.first).to_contain_text("64 weights32 would change")
    expect(rows.first).to_contain_text("Biggest change: neuron 3, input 5, from ")
    expect(rows.nth(1)).to_contain_text("Layer 2, all biases")
    toggle = rows.first.get_by_role("button", name="See before and after")
    toggle.focus()
    page.keyboard.press("Enter")
    maps = page.locator(".twin [role=img]")
    expect(maps).to_have_count(2)
    for i in range(2):
        expect(maps.nth(i).locator("span")).to_have_count(64)
    # One scale for both: 7 is the strongest, so nothing before is as strong.
    paint = lambda i: maps.nth(i).locator("span").nth(2 * 8 + 4).evaluate("e => e.style.background")
    assert "80%" in paint(1) and "80%" not in paint(0), (paint(0), paint(1))
    shot("matrix-review")
    page.locator(".top .language").select_option("ca")
    expect(rows.first).to_contain_text("Capa 2, tots els pesos")
    shot("matrix-review-catalan")
    page.locator(".top .language").select_option("en")
    origin = page.locator(".provenance").first
    origin.locator("summary").first.click()
    expect(origin).to_contain_text("Whole matrix")
    origin.get_by_text("Saved copy of the protocol").click()
    expect(origin.get_by_label("protocol.md")).to_have_text("The text of the file")
    shot("matrix-provenance")

    # Its real values, in the matrix and in the drawing.
    before = state["capa2.weight"]
    number = lambda x: f"{float(x):.3f}".replace("-", "−")
    page.get_by_role("tab", name="Structure").click()
    expect(page.locator("svg.net line.mod")).to_have_count(int((before != proposed(before)).sum()))
    expect(page.locator("svg.net title").filter(has_text="Layer 2, neuron 3, weight from neuron 5: 7.000")).to_have_count(1)
    shot("matrix-structure")
    page.locator(".layer").nth(2).get_by_role("button", name="Open the matrix").click()
    cell = lambda i, j: page.locator(".matrix table").first.locator("tbody tr").nth(i).locator("td").nth(j)
    expect(cell(2, 4)).to_contain_text("7.000")
    expect(cell(0, 0)).to_contain_text(number(proposed(before)[0, 0]))
    expect(cell(0, 0)).to_have_attribute("data-state", "on")
    shot("matrix-values")
    page.get_by_role("tab", name="Proposal").click()
    include = page.get_by_label(re.compile("^Include Layer 2, all weights"))
    include.uncheck()
    page.get_by_role("tab", name="Matrix").click()
    expect(cell(0, 0)).to_have_text(number(before[0, 0]))
    page.get_by_role("tab", name="Proposal").click()
    include.check()
    page.get_by_role("tab", name="Matrix").click()
    expect(cell(2, 4)).to_contain_text("7.000")
    # By hand: half of the matrix, and a weight.
    box = page.locator("#panel details.by-hand")
    box.locator("summary").click()
    box.get_by_label("Value").fill("0.5")
    box.get_by_role("button", name="Add to the patch").click()
    expect(cell(2, 4)).to_contain_text("3.500")
    cell(0, 0).dblclick()
    cell(0, 0).locator("input").fill("2")
    cell(0, 0).locator("input").press("Enter")
    expect(cell(0, 0)).to_contain_text("2.000")

    bar = page.locator("footer.bar")
    bar.get_by_role("button", name=re.compile("^Evaluate 5 changes")).click()
    expect(bar).to_contain_text("Patch evaluated:")
    bar.get_by_label("Version name").fill(f"Matrix {width}")
    page.route("**/api/models/mlp-2d/versions", lambda r: r.continue_(post_data=json.dumps({**r.request.post_data_json, "proposals": []})))
    bar.get_by_role("button", name=re.compile("^Save the version")).click()
    expect(bar).to_contain_text(f"Matrix {width} saved.")
    page.get_by_role("tab", name="Proposal").click()
    expect(page.locator(".history")).to_contain_text("Layer 2, all weights: new values (LLM)")
    page.get_by_role("tab", name="Matrix").click()
    expect(cell(2, 4)).to_have_text("3.500")


def edit_evaluate_save(page, expect):
    """The main path with the example: a weight by hand, its effect, a new version, and undoing a draft."""
    page.goto(BASE)
    expect(page.locator("svg.net")).to_be_visible()
    page.locator(".model select").select_option("mlp-2d")
    expect(page.locator(".model select")).to_have_value("mlp-2d")  # Loaded.
    page.get_by_role("tab", name="Matrix").click()
    cell = page.locator(".matrix table").first.locator("tbody tr").first.locator("td").first

    def edit(value):
        cell.dblclick()
        cell.locator("input").fill(value)
        cell.locator("input").press("Enter")

    edit("1.5")
    expect(cell).to_contain_text("1.5")
    bar = page.locator("footer.bar")
    bar.get_by_role("button", name=re.compile("^Evaluate 1 change")).click()
    expect(bar).to_contain_text(re.compile(r"Patch evaluated: \d+ correct out of 200\."))
    expect(page.locator(".evaluation h2")).to_have_text("Evaluation of the patch")
    bar.get_by_label("Version name").fill("Checked")
    bar.get_by_role("button", name=re.compile("^Save the version")).click()
    expect(bar).to_contain_text("Checked saved. Correct: ")
    expect(page.locator(".versions [aria-current] .vname")).to_have_text("Checked")
    # The original keeps its weight.
    toggle = page.locator(".side-toggle")
    if toggle.is_visible():
        toggle.click()
    page.locator(".versions button").last.click()
    expect(cell).not_to_contain_text("1.5")
    # Discarding a draft can be undone.
    edit("2")
    bar.get_by_role("button", name="Discard").click()
    expect(bar).to_contain_text("Patch discarded.")
    bar.get_by_role("button", name="Undo").click()
    expect(bar).to_contain_text("1 of 1 change ticked, on Original")
    bar.get_by_role("button", name="Discard").click()


if __name__ == "__main__":
    if sys.argv[1] == "--data":
        make_data(Path(sys.argv[2]))
    else:
        BASE = sys.argv[1].rstrip("/")
        checks(BASE)
