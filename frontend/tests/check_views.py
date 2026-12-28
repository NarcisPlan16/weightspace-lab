"""Checks the catalogue of views and the example of a neuron in the built app (`npm run build`), with every answer of the
API made up here: no backend is needed.

    python check_views.py     screenshots go to shots/ next to this file
"""
import json
import math
import mimetypes
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

DIST = Path(__file__).resolve().parents[1] / "dist"
SHOTS = Path(__file__).parent / "shots"
APP = "http://views.test"

ERRORS = [None if i in (700, 701, 4000) else 0.2 + 0.1 * math.sin(i / 90) + (0.9 if i % 997 == 0 else 0) + (i > 3500) * 0.35 for i in range(5000)]


def views(shift):
    """One view of each kind, and the awkward cases."""
    grid = [[1 / (1 + math.exp(-((j - 20) + (i - 20) * 0.6 + 8 * shift) / 4)) for j in range(40)] for i in range(40)]
    points = [[math.cos(i) * (1 + i % 7 / 10), math.sin(i * 1.7)] for i in range(120)]
    return [
        {"kind": "lines", "title": {"en": "Error per example", "ca": "Error per exemple"}, "x": None, "threshold": 0.5,
         "x_label": {"en": "Example", "ca": "Exemple"}, "y_label": "MSE", "series": [{"name": "error", "y": [e if e is None else e * (1 - shift / 4) for e in ERRORS]}]},
        {"kind": "distribution", "edges": [i / 10 for i in range(16)], "threshold": 0.5, "x_label": "MSE",
         "series": [{"name": {"en": "Normal", "ca": "Normal"}, "counts": [2, 30, 90, 60, 20, 6, 3, 1, 0, 0, 0, 1, 0, 0, 0]},
                    {"name": {"en": "Fault", "ca": "Fallada"}, "counts": [0, 0, 1, 4, 9, 15, 25 + int(10 * shift), 30, 22, 14, 9, 5, 3, 2, 1]}]},
        {"kind": "confusion", "labels": ["normal", "fault 1", "fault 2", "a class with a rather long name"],
         "counts": [[50 - int(6 * shift), 3 + int(6 * shift), 0, 1], [4, 40, 2, 0], [0, 9, 31, 0], [0, 0, 0, 0]]},
        {"kind": "table", "title": "Per group", "columns": ["Group", {"en": "Examples", "ca": "Exemples"}, "Mean error", "A long column with a long name"],
         "rows": [[f"group {i}", 100 + i, None if i == 2 else -0.0123 * i, "text"] for i in range(40)]},
        {"kind": "boundary", "title": "Its own points", "grid": grid, "bounds": [-2, -1.2, 2, 1.2],
         "points": {"x": points, "y": [int(a + b * 0.6 > 0) for a, b in points]}},
        {"kind": "from-the-future", "anything": 1},
        {"kind": "lines", "title": "One point", "series": [{"name": "a", "y": [3]}]},
        {"kind": "lines", "title": "Constant and negative", "series": [{"name": "a", "y": [-2, -2, -2]}, {"name": "gaps", "y": [None, -2, None]}]},
        {"kind": "lines", "title": "Nothing", "series": [{"name": "a", "y": [None, None]}]},
        {"kind": "distribution", "title": "All zero", "edges": [-1, 0, 1], "series": [{"name": "a", "counts": [0, 0]}]},
        {"kind": "confusion", "title": "Empty counts", "labels": ["a", "b"], "counts": [[0, 0], [0, 0]]},
    ]


def result(split, shift, shown):
    return {"split": split, "metrics": {"mse": 0.21 - shift / 20}, "views": shown}


def model(name, shown, boundary=None):
    version = lambda vid, title, parent, shift: {"id": vid, "name": title, "parent": parent, "created": None, "changes": [],
                                                 "evaluation": {s: result(s, shift, shown(shift)) for s in ("val", "test")}}
    layer = {"id": "fc", "name": "fc", "type": "Linear", "inputs": 2, "outputs": 3, "activation": "tanh", "size": 9,
             "params": [{"name": "fc.weight", "role": "weight", "shape": [3, 2]}, {"name": "fc.bias", "role": "bias", "shape": [3]}]}
    return {"name": name, "sha256": name * 8, "can": {"run": True, "measure": True, "inspect": True, "examples": False, "halves": True},
            "view": {"boundary": boundary} if boundary else {}, "weight_tokens": 100, "origin": None, "notes": [],
            "card": {"name": name, "task": "reconstruction", "network": {"kind": "layers"}},
            "structure": {"inputs": ["temperature", "pressure"], "layers": [layer], "flow": "series", "params": 9, "note": "",
                          "tree": [{"kind": "layer", "id": "fc", "name": "fc", "params": 9, "layer": "fc"}]},
            "metrics": [{"id": "mse", "label": {"en": "Mean error", "ca": "Error mitjà"}, "unit": "", "better": "min", "min": 0, "max": None, "integer": False, "example": None}],
            "versions": [version("original", "Original", None, 0), version("v1", "Version 1", "original", 1)]}


def serve(page, asked):
    plane = {"bounds": [-1, -1, 1, 1], "points": {s: {"x": [[-0.5, -0.5], [0.5, 0.5]], "y": [0, 1]} for s in ("val", "test")}}
    models = {"views": model("views", views),
              "plane": model("plane", lambda shift: [{"kind": "boundary", "grid": [[0.1, 0.4], [0.6 + shift / 10, 0.9]]}], plane)}

    def handle(route):
        url = urlparse(route.request.url)
        if not url.path.startswith("/api/"):
            f = DIST / (url.path.lstrip("/") or "index.html")
            if not f.is_file():
                return route.fulfill(status=404, body="")
            return route.fulfill(body=f.read_bytes(), content_type="text/javascript" if f.suffix == ".js" else mimetypes.guess_type(f.name)[0] or "application/octet-stream")
        parts, q = url.path.split("/")[2:], parse_qs(url.query)
        if parts == ["models"]:
            return route.fulfill(json=list(models))
        if parts == ["version"]:
            return route.fulfill(json={"version": "0.6.0"})
        if parts[0] == "models" and len(parts) == 2:
            return route.fulfill(json=models[parts[1]])
        if parts[-1] == "run":
            return route.fulfill(json=None)
        if parts[-1] == "neurons":
            asked.append((q["layer"][0], int(q["id"][0])))
            i = int(q["id"][0])
            if i == 6:
                return route.fulfill(status=422, json={"error": "network.py, line 12: RuntimeError: it fails here."})
            return route.fulfill(json={"id": i, "count": 120, "values": [0.5 + i, -0.25, "NaN"], "input": [float(k) for k in range(12)],
                                       "target": 1, "output": [0.9, 0.1]})
        if "params" in parts:
            bias = parts[-1] == "fc.bias"
            values = [[0.1], [0.2], [-0.3]] if bias else [[0.5, -0.5], [0.25, 0.1], [-0.2, 0.3]]
            return route.fulfill(json={"shape": [3, 1 if bias else 2], "row": 0, "col": 0, "window": 32, "max": 0.5, "values": values})
        return route.fulfill(json=[])

    page.route(f"{APP}/**", handle)


def views_catalogue(page, expect):
    """Opens the made-up models in the built app and checks every view and the example of a neuron, wide and narrow."""
    SHOTS.mkdir(exist_ok=True)
    asked, errors = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    serve(page, asked)
    for width, height, lang in ((1400, 900, "en"), (400, 800, "ca")):
        page.set_viewport_size({"width": width, "height": height})
        page.goto(APP)
        page.evaluate(f"localStorage.clear(); localStorage.setItem('weightspace-lang', '{lang}')")
        page.reload()
        ca = lang == "ca"
        say = lambda en, other: other if ca else en
        panel = page.locator(".evaluation")
        if width < 820:
            page.locator(".side-toggle").click()
        page.locator(".versions button", has_text="Version 1").click()

        # Each view that is known, with its finding; the unknown one is left out.
        charts = panel.locator("svg[role=img]")
        expect(charts).to_have_count(6)  # lines, distribution, boundary, one point, constant, all zero; "Nothing" has no chart.
        expect(charts.first).to_have_attribute("aria-label", re.compile(say("Error per example. 5000 points.*Above the threshold", "Error per exemple. 5000 punts.*Per sobre del llindar")))
        length = charts.first.locator("path.series").last.get_attribute("d")
        assert len(length) < 40_000, len(length)  # Reduced to what the pixels show.
        expect(charts.first.locator("path.series.before")).to_have_count(1)
        expect(panel.get_by_text(say("Thin line: Original", "Línia fina: Original")).first).to_be_visible()
        expect(panel.get_by_text(say("There are no values to draw.", "No hi ha valors per dibuixar."))).to_be_visible()
        matrix = panel.locator("table.confusion").first
        expect(matrix.locator("tbody tr").first.locator("small")).to_have_text(["−6", "+6"])
        expect(panel.get_by_text(say("Most frequent mistake: normal taken for fault 1, 9 times.", "Error més freqüent: normal presa per fault 1, 9 vegades."))).to_be_visible()

        # The figures are built when unfolded, a page at a time, and from the keyboard.
        figures = panel.locator("details.figures").first
        expect(figures.locator("table")).to_have_count(0)
        figures.locator("summary").focus()
        page.keyboard.press("Enter")
        expect(figures.locator("tbody tr")).to_have_count(100)
        figures.get_by_role("button", name=say("Show more", "Mostra'n més")).click()
        expect(figures.locator("tbody tr")).to_have_count(600)
        assert page.evaluate("document.documentElement.scrollWidth") <= width, "the page scrolls sideways"
        panel.screenshot(path=SHOTS / f"views-{width}-figures.png")
        figures.locator("summary").click()
        page.set_viewport_size({"width": width, "height": 4200})  # Beside the work, the panel scrolls inside itself.
        panel.screenshot(path=SHOTS / f"views-{width}.png")
        page.set_viewport_size({"width": width, "height": height})

        # The example of a neuron costs nothing until it is opened.
        page.get_by_role("tab", name=say("Matrix", "Matriu")).click()
        example = page.locator("details.example")
        expect(example).to_be_visible()
        assert not asked, asked
        example.locator("summary").click()
        expect(example.locator(".neuron-value strong")).to_have_text(say("0.5", "0,5"))
        example.get_by_role("button", name=say("Next example", "Exemple següent")).click()
        expect(example.locator(".neuron-value strong")).to_have_text(say("1.5", "1,5"))
        example.locator("input").first.fill("3")
        expect(example.locator(".neuron-value strong")).to_have_text("NaN")
        assert asked[-1] == ("fc", 1), asked  # Another neuron of the same example asks nothing.
        example.locator("input").last.fill("500")
        expect(example.locator(".error")).to_contain_text("120")
        example.locator("input").last.fill("7")
        expect(example.locator(".error")).to_contain_text("line 12")
        expect(example.locator(".neuron-value")).to_have_count(0)
        example.locator("input").last.fill("2")
        example.locator("input").first.fill("2")
        expect(example.locator("dl")).to_contain_text("temperature = 0")
        assert page.evaluate("document.documentElement.scrollWidth") <= width, "the page scrolls sideways"
        page.screenshot(path=SHOTS / f"example-{width}.png")
        asked.clear()

        # The boundary of a model that keeps its points apart from the view.
        page.locator(".top .model select").select_option("plane")
        expect(panel.locator("svg[role=img]")).to_have_count(1)
        expect(panel.locator("svg[role=img] circle, svg[role=img] rect")).to_have_count(2)
        panel.screenshot(path=SHOTS / f"views-{width}-plane.png")
    assert not errors, errors


if __name__ == "__main__":
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        views_catalogue(browser.new_page(), expect)
        browser.close()
    print("OK")
