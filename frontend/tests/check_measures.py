"""Checks, in a real browser, what the interface does to measure any network. The backend of measuring is made up: the app
only serves its page and the example model, from which the answers are built.

    python check_ui.py --data DIR          writes the models (start the app with WEIGHTSPACE_DATA=DIR)
    python check_measures.py BASE_URL      runs the checks; screenshots go to shots/ next to this file
"""
import copy
import json
import re
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen

import check_ui
from check_ui import SHOTS, both, fits, opened

BASE = ""
METRICS = [{"id": "fdr", "label": "Detected faults", "unit": "%", "better": "max", "min": 0, "max": 100, "integer": False, "example": 90},
           {"id": "mse", "label": "Reconstruction error", "unit": "", "better": "min", "min": None, "max": None, "integer": False, "example": None}]
OTHER_METRICS = [{**METRICS[0], "label": "FDR of my script"}]
MEASURED = {"network": "aaaa", "evaluation": "bbbb"}
CODE = {"evaluation.py": "def evaluate(net, data, ctx):\n    return {'fdr': 1.0}\n"}


def result(split, fdr, mse):
    return {"split": split, "metrics": {"fdr": fdr, "mse": mse}, "measured_with": MEASURED,
            "views": [{"kind": "of the future"}]}


ITEM = {"id": "fdd", "name": "FDD", "description": "Faults of the Tennessee Eastman process.", "task": "reconstruction", "kind": "builtin",
        "data": "data.npz", "bytes": 4_200_000, "path": "/home/user/weightspace/data/evaluations/fdd", "error": None,
        "spec": {"name": "FDD", "task": "reconstruction", "data": "data.npz", "seconds": 600, "batch": 1024, "options": {"threshold": 0.5, "labels": True}}}
BROKEN = {**ITEM, "id": "old", "name": "Old one", "data": None, "kind": "python", "error": "evaluation.py, line 3: SyntaxError: invalid syntax"}


class Backend:
    """A model that takes its time to be measured, and what surrounds it."""

    def __init__(self, page, **changes):
        real = json.load(urlopen(BASE + "/api/models/mlp-2d"))
        sample = opened()
        for x in sample["card"]["network"]["layers"]:
            x["source"] = "recognised"
        sample["card"].update(name="ae", task="reconstruction", evaluation="fdd")
        original = {**real["versions"][0], "evaluation": {}, "others": []}
        self.info = {**real, "name": "ae", "sha256": "e" * 64, "view": {}, "origin": None, "weight_tokens": 100, "versions": [original],
                     "metrics": METRICS, **sample, "notes": [],
                     "can": {"run": True, "measure": True, "inspect": False, "examples": False, "halves": False, "on_demand": True},
                     "evaluating": {"id": "fdd", "name": "FDD", "kind": "builtin", "error": None, "sizes": {"val": 500, "test": 400}, "key": "aaaa-bbbb", "allow": None},
                     "running": {"kind": "layers", "error": None, "code": False}, "known": None}
        self.info.update(changes)
        self.items = [copy.deepcopy(ITEM), copy.deepcopy(BROKEN)]
        self.asked = []
        self.job = None
        self.fail = ""  # The next measurement fails with this.
        self.hold = True  # Measurements stay running until released.
        self.change = None
        self.page = page
        page.route(lambda u: u.endswith("/api/models"), lambda r: r.fulfill(json=["ae", "mlp-2d"]))
        page.route(lambda u: "/api/models/ae" in u, self.model)
        page.route(lambda u: "/api/jobs/" in u, self.jobs)
        page.route(lambda u: "/api/evaluations" in u, self.evaluations)
        page.route(lambda u: "/api/imports" in u, self.imports)

    def version(self, vid):
        return next(v for v in self.info["versions"] if v["id"] == vid)

    def model(self, route):
        request = route.request
        url = urlparse(request.url)
        path = url.path.split("/api/models/ae")[1]
        body = request.post_data_json if request.method in ("POST", "PUT") and request.post_data else None
        if not path:
            return route.fulfill(json=self.info)
        self.asked.append((request.method, path, body, parse_qs(url.query)))
        if path == "/run":
            return route.fulfill(json=None)
        if path.endswith("/outside"):
            v = self.version(path.split("/")[2])
            v["others"] = [{"key": "outside-new", "kind": "outside", "name": body["name"], "created": "2026-12-28T10:00:00+0100", "metrics": OTHER_METRICS,
                            "evaluation": {s: {"split": s, **x} for s, x in body["results"].items()}}, *v["others"]]
            return route.fulfill(json=v)
        if "/outside/" in path:
            v = self.version(path.split("/")[2])
            v["others"] = [o for o in v["others"] if o["key"] != path.split("/")[-1]]
            return route.fulfill(json=v)
        if path.endswith("/measure"):
            vid = path.split("/")[2]
            self.job = {"vid": vid, "splits": body["splits"], "cancelled": False}
            return route.fulfill(json={"id": "j1", "status": "running", "progress": 0, "result": None, "error": None})
        if path == "/evaluate":
            if not self.info["can"]["measure"]:
                return route.fulfill(json={"id": "e", "status": "done", "progress": 1, "error": None,
                                           "result": {"evaluation": "c" * 32, "val": None, "change": self.change}})
            return route.fulfill(json={"id": "e", "status": "done", "progress": 1, "error": None,
                                       "result": {"evaluation": "d" * 32, "val": result("val", 84.0, 0.02)}})
        if path == "/versions":
            original = self.info["versions"][0]
            v = {**original, "id": "v1", "name": body["name"] or "Version 1", "parent": "original", "others": [],
                 "changes": [{"param": "net.1.bias", "index": [0], "before": 0, "after": 1, "author": "manual", "proposed": None, "reason": ""}],
                 "evaluation": {"val": result("val", 84.0, 0.02)} if self.info["can"]["measure"] else {}}
            self.info["versions"] = [original, v]
            return route.fulfill(json=v)
        if path == "/card":
            chosen = body["card"].get("evaluation")
            self.info["card"] = body["card"]
            self.info["evaluating"] = {**self.info["evaluating"], "id": chosen or None, "name": chosen and "FDD", "key": "cccc-dddd" if chosen else None}
            return route.fulfill(json=self.info)
        if path == "/endpoint/allow":
            self.info["evaluating"]["allow"] = None
            return route.fulfill(json={})
        if path == "/diff":
            return route.fulfill(json={"params": {}})
        shape = next(p["shape"] for x in self.info["structure"]["layers"] for p in x["params"] if p["name"] == path.split("/")[4])
        values = [[0.1] * shape[-1] for _ in range(shape[0] if len(shape) > 1 else 1)]
        if path.endswith("/map"):
            return route.fulfill(status=404, json={"error": "No map in this check."})
        route.fulfill(json={"shape": [len(values), shape[-1]], "row": 0, "col": 0, "window": 32, "max": 0.1, "values": values})

    def jobs(self, route):
        path = urlparse(route.request.url).path.split("/api/jobs/")[1]
        state = lambda status, **more: route.fulfill(json={"id": "j1", "status": status, "progress": 0.4, "result": None, "error": None, **more})
        if path.endswith("/cancel"):
            self.job["cancelled"] = True
            return route.fulfill(json={})
        if self.job["cancelled"]:
            return state("cancelled")
        if self.hold:
            return state("running")
        if self.fail:
            error, self.fail = self.fail, ""
            return state("failed", error=error)
        v = self.version(self.job["vid"])
        fdr = 81.2 if v["id"] == "original" else 83.5
        v["evaluation"] = {**v["evaluation"], **{s: result(s, fdr - (s == "test"), 0.021) for s in self.job["splits"]}}
        if self.info["known"] and v["id"] == "original":
            self.info["known"] = {**self.info["known"], "measured": 81.2, "ok": False}
        state("done", result=v)

    def evaluations(self, route):
        request = route.request
        path = urlparse(request.url).path.split("/api/evaluations")[1]
        body = request.post_data_json if request.method in ("POST", "PUT") and request.post_data else None
        self.asked.append((request.method, "evaluations" + path, body, {}))
        if path == "/inspect":
            return route.fulfill(json={"name": "My check", "exists": "my-check", "spec": {"name": "My check", "task": "classification", "data": "points.csv", "targets": ["class"], "seconds": 600},
                                       "files": ["points.csv", "evaluation.py"], "code": CODE,
                                       "summary": {"sizes": {"val": 120, "test": 80}, "inputs": [2], "targets": [], "columns": ["a", "b", "class"]},
                                       "notes": [{"level": "warning", "text": "There is no group column: examples are taken as independent."}]})
        if not path and request.method == "GET":
            return route.fulfill(json=self.items)
        if not path:
            made = {**ITEM, "id": f"new{len(self.items)}", "name": body["spec"]["name"], "spec": body["spec"], "kind": "endpoint" if "endpoint" in body["spec"] else "python"}
            self.items.append(made)
            return route.fulfill(json=made)
        eid = path.split("/")[1]
        item = next(x for x in self.items if x["id"] == eid)
        if path.endswith("/duplicate"):
            made = {**item, "id": eid + "-2", "name": item["name"] + " (copy)"}
            self.items.append(made)
            return route.fulfill(json=made)
        if request.method == "DELETE":
            if eid == "fdd":
                return route.fulfill(status=409, json={"error": "These models use it: ae."})
            self.items.remove(item)
            return route.fulfill(json={})
        item.update(spec=body["spec"], name=body["spec"]["name"])
        route.fulfill(json=item)

    def imports(self, route):
        request = route.request
        path = urlparse(request.url).path.split("/api/imports")[1]
        body = request.post_data_json if request.method == "POST" and request.post_data else None
        self.asked.append((request.method, "imports" + path, body, {}))
        if request.method == "DELETE" or "/files/" in path:
            return route.fulfill(json={})
        if not path:
            return route.fulfill(json={"id": "i1"})
        if path.endswith("/inspect"):
            sample = opened()
            sample["card"]["network"] = {"kind": "python", "entry": "network.py:build"}
            return route.fulfill(json={"name": "ae2", "exists": False, "free_name": "ae2", "files": ["model.toml", "weights.pt", "network.py"], "bytes": 2_000_000,
                                       **sample, "code": {"network.py": "import torch\n\ndef build():\n    return torch.nn.Linear(4, 2)\n"}, "evaluation": {"name": "FDD", "data": False}})
        route.fulfill(json={"name": "ae"})

    def calls(self, end):
        return [a for a in self.asked if a[1].endswith(end)]


def start(page, expect, **changes):
    backend = Backend(page, **changes)
    page.goto(BASE)
    expect(page.locator(".top .model select")).to_have_value("ae")
    return backend


def shot(page, name):
    page.wait_for_timeout(300)
    fits(page, name)
    page.screenshot(path=str(SHOTS / f"measures-{name}-{page.viewport_size['width']}.png"), full_page=True)


def primaries(page):
    """Only one primary button at a time, outside dialogs."""
    assert page.locator(".btn.primary:visible").count() <= 1, page.locator(".btn.primary:visible").all_inner_texts()


def measuring(page, expect):
    """Measure, progress, cancel, error and retry, known figure, and the test measured right after saving."""
    backend = start(page, expect, known={"metric": "fdr", "label": "Detected faults", "value": 90.0, "split": "val", "measured": None, "ok": None})
    side = page.locator(".evaluation")
    expect(side.get_by_text("Not measured", exact=True)).to_be_visible()
    expect(side).to_contain_text("Not measured yet with the original weights.")
    expect(side.locator("table")).to_have_count(0)
    primaries(page)
    shot(page, "unmeasured")
    button = side.get_by_role("button", name="Measure", exact=True)
    button.focus()
    page.keyboard.press("Enter")
    expect(side.get_by_role("progressbar")).to_be_visible()
    cancel = side.get_by_role("button", name="Cancel")
    expect(cancel).to_be_focused()
    shot(page, "running")
    page.keyboard.press("Enter")
    expect(side.get_by_role("alert")).to_have_text("Measurement cancelled.")
    retry = side.get_by_role("button", name="Try again")
    expect(retry).to_be_focused()
    backend.hold, backend.fail = False, "The data file data.npz is not there. Check the evaluation."
    page.keyboard.press("Enter")
    expect(side.get_by_role("alert")).to_contain_text("data.npz is not there")
    shot(page, "failed")
    retry.click()
    expect(side.locator("table.metrics")).to_be_visible()
    expect(side.get_by_role("button", name="Measure again")).to_be_focused()
    assert backend.calls("/original/measure")[-1][2] == {"splits": ["val", "test"]}
    expect(side).to_contain_text("It does not match: the original weights give 81.2\u00a0% here.")
    primaries(page)
    shot(page, "measured")
    # A patch, saved: the validation figures are kept and the test is measured at once. Its failure says the version is saved.
    page.get_by_role("tab", name="Matrix").click()
    cell = page.locator(".matrix td").first
    cell.dblclick()
    cell.locator("input").fill("1")
    cell.locator("input").press("Enter")
    page.get_by_role("button", name=re.compile("^Evaluate")).click()
    expect(side.locator("h2")).to_have_text("Evaluation of the patch")
    expect(side).to_contain_text("on saving")
    primaries(page)
    shot(page, "patch")
    backend.fail = "Out of memory."
    page.get_by_role("button", name=re.compile("^Save the version")).click()
    expect(side.get_by_role("alert")).to_have_text("Version 1 is saved. Out of memory.")
    assert backend.calls("/v1/measure")[0][2] == {"splits": ["test"]}
    expect(side).to_contain_text("not measured")
    shot(page, "saved-test-failed")
    side.get_by_role("button", name="Try again").click()
    expect(side.get_by_role("button", name="Measure again")).to_be_visible()
    expect(side.locator("table.metrics")).to_contain_text("82.5")
    page.locator(".language").select_option("ca")
    expect(side.get_by_role("button", name="Torna a mesurar")).to_be_visible()
    expect(side).to_contain_text("No coincideix")
    shot(page, "measured-ca")
    page.locator(".language").select_option("en")


def others(page, expect):
    """Results of earlier evaluations and from outside: chosen by name, and only compared with those of the same key."""
    backend = Backend(page)
    original = backend.info["versions"][0]
    original["evaluation"] = {"val": result("val", 81.2, 0.02), "test": result("test", 80.0, 0.02)}
    outside = {"key": "outside-1", "kind": "outside", "name": "My script", "created": "2026-12-20T10:00:00+0100", "metrics": OTHER_METRICS,
               "evaluation": {"test": {"split": "test", "metrics": {"fdr": 77.0}}}}
    old = {"key": "old-key", "kind": "old", "name": "FDD before", "created": "2026-12-01T10:00:00+0100", "metrics": METRICS,
           "evaluation": {"val": {**result("val", 70.0, 0.03), "measured_with": {"network": "o", "evaluation": "k"}}}}
    v = {**original, "id": "v1", "name": "Version 1", "parent": "original", "changes": [], "others": [outside, old],
         "evaluation": {"val": result("val", 84.0, 0.02), "test": result("test", 83.0, 0.02)}}
    original["others"] = [{**old, "evaluation": {"val": {**old["evaluation"]["val"], "metrics": {"fdr": 60.0, "mse": 0.05}}}}]
    backend.info["versions"] = [original, v]
    page.goto(BASE)
    side = page.locator(".evaluation")
    expect(side.locator("h2")).to_be_visible()
    if page.locator(".side-toggle").is_visible():
        page.locator(".side-toggle").click()
    page.locator(".versions button").first.click()
    picker = side.get_by_label("Measured with")
    expect(picker.locator("option")).to_have_text(["Now: FDD", re.compile("^Outside: My script · Dec 20, 2026$"), re.compile("^Earlier: FDD before · Dec 1, 2026$")])
    expect(side.locator("table.metrics")).to_contain_text("+2.8")
    picker.select_option("old-key")
    expect(side.locator("table.metrics")).to_contain_text("+10.0")
    picker.select_option("outside-1")
    expect(side).to_contain_text("There is no result of Original measured in the same way")
    expect(side.locator("table.metrics")).to_contain_text("FDR of my script")
    expect(side.locator("table.metrics")).to_contain_text("77.0")
    expect(side.locator("table.metrics thead")).not_to_contain_text("Dif.")
    shot(page, "outside")
    # Deleted in place, with the focus on Cancel.
    side.get_by_role("button", name="Delete these results").click()
    expect(side.get_by_role("button", name="Cancel")).to_be_focused()
    shot(page, "outside-delete")
    page.keyboard.press("Enter")
    opener = side.get_by_role("button", name="Delete these results")
    expect(opener).to_be_focused()
    opener.click()
    side.get_by_role("button", name="Delete them").click()
    expect(picker.locator("option")).to_have_count(2)
    assert backend.calls("/v1/outside/outside-1")[0][0] == "DELETE"
    # Added from a file: a wrong one is explained, and a result of one split asks which.
    add = side.get_by_role("button", name="Add results measured outside")
    expect(add).to_be_focused()
    add.click()
    dialog = page.get_by_role("dialog", name="Outside results of Version 1")
    choose = dialog.locator("input[type=file]")
    choose.set_input_files({"name": "bad.json", "mimeType": "application/json", "buffer": b"nope"})
    expect(dialog.get_by_role("alert")).to_contain_text("is not a file of results")
    expect(dialog.get_by_role("button", name="Add the results")).to_be_disabled()
    choose.set_input_files({"name": "my run.json", "mimeType": "application/json", "buffer": b'{"metrics": {"fdr": 79.5}}'})
    expect(dialog.get_by_label("Name", exact=True)).to_have_value("my run")
    dialog.get_by_label("Measured on").select_option("test")
    shot(page, "outside-add")
    dialog.get_by_role("button", name="Add the results").click()
    expect(dialog).to_have_count(0)
    assert backend.calls("/v1/outside")[0][2] == {"name": "my run", "results": {"test": {"metrics": {"fdr": 79.5}}}, "metrics": None}
    expect(picker).to_have_value("outside-new")
    expect(side.locator("table.metrics")).to_contain_text("79.5")
    page.locator(".language").select_option("ca")
    side.get_by_role("button", name="Afegeix resultats mesurats fora").click()
    shot(page, "outside-add-ca")


def without_evaluation(page, expect):
    """A network that runs but has nothing to be measured with: it says so, and how much a patch changes its output."""
    backend = start(page, expect, can={"run": True, "measure": False, "inspect": False, "examples": False, "halves": False, "on_demand": False},
                    evaluating={"id": None, "name": "", "kind": "builtin", "error": None, "sizes": None, "key": None, "allow": None}, metrics=[])
    backend.change = {"relative": 0.0321, "mean": 0.012, "max": 0.2, "inputs": 256}
    del backend.info["card"]["evaluation"]
    page.reload()
    side = page.locator(".evaluation")
    expect(side).to_contain_text("No evaluation is chosen")
    expect(side.get_by_role("button", name="Choose an evaluation")).to_be_visible()
    page.get_by_role("tab", name="Matrix").click()
    cell = page.locator(".matrix td").first
    cell.dblclick()
    cell.locator("input").fill("1")
    cell.locator("input").press("Enter")
    side.get_by_role("button", name="See how much the output changes").click()
    expect(side.locator(".change")).to_contain_text("3.21 %")
    expect(side.locator(".change")).to_contain_text("not whether it is better or worse")
    expect(side.locator(".change .good, .change .bad")).to_have_count(0)
    primaries(page)
    shot(page, "change")
    side.get_by_role("button", name="Choose an evaluation").click()
    dialog = page.get_by_role("dialog", name="Evaluations")
    dialog.get_by_role("button", name="Use FDD for this model").click()
    expect(dialog).to_have_count(0)
    assert backend.calls("/card")[0][2]["card"]["evaluation"] == "fdd"


def blocked(page, expect):
    """What stops measuring is said with what to do, and nothing is sent to a server before it is allowed."""
    allow = {"url": "https://eval.example.org/v1", "key_env": "MY_SERVER_KEY", "bytes": 2_400_000}
    backend = start(page, expect, evaluating={"id": "remote", "name": "Lab server", "kind": "endpoint", "error": None, "sizes": None, "key": "a-b", "allow": allow})
    side = page.locator(".evaluation")
    expect(side).to_contain_text("2.4 MB) are sent to https://eval.example.org/v1, with the key named MY_SERVER_KEY")
    expect(side.get_by_role("button", name="Measure", exact=True)).to_have_count(0)
    assert not backend.calls("/measure")
    shot(page, "allow")
    side.get_by_role("button", name="Allow sending the weights").click()
    expect(side.get_by_role("button", name="Measure", exact=True)).to_be_visible()
    assert backend.calls("/endpoint/allow")[0][2] == {"url": allow["url"]}
    backend.info["evaluating"] = {**backend.info["evaluating"], "error": "The server does not answer. Start it and try again."}
    backend.info["running"] = {"kind": "python", "error": "network.py, line 12: RuntimeError: shapes do not fit. Fix the file and reload.", "code": True}
    page.reload()
    expect(side.get_by_text("This network cannot be run")).to_be_visible()
    expect(side.get_by_text("The evaluation “Lab server” cannot be used")).to_be_visible()
    shot(page, "errors")
    side.get_by_role("button", name="Open the card").click()
    expect(page.get_by_role("dialog", name="Card of ae")).to_be_visible()


def library(page, expect):
    """The Evaluations dialog: duplicate, delete in place, edit, and new ones from files with code and from a server."""
    backend = start(page, expect)
    side = page.locator(".evaluation")
    opener = side.get_by_role("button", name="Evaluations")
    opener.focus()
    page.keyboard.press("Enter")
    dialog = page.get_by_role("dialog", name="Evaluations")
    expect(dialog.get_by_role("button", name="New evaluation")).to_be_focused()
    expect(dialog.locator(".evaluations li")).to_have_count(2)
    expect(dialog).to_contain_text("evaluation.py, line 3: SyntaxError")
    assert dialog.get_by_role("link", name="Download FDD with its data").get_attribute("href").endswith("?data=1")
    assert dialog.get_by_role("link", name="Download FDD without its data").get_attribute("href").endswith("?data=0")
    shot(page, "library")
    dialog.get_by_role("button", name="Delete FDD").click()
    expect(dialog.get_by_role("button", name="Cancel")).to_be_focused()
    dialog.get_by_role("button", name="Delete it").click()
    expect(dialog.get_by_role("alert")).to_have_text("These models use it: ae.")
    dialog.get_by_role("button", name="Cancel").click()
    expect(dialog.get_by_role("button", name="Delete FDD")).to_be_focused()
    dialog.get_by_role("button", name="Duplicate FDD").click()
    expect(dialog.get_by_role("heading", name="FDD (copy)")).to_be_focused()
    dialog.get_by_role("button", name="Edit FDD (copy)").click()
    expect(dialog.get_by_role("heading", name="Edit FDD (copy)")).to_be_focused()
    expect(dialog.get_by_label("The targets say which examples are faulty (0 is normal)")).to_be_checked()
    dialog.get_by_label("Threshold (optional)").fill("0,7")
    dialog.get_by_label("Time limit of one measurement").fill("60")
    shot(page, "edit")
    dialog.get_by_role("button", name="Save the changes").click()
    expect(dialog.get_by_role("heading", name="FDD (copy)")).to_be_focused()
    saved = backend.calls("evaluations/fdd-2")[0][2]["spec"]
    assert saved["options"] == {"threshold": 0.7, "labels": True} and saved["seconds"] == 60 and saved["batch"] == 1024, saved
    # From files, with code: shown with its warning before it is allowed.
    dialog.get_by_role("button", name="New evaluation").click()
    expect(dialog.get_by_role("button", name="Save the evaluation")).to_be_disabled()
    dialog.locator("input[type=file]").set_input_files([{"name": "points.csv", "mimeType": "text/csv", "buffer": b"a,b,class\n1,2,0\n"},
                                                        {"name": "evaluation.py", "mimeType": "text/x-python", "buffer": CODE["evaluation.py"].encode()}])
    expect(dialog.get_by_role("group", name="What the files have")).to_be_focused()
    expect(dialog).to_contain_text("This code will run on your computer")
    expect(dialog.get_by_label("Contents of evaluation.py")).to_contain_text("def evaluate")
    expect(dialog.get_by_label("Target columns")).to_have_value("class")
    expect(dialog).to_contain_text("The file has: a, b, class.")
    expect(dialog.get_by_label("Task")).to_have_count(0)
    assert not [a for a in backend.asked if a[1] == "evaluations" and a[0] == "POST"]
    shot(page, "new-files")
    dialog.get_by_role("button", name="Save and allow the code").click()
    expect(dialog.get_by_role("heading", name="My check")).to_be_focused()
    made = [a for a in backend.asked if a[1] == "evaluations" and a[0] == "POST"][0][2]
    assert made["import"] == "i1" and made["allow_code"] is True and made["spec"]["targets"] == ["class"], made
    assert not [a for a in backend.asked if a[0] == "DELETE" and a[1].startswith("imports")], "a saved import is not deleted"
    dialog.get_by_role("button", name="New evaluation").click()
    dialog.get_by_role("button", name="Server").click()
    dialog.get_by_label("Name", exact=True).fill("Lab")
    dialog.get_by_label("Address of the server").fill("http://localhost:9000")
    dialog.get_by_label("Name of the key (optional)").fill("MY_SERVER_KEY")
    shot(page, "new-server")
    dialog.get_by_role("button", name="Save the evaluation").click()
    expect(dialog.get_by_role("heading", name="Lab", exact=True)).to_be_focused()
    made = [a for a in backend.asked if a[1] == "evaluations" and a[0] == "POST"][1][2]
    assert made == {"import": None, "allow_code": False, "spec": {"name": "Lab", "seconds": 600, "endpoint": {"url": "http://localhost:9000", "key_env": "MY_SERVER_KEY"}}}, made
    page.keyboard.press("Escape")
    expect(dialog).to_have_count(0)
    expect(opener).to_be_focused()
    page.locator(".language").select_option("ca")
    side.get_by_role("button", name="Avaluacions").click()
    expect(page.get_by_role("dialog", name="Avaluacions").locator(".evaluations li")).to_have_count(5)
    shot(page, "library-ca")


def card_and_export(page, expect):
    """The fields that let the network run, the known figure, and an export that leaves the data out unless asked."""
    backend = start(page, expect, known={"metric": "fdr", "label": "Detected faults", "value": 81.2, "split": "val", "measured": 81.2, "ok": True})
    backend.info["card"]["known"] = {"metric": "fdr", "value": 81.2, "split": "val"}
    page.reload()
    side = page.locator(".evaluation")
    expect(side).to_contain_text("It matches")
    export = page.locator(".top").get_by_role("button", name="Export")
    export.click()
    dialog = page.get_by_role("dialog", name="Export Original")
    box = dialog.get_by_label("Include the data of the evaluation (data.npz)")
    expect(box).not_to_be_checked()
    link = dialog.get_by_role("link", name="Download the package")
    assert "data=1" not in link.get_attribute("href")
    box.check()
    assert link.get_attribute("href").endswith("&data=1")
    shot(page, "export")
    page.keyboard.press("Escape")
    expect(export).to_be_focused()
    page.get_by_role("tab", name="Structure").click()
    page.get_by_role("button", name="Card").click()
    dialog = page.get_by_role("dialog", name="Card of ae")
    expect(dialog.get_by_label("Python interpreter (optional)")).to_have_count(0)
    expect(dialog.get_by_label("Value")).to_have_value("81.2")
    dialog.get_by_label("How the network is computed").select_option("python")
    dialog.get_by_label("Function that builds the network").fill("network.py:build")
    dialog.get_by_label("Shape of one input").fill("3, 32, 32")
    dialog.get_by_label("Python interpreter (optional)").fill("/opt/env/bin/python")
    dialog.get_by_label("Value").fill("82,5")
    dialog.get_by_label("Measured on").select_option("test")
    dialog.get_by_label("Shape of one input").scroll_into_view_if_needed()
    shot(page, "card")
    dialog.get_by_role("button", name="Save the card").click()
    expect(dialog).to_have_count(0)
    card = backend.calls("/card")[0][2]["card"]
    assert card["network"]["shape"] == [3, 32, 32] and card["network"]["python"] == "/opt/env/bin/python" and card["network"]["entry"] == "network.py:build", card
    assert card["known"] == {"metric": "fdr", "value": 82.5, "split": "test"}, card


def importing(page, expect):
    """A package with code: it is read before it is allowed."""
    backend = start(page, expect)
    page.get_by_role("button", name="Import a model").click()
    dialog = page.get_by_role("dialog", name="Import a model")
    expect(dialog).not_to_contain_text("not run or measured yet")
    dialog.locator("input[type=file]").first.set_input_files([{"name": "weights.pt", "mimeType": "application/octet-stream", "buffer": b"x"},
                                                              {"name": "network.py", "mimeType": "text/x-python", "buffer": b"x"}])
    expect(dialog.get_by_label("Contents of network.py")).to_contain_text("def build")
    expect(dialog).to_contain_text("It brings an evaluation, “FDD”, without data.")
    shot(page, "import-code")
    dialog.get_by_role("button", name="Save and allow the code").click()
    expect(dialog).to_have_count(0)
    assert backend.calls("imports/i1")[-1][2]["allow_code"] is True


def iteration(page, expect):
    """Metrics without limits take any target, and a version without figures is measured before the iteration is asked for."""
    provider = {"id": "claude", "label": "Claude", "local": False, "host": "api.anthropic.com", "error": None,
                "models": [{"id": "m", "name": "M", "price": None, "max_tokens": None, "context": None, "efforts": []}]}
    page.route("**/api/llm", lambda r: r.fulfill(json=[provider]))
    backend = start(page, expect)
    page.route("**/api/models/ae/preview", lambda r: (backend.asked.append(("POST", "/preview", r.request.post_data_json, {})),
                                                      r.fulfill(json={"id": "p", "local": False, "url": "https://api.anthropic.com/v1/messages", "request": {}})))
    backend.hold = False
    page.get_by_role("tab", name="Proposal").click()
    page.get_by_role("button", name="Automatic").click()
    page.get_by_label("Main metric").select_option("mse")
    target = page.get_by_label("Reconstruction error, maximum")
    assert not target.get_attribute("placeholder")
    target.fill("-3")
    page.get_by_role("button", name="Review and start").click()
    expect(page.locator(".preview")).to_be_visible()
    assert [c[1] for c in backend.asked if c[1].endswith(("/measure", "/preview"))] == ["/versions/original/measure", "/preview"], backend.asked
    assert backend.calls("/preview")[0][2]["auto"]["criteria"] == [{"metric": "mse", "target": -3}]


def main():
    from playwright.sync_api import expect, sync_playwright
    SHOTS.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        for width, height in ((1400, 900), (400, 850)):
            for review in (measuring, others, without_evaluation, blocked, library, card_and_export, importing, iteration):
                page = browser.new_page(viewport={"width": width, "height": height}, locale="en-US")
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                review(page, expect)
                assert not errors, errors
                page.close()
                print(f"{review.__name__} at {width} px: passed", flush=True)
        browser.close()
    print("All checks passed.")


if __name__ == "__main__":
    BASE = check_ui.BASE = sys.argv[1].rstrip("/")
    main()
