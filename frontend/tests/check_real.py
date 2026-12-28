"""The whole path of measuring any network, in a real browser against the real application: nothing is made up.

    python check_real.py [--width 1400] [--width 400]

It writes small models and data with PyTorch in a temporary folder, starts the application (which serves frontend/dist, so build
it first) and the example evaluation server on free ports, and stops them at the end. No LLM is needed. Screenshots go to
shots/ next to this file."""
import argparse
import contextlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SHOTS = Path(__file__).parent / "shots"
AE_PARAMS = ("enc1", "enc2", "dec1", "dec2")

NETWORK_PY = """from torch import nn


def build():
    return nn.Sequential(nn.Conv2d(1, 4, 3), nn.ReLU(), nn.Flatten(), nn.Linear(144, 3))
"""
EVALUATION_PY = """METRICS = [Metric("spread", "Spread", better="min"), Metric("top", "Largest output", better="max")]


def evaluate(net, data, ctx):
    out = net(data.x)
    ctx.progress(0.5)
    return {"spread": float(out.std()), "top": float(out.abs().max())}
"""
FAILING_PY = EVALUATION_PY.replace('    ctx.progress(0.5)\n', '    raise ValueError("the scores are not ready")\n')
ENDLESS_PY = EVALUATION_PY.replace('    ctx.progress(0.5)\n', '    while True:\n        ctx.progress(0.3)\n')


# The files.

def make_files(folder: Path) -> dict:
    """Models and data as a user would have them, and the figure the user "knows" of the autoencoder."""
    torch.manual_seed(1)
    nn = torch.nn
    # An autoencoder with tanh, which nothing in the file says.
    basis = torch.randn(2, 6)
    data = lambda n: torch.tanh(torch.randn(n, 2) @ basis) * 0.8 + torch.randn(n, 6) * 0.05
    train = data(600)
    ae = nn.Sequential(nn.Linear(6, 4), nn.Tanh(), nn.Linear(4, 2), nn.Tanh(), nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 6))
    fit(ae, train, train, nn.MSELoss(), 300)
    state = {f"{name}.{kind}": getattr(ae[i], kind).detach().clone() for name, i in zip(AE_PARAMS, (0, 2, 4, 6)) for kind in ("weight", "bias")}
    torch.save(state, folder / "autoencoder.pt")
    val, test = data(120), data(80)
    np.savez(folder / "signals.npz", x_val=val.numpy(), x_test=test.numpy(),
             group_val=np.repeat(np.arange(12), 10), group_test=np.repeat(np.arange(20, 28), 10))
    with torch.no_grad():
        known = float(((ae(val) - val) ** 2).mean())

    # A 2D classifier saved as a plain state_dict.
    points = lambda n: torch.rand(n, 2) * 2 - 1
    label = lambda p: ((p[:, 0] ** 2 + p[:, 1] ** 2) < 0.5).long()
    x = points(500)
    clf = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))
    fit(clf, x, label(x).float()[:, None], nn.BCEWithLogitsLoss(), 250)
    torch.save(clf.state_dict(), folder / "circle.pt")
    xv, xt = points(200), points(100)
    np.savez(folder / "circle.npz", x_val=xv.numpy(), y_val=label(xv).numpy(), x_test=xt.numpy(), y_test=label(xt).numpy())

    # A regression, with its data in a .csv.
    w = torch.tensor([1.5, -2.0, 0.5])
    x = torch.randn(400, 3)
    reg = nn.Sequential(nn.Linear(3, 5), nn.ReLU(), nn.Linear(5, 1))
    fit(reg, x, (x @ w)[:, None], nn.MSELoss(), 250)
    torch.save(reg.state_dict(), folder / "price.pt")
    x = torch.randn(150, 3)
    y = x @ w + torch.randn(150) * 0.1
    rows = [f"{a:.5f},{b:.5f},{c:.5f},{t:.5f},{'val' if i < 100 else 'test'}" for i, ((a, b, c), t) in enumerate(zip(x.tolist(), y.tolist()))]
    (folder / "houses.csv").write_text("\n".join(["area,age,rooms,price,split", *rows]) + "\n", encoding="utf-8")

    # A small CNN with its code, as a package.
    cnn = nn.Sequential(nn.Conv2d(1, 4, 3), nn.ReLU(), nn.Flatten(), nn.Linear(144, 3))
    torch.save(cnn.state_dict(), folder / "cnn.pt")
    toml = 'name = "digits"\ntask = "classification"\n\n[network]\nkind = "python"\nentry = "network.py:build"\nshape = [1, 8, 8]\n'
    with zipfile.ZipFile(folder / "digits.zip", "w") as z:
        z.writestr("model.toml", toml)
        z.writestr("network.py", NETWORK_PY)
        z.write(folder / "cnn.pt", "weights.pt")

    for name, code in (("good", EVALUATION_PY), ("failing", FAILING_PY), ("endless", ENDLESS_PY)):
        (folder / name).mkdir()
        (folder / name / "evaluation.py").write_text(code, encoding="utf-8")
    (folder / "outside.json").write_text(json.dumps({"name": "My script", "results": {"val": {"metrics": {"mse": 0.123}}, "test": {"metrics": {"mse": 0.156}}}}), "utf-8")
    return {"known": known}


def fit(net, x, y, loss, steps):
    opt = torch.optim.Adam(net.parameters(), lr=0.03)
    for _ in range(steps):
        opt.zero_grad()
        loss(net(x), y).backward()
        opt.step()


# The servers.

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def serving(command: list, url: str, log: Path, **more):
    with open(log, "w", encoding="utf-8") as out:
        process = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, **more)
        try:
            for _ in range(300):
                if process.poll() is not None:
                    raise RuntimeError(f"{command} ended:\n{log.read_text('utf-8')}")
                try:
                    urlopen(url, timeout=2).close()
                    break
                except OSError:
                    time.sleep(0.2)
            else:
                raise RuntimeError(f"{url} does not answer:\n{log.read_text('utf-8')}")
            yield
        finally:
            process.terminate()
            try:
                process.wait(20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


# The browser.

class User:
    def __init__(self, page, expect, width: int, files: Path):
        self.page, self.expect, self.width, self.files = page, expect, width, files

    def shot(self, name: str):
        """A screenshot, after checking that nothing sticks out of the page or of the open dialog."""
        self.page.wait_for_timeout(300)
        wide = self.page.evaluate("""() => { const d = document.querySelector('dialog[open]')
            return [document.documentElement.scrollWidth - innerWidth, d ? d.scrollWidth - d.clientWidth : 0] }""")
        assert max(wide) <= 0, (name, self.width, "sticks out sideways", wide)
        inside = self.page.evaluate("""() => [...document.querySelectorAll('.evaluation, .side, .top, footer.bar')]
            .filter(e => e.scrollWidth > e.clientWidth).map(e => e.className || e.tagName)""")
        assert not inside, (name, self.width, "sticks out of its column", inside)
        squeezed = self.page.evaluate("""() => [...document.querySelectorAll('.btn svg')]
            .filter(s => s.checkVisibility() && s.getBoundingClientRect().width < 13).map(s => s.parentElement.textContent)""")
        assert not squeezed, (name, self.width, "squeezed icons", squeezed)
        primary = self.page.evaluate("""() => { const d = document.querySelector('dialog[open]')
            return [...(d || document).querySelectorAll('.btn.primary')].filter(b => b.checkVisibility()).map(b => b.textContent) }""")
        assert len(primary) <= 1, (name, "two primary buttons", primary)
        self.page.screenshot(path=str(SHOTS / f"real-{name}-{self.width}.png"), full_page=not self.page.locator("dialog[open]").count())

    def focus_kept(self, where: str):
        self.page.wait_for_timeout(150)
        assert self.page.evaluate("document.activeElement !== document.body"), (where, "the focus was lost")

    def dialog(self):
        return self.page.locator("dialog[open]")

    def bar(self):
        return self.page.locator("footer.bar")

    def aside(self):
        return self.page.locator("aside.evaluation")

    def tab(self, name: str):
        self.page.get_by_role("tab", name=re.compile(f"^{name}")).click()

    def sidebar(self):
        toggle = self.page.locator(".side-toggle")
        if toggle.is_visible() and toggle.get_attribute("aria-expanded") == "false":
            toggle.click()

    def model(self, name: str):
        self.page.locator(".top .model select").select_option(name)
        self.expect(self.page.locator(".top .model select")).to_have_value(name)
        self.expect(self.page.locator(".current")).to_have_count(1)

    def version(self, name: str):
        self.sidebar()
        self.page.locator(".versions button", has=self.page.locator(".vname", has_text=re.compile(f"^{re.escape(name)}$"))).click()
        self.expect(self.page.locator(".current")).to_contain_text(name)

    def import_model(self, name: str, paths: list, before_saving=None):
        button = self.page.locator("button.import, main.welcome button[aria-haspopup=dialog]").first
        button.click()
        d = self.dialog()
        d.locator("input[type=file]").first.set_input_files([str(p) for p in paths])
        self.expect(d.locator("input[maxlength='80']")).to_be_focused(timeout=30_000)
        d.locator("input[maxlength='80']").fill(name)
        if before_saving:
            before_saving(d)
        d.locator(".sheet-bar .btn.primary").click()
        self.expect(d).to_have_count(0, timeout=30_000)
        self.expect(self.page.locator(".top .model select")).to_have_value(name, timeout=30_000)
        self.focus_kept("after importing")

    def new_evaluation(self, name: str, paths: list, fill=None, shot=None):
        """From the panel: the dialog of evaluations, a new one with its files, saved and chosen for the open model."""
        self.open_evaluations()
        d = self.dialog()
        d.get_by_role("button", name="New evaluation").click()
        d.locator("input[type=file]").set_input_files([str(p) for p in paths])
        self.expect(d.get_by_label("Name", exact=True)).to_be_visible(timeout=30_000)
        d.get_by_label("Name", exact=True).fill(name)
        if fill:
            fill(d)
        if shot:
            self.shot(shot)
        d.locator(".actions .btn.primary").click()
        self.expect(d.get_by_role("heading", name=name)).to_be_focused(timeout=30_000)

    def open_evaluations(self):
        self.page.get_by_role("button", name=re.compile("^(Evaluations|Choose an evaluation)$")).first.click()
        self.expect(self.dialog().get_by_role("button", name="New evaluation")).to_be_visible()

    def use(self, name: str):
        self.dialog().get_by_role("button", name=f"Use {name} for this model").click()
        self.expect(self.dialog()).to_have_count(0, timeout=30_000)
        self.expect(self.aside().locator(".eval-with")).to_contain_text(name)
        self.focus_kept(f"after choosing {name}")

    def unmeasured(self):
        """The notice of a version without results."""
        return self.aside().locator("p > strong", has_text=re.compile("^Not measured$"))

    def stop_using(self):
        self.open_evaluations()
        self.dialog().get_by_role("button", name="Stop using it").click()
        self.expect(self.dialog()).to_have_count(0, timeout=30_000)
        self.focus_kept("after stopping using an evaluation")

    def measure(self):
        self.aside().locator(".measure button").filter(has_text=re.compile("Measure|Try again|Torna|Mesura")).first.click()
        self.expect(self.aside().locator(".measure progress")).to_have_count(0, timeout=90_000)

    def edit(self, layer: str, value: str):
        """One weight by hand, the first of the first row."""
        self.tab("Structure")
        self.sidebar()
        self.page.get_by_role("navigation", name="Model layers").get_by_role("button", name=re.compile(f"Matrix.*{layer}|{layer}.*matrix", re.I)).first.click()
        cell = self.page.locator(".matrix table").first.locator("tbody tr").first.locator("td").first
        cell.dblclick()
        cell.locator("input").fill(value)
        cell.locator("input").press("Enter")
        self.expect(cell).to_contain_text(value)

    def evaluate(self):
        self.bar().get_by_role("button", name=re.compile("^Evaluate")).click()
        self.expect(self.bar().get_by_role("progressbar")).to_have_count(0, timeout=90_000)
        self.expect(self.bar().get_by_role("alert")).to_have_count(0)

    def save(self, name: str):
        self.bar().get_by_label("Version name").fill(name)
        self.bar().get_by_role("button", name=re.compile("^Save the version")).click()
        self.expect(self.bar()).to_contain_text(f"{name} saved", timeout=60_000)
        self.focus_kept("after saving a version")


def path_of_the_user(u: User, base: str, server: str, known: float):
    page, expect, f = u.page, u.expect, u.files
    page.goto(base)
    page.get_by_role("button", name="Open the example MLP").click()
    expect(page.locator("svg.net")).to_be_visible()
    example = u.aside().inner_text()
    u.shot("example")

    # The autoencoder, with a figure that is known of it, and ReLU where it has tanh.
    def with_known(d):
        u.shot("import-ae")
        d.get_by_label("Metric", exact=True).fill("mse")
        d.get_by_label("Value", exact=True).fill(f"{known:.6f}")

    u.import_model("signals-ae", [f / "autoencoder.pt"], with_known)
    u.shot("ae-imported")
    u.new_evaluation("Signals", [f / "signals.npz"], lambda d: d.get_by_label("Task").select_option("reconstruction"), shot="eval-new")
    u.shot("eval-list")
    u.use("Signals")
    u.shot("ae-not-measured")
    u.measure()
    expect(u.aside().locator(".known")).to_contain_text("does not match", timeout=30_000)
    u.shot("ae-known-wrong")
    u.aside().get_by_role("button", name="Review the card").first.click()
    d = u.dialog()
    for layer, activation in (("enc1", "tanh"), ("enc2", "tanh"), ("dec1", "tanh"), ("dec2", "")):
        d.get_by_label(f"Activation of {layer}").fill(activation)
    u.shot("card")
    d.get_by_role("button", name="Save the card").click()
    expect(d).to_have_count(0, timeout=30_000)
    expect(u.unmeasured()).to_have_count(1)
    u.focus_kept("after saving the card")
    u.shot("ae-old-apart")
    u.measure()
    expect(u.aside().locator(".known")).to_contain_text("It matches", timeout=30_000)
    u.focus_kept("after measuring")
    u.shot("ae-measured")

    # A neuron on an example.
    u.edit("enc1", "1.5")
    page.locator("details.example summary").first.click()
    expect(page.locator(".neuron-value")).to_be_visible(timeout=30_000)
    page.locator("details.example").get_by_role("button", name="Next example").click()
    expect(page.locator(".neuron-value")).to_be_visible(timeout=30_000)
    u.shot("neuron")

    # A patch: evaluated, saved, and the test measured afterwards.
    u.evaluate()
    u.shot("patch-evaluated")
    page.reload()  # The draft is kept, not its evaluation.
    u.model("signals-ae")
    expect(u.bar()).to_contain_text("1 of 1 change ticked")
    u.evaluate()
    u.save("Bigger weight")
    expect(u.aside()).not_to_contain_text("not measured", timeout=60_000)
    u.shot("saved")
    u.aside().get_by_label("Compare with").select_option(label="Original")
    u.shot("compare")

    # Another evaluation: what was measured before is kept apart.
    u.new_evaluation("Signals with alarm", [f / "signals.npz"], lambda d: (d.get_by_label("Task").select_option("reconstruction"),
                                                                        d.get_by_label("Threshold (optional)").fill("0,05")))
    u.use("Signals with alarm")
    expect(u.unmeasured()).to_have_count(1)
    select = u.aside().get_by_label("Measured with")
    old = [o for o in select.locator("option").all_inner_texts() if o.startswith("Earlier")]
    assert old, select.locator("option").all_inner_texts()
    select.select_option(label=old[0])
    u.shot("earlier")
    select.select_option("")
    u.measure()
    expect(u.unmeasured()).to_have_count(0)
    u.shot("measured-again")

    # A result from outside.
    add = u.aside().get_by_role("button", name="Add results measured outside")
    add.click()
    d = u.dialog()
    d.locator("input[type=file]").set_input_files(str(f / "outside.json"))
    expect(d.get_by_label("Name", exact=True)).to_have_value("My script")
    u.shot("outside-dialog")
    d.get_by_role("button", name="Add the results").click()
    expect(d).to_have_count(0, timeout=30_000)
    expect(u.aside()).to_contain_text("0.123")
    u.focus_kept("after adding outside results")
    u.shot("outside")
    u.aside().get_by_role("button", name="Delete these results").click()
    u.aside().get_by_role("button", name="Delete them").click()
    expect(u.aside()).not_to_contain_text("0.123")
    u.focus_kept("after deleting outside results")

    # The classifier: confusion and boundary.
    u.import_model("circle", [f / "circle.pt"])
    u.new_evaluation("Circle", [f / "circle.npz"], lambda d: d.get_by_label("Task").select_option("classification"))
    u.use("Circle")
    u.measure()
    expect(u.aside()).to_contain_text("Boundar", timeout=30_000)
    u.shot("classifier")

    # A regression from a .csv.
    u.import_model("price", [f / "price.pt"])
    u.new_evaluation("Houses", [f / "houses.csv"], lambda d: (d.get_by_label("Task").select_option("regression"),
                                                           d.get_by_label("Target columns").fill("price")), shot="eval-csv")
    u.use("Houses")
    u.measure()
    expect(u.aside()).to_contain_text("R²", timeout=30_000)
    u.shot("regression")

    # A package with code: it is shown, with a warning, before it is allowed.
    def read_code(d):
        expect(d).to_contain_text("This code will run on your computer")
        expect(d).to_contain_text("def build()")
        expect(d.locator(".sheet-bar .btn.primary")).to_have_text("Save and allow the code")
        d.locator(".code").first.scroll_into_view_if_needed()
        u.shot("code-warning")

    u.import_model("digits", [f / "digits.zip"], read_code)
    u.shot("cnn")
    # With code of the user: one that fails, and one that never ends.
    for name, folder in (("Failing", "failing"), ("Endless", "endless"), ("Spread", "good")):
        u.new_evaluation(name, [f / folder / "evaluation.py", f / "digits.npz"], shot="eval-code" if folder == "failing" else None)
        if folder == "good":
            break
        u.use(name)
        u.aside().locator(".measure button").filter(has_text="Measure").first.click()
        if folder == "endless":
            expect(u.aside().locator(".measure progress")).to_be_visible()
            page.wait_for_timeout(2500)
            u.shot("endless")
            page.reload()  # The measurement goes on in the application, or ends: either way the page recovers.
            u.model("digits")
            if u.aside().locator(".measure progress").count() == 0:
                u.aside().locator(".measure button").filter(has_text="Measure").first.click()
            u.aside().locator(".measure").get_by_role("button", name="Cancel").click()
            expect(u.aside().locator(".measure progress")).to_have_count(0, timeout=60_000)
            expect(u.aside()).to_contain_text("cancel")
            u.focus_kept("after cancelling")
            u.shot("cancelled")
        else:
            expect(u.aside()).to_contain_text("the scores are not ready", timeout=60_000)
            u.shot("failing")
        u.stop_using()
    u.use("Spread")
    u.measure()
    expect(u.aside()).to_contain_text("Largest output", timeout=60_000)
    u.shot("cnn-measured")

    # An evaluation server.
    u.model("signals-ae")
    u.version("Original")
    u.open_evaluations()
    d = u.dialog()
    d.get_by_role("button", name="New evaluation").click()
    d.get_by_role("button", name="Server").click()
    d.get_by_label("Name", exact=True).fill("Signals server")
    d.get_by_label("Address of the server").fill(server)
    u.shot("eval-server")
    d.locator(".actions .btn.primary").click()
    expect(d.get_by_role("heading", name="Signals server")).to_be_focused(timeout=30_000)
    u.use("Signals server")
    u.measure()
    expect(u.aside()).to_contain_text("MSE", timeout=60_000)
    expect(u.aside().locator(".measure [role=alert]")).to_have_count(0)
    u.shot("server")

    # Without an evaluation: how much the output changes.
    u.stop_using()
    u.edit("enc1", "2.5")
    u.aside().get_by_role("button", name="See how much the output changes").click()
    expect(u.aside()).to_contain_text("generated", timeout=60_000)
    u.shot("output-change")
    u.bar().get_by_role("button", name="Discard").click()
    u.open_evaluations()
    u.use("Signals")

    # Export with and without data, and import it again.
    u.version("Bigger weight")
    packages = []
    for data in (False, True):
        page.locator("header.top button", has_text="Export").click()
        d = u.dialog()
        check = d.get_by_label(re.compile("Include the data"))
        expect(check).to_be_visible()
        if data:
            check.check()
        else:
            u.shot("export")
        with page.expect_download() as got:
            d.get_by_role("link", name="Download the package").click()
        packages.append(f / f"export-{int(data)}.zip")
        got.value.save_as(packages[-1])
        expect(u.dialog()).to_have_count(0)
    assert [any(n.endswith(".npz") for n in zipfile.ZipFile(p).namelist()) for p in packages] == [False, True]
    for k, package in enumerate(packages):
        u.import_model(f"again-{k}", [package])
        if k:
            u.measure()
            expect(u.aside().locator(".measure [role=alert]")).to_have_count(0)
            expect(u.unmeasured()).to_have_count(0)
        u.shot(f"again-{k}")

    # In Catalan, and after reloading the page.
    u.model("signals-ae")
    page.locator(".language").select_option("ca")
    expect(u.aside()).to_contain_text("Avaluació")
    page.reload()
    u.model("signals-ae")
    u.version("Bigger weight")
    u.shot("ca")
    u.tab("Matriu")
    page.locator("details.example summary").first.click()
    expect(page.locator(".neuron-value")).to_be_visible(timeout=30_000)
    u.shot("ca-neuron")
    page.get_by_role("button", name="Avaluacions").click()
    expect(u.dialog().get_by_role("button", name="Avaluació nova")).to_be_visible()
    u.shot("ca-evaluations")
    page.keyboard.press("Escape")
    u.tab("Estructura")
    page.get_by_role("button", name="Fitxa", exact=True).click()
    u.shot("ca-card")
    page.keyboard.press("Escape")
    u.model("digits")
    u.shot("ca-cnn")
    page.locator(".language").select_option("en")

    # The example has not been touched.
    u.model("mlp-2d")
    u.tab("Structure")
    expect(u.aside()).to_contain_text("Correct")
    assert u.aside().inner_text() == example, (example, u.aside().inner_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--width", type=int, action="append")
    parser.add_argument("--keep", action="store_true", help="keep the temporary folder, to look at it")
    args = parser.parse_args()
    from playwright.sync_api import expect, sync_playwright
    assert (ROOT / "frontend" / "dist" / "index.html").is_file(), "Build the interface first: npm run build"
    SHOTS.mkdir(exist_ok=True)
    expect.set_options(timeout=15_000)
    for width in args.width or (1400, 400):
        temporary = Path(tempfile.mkdtemp(prefix="weightspace-real-"))
        try:
            files = temporary / "files"
            files.mkdir()
            made = make_files(files)
            np.savez(files / "digits.npz", x_val=torch.randn(40, 1, 8, 8).numpy(), x_test=torch.randn(20, 1, 8, 8).numpy())
            port, other = free_port(), free_port()
            base, server = f"http://localhost:{port}", f"http://localhost:{other}"
            env = {**os.environ, "WEIGHTSPACE_DATA": str(temporary / "data")}
            measuring = [sys.executable, str(ROOT / "backend/scripts/evaluation_server.py"), "--data", str(files / "signals.npz"),
                         "--activations", "tanh,tanh,tanh,identity", "--model", str(files / "autoencoder.pt"), "--port", str(other)]
            application = [sys.executable, "-m", "uvicorn", "--factory", "weightspace.app:create_app", "--port", str(port)]
            with serving(measuring, f"{server}/info", temporary / "server.log"), \
                    serving(application, f"{base}/api/version", temporary / "app.log", cwd=ROOT / "backend", env=env), sync_playwright() as p:
                browser = p.chromium.launch(channel="chrome")
                page = browser.new_page(viewport={"width": width, "height": 900 if width > 640 else 850}, locale="en-US", accept_downloads=True)
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.on("console", lambda m: m.type == "error" and errors.append(f"{m.text} {m.location.get('url', '')}"))
                try:
                    path_of_the_user(User(page, expect, width, files), base, server, made["known"])
                except BaseException:
                    page.screenshot(path=str(SHOTS / f"real-failed-{width}.png"), full_page=True)
                    print("Console:", errors, file=sys.stderr)
                    print((temporary / "app.log").read_text("utf-8")[-4000:], file=sys.stderr)
                    raise
                assert not errors, errors
                browser.close()
            print(f"Checks at {width} px passed.")
        finally:
            if args.keep:
                print(temporary)
            else:
                shutil.rmtree(temporary, ignore_errors=True)


if __name__ == "__main__":
    main()
