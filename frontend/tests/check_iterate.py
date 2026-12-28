"""Iterating with an LLM on a network that is measured, in a real browser against the real application: only the LLM is made up.

    python check_iterate.py [--width 1400] [--width 400] [--lang en] [--lang ca]

It writes the autoencoder of the guide in a temporary folder, and a copy of it measured slowly by an evaluation.py, starts a
server that answers as the OpenAI API does and the application (which serves frontend/dist, so build it first) on free ports,
and stops them at the end. Screenshots go to shots/ next to this file."""
import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

from check_real import ROOT, SHOTS, free_port, serving

sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend/scripts"))

import make_autoencoder  # noqa: E402

FAST, SLOW = make_autoencoder.NAME, "slow-autoencoder"
SLOW_PY = """import time

METRICS = [Metric("error", "Reconstruction error", better="min")]


def evaluate(net, data, ctx):
    for i in range(15):
        time.sleep(0.2)
        ctx.progress(i / 15)
    error = (net(data.x) - data.x).square().mean(1)
    return Result({"error": float(error.mean())}, examples=[{"id": i, "error": float(e)} for i, e in zip(data.ids, error)])


def describe(data, result, ctx):
    return f"DESCRIBED {len(data.ids)} examples."
"""
APP = """import sys
from pathlib import Path

import uvicorn

from weightspace.app import create_app
from weightspace.llm import LLM, load_providers

uvicorn.run(create_app(llm=LLM(load_providers(Path(sys.argv[1])))), port=int(sys.argv[2]))
"""


def make(data: Path) -> None:
    make_autoencoder.build(data)
    shutil.copytree(data / "models" / FAST, data / "models" / SLOW)
    card = data / "models" / SLOW / "model.toml"
    text = card.read_text("utf-8").split("[known]")[0].replace(f'evaluation = "{FAST}"', 'evaluation = "slow"')
    card.write_text(text.replace("Sensor autoencoder", "Slow autoencoder"), "utf-8")
    folder = data / "evaluations" / "slow"
    folder.mkdir()
    shutil.copy(data / "evaluations" / FAST / "data.npz", folder / "data.npz")
    (folder / "evaluation.toml").write_text('format = 1\nname = "Slow error"\ntask = "reconstruction"\ndata = "data.npz"\n', "utf-8")
    (folder / "evaluation.py").write_text(SLOW_PY, "utf-8")


def patches(data: Path) -> dict[str, list[str]]:
    """What the made up LLM proposes. `good` fits the last layer to the validation data by least squares, which lowers the error
    a lot, `some` goes a tenth of the way and `bad` removes the biases of that layer."""
    state = torch.load(data / "models" / FAST / "weights.pt", weights_only=True)
    arrays = np.load(data / "evaluations" / FAST / "data.npz")
    x = torch.from_numpy(arrays["x"][arrays["split"] == "val"]).double()
    h = x
    for layer in make_autoencoder.LAYERS[:-1]:
        h = torch.tanh(h @ state[f"{layer}.weight"].double().T + state[f"{layer}.bias"].double())
    last = make_autoencoder.LAYERS[-1]
    now = torch.cat([state[f"{last}.weight"], state[f"{last}.bias"][:, None]], 1).double()
    best = torch.linalg.lstsq(torch.cat([h, torch.ones(len(h), 1, dtype=torch.float64)], 1), x).solution.T

    def statements(share: float) -> list[str]:
        new = (now + share * (best - now)).clamp(-99, 99).tolist()
        return [*(f"{last}.weight[{i}, :] = [{', '.join(f'{v:.4f}' for v in row[:-1])}]" for i, row in enumerate(new)),
                f"{last}.bias[0:{len(new)}] = [{', '.join(f'{row[-1]:.4f}' for row in new)}]"]

    return {"some": statements(0.1), "good": statements(1.0), "bad": [f"{last}.bias[0:8] *= 0"]}


class FakeLLM(ThreadingHTTPServer):
    """Answers with the patches that the test queues, and keeps what it was sent."""

    def __init__(self, port: int):
        super().__init__(("127.0.0.1", port), Answering)
        self.queue: list[list[str]] = []
        self.asked: list[str] = []
        threading.Thread(target=self.serve_forever, daemon=True).start()


class Answering(BaseHTTPRequestHandler):
    def _send(self, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send({"data": [{"id": "made-up-model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.asked.append("\n".join(m["content"] for m in body["messages"]))
        edits = [{"statement": s, "reason": "Fits the last layer."} for s in self.server.queue.pop(0)]
        reply = {"summary": "A change of the last layer.", "edits": edits}
        self._send({"choices": [{"message": {"content": json.dumps(reply)}}], "usage": {"prompt_tokens": 100, "completion_tokens": 20}})

    def log_message(self, *args):
        pass


class Page:
    def __init__(self, page, expect, width: int, lang: str):
        self.page, self.expect, self.width, self.lang = page, expect, width, lang

    def say(self, en: str, ca: str) -> str:
        return ca if self.lang == "ca" else en

    def shot(self, name: str, full: bool = True) -> None:
        wide = self.page.evaluate("document.documentElement.scrollWidth - innerWidth")
        assert wide <= 0, f"{name} at {self.width} px in {self.lang}: the page is {wide} px too wide"
        if os.environ.get("TALL"):
            print(name, self.page.evaluate("""[document.documentElement.scrollHeight, innerHeight, [...document.querySelectorAll("*")].filter(e => e.getBoundingClientRect().bottom > innerHeight + 300 && getComputedStyle(e).position === "absolute").slice(0, 6).map(e => e.tagName + "." + e.className + " " + e.parentElement.tagName + "." + e.parentElement.className)]"""))
        self.page.screenshot(path=str(SHOTS / f"iterate-{name}-{self.width}-{self.lang}.png"), full_page=full)

    def open(self, name: str) -> None:
        self.page.locator(".top .model select").select_option(name)
        self.page.locator(".app .top .model select").wait_for()

    def ask(self, goal: str = "") -> None:
        self.page.locator("#goal").fill(goal)
        self.page.locator("form.ask > .actions button").click()


def path_of_the_user(u: Page, base: str, llm: FakeLLM, made: dict) -> None:
    page, expect, say = u.page, u.expect, u.say
    ask, preview, bar = page.locator("form.ask"), page.locator(".preview"), page.locator("footer.bar")
    panel = page.locator("aside.evaluation")
    page.goto(base)
    expect(panel.locator(".known")).to_be_visible()
    page.locator("select.language").select_option(u.lang)
    squared = say("Reconstruction error (squared)", "Error de reconstrucció (quadràtic)")
    expect(panel.locator(".known")).to_contain_text(squared)  # A name, before anything is measured.
    name = page.locator(".top .model select")
    room = name.evaluate("e => e.getBoundingClientRect().width")
    assert room >= (140 if u.width < 640 else 120), f"the name of the model is cut: {room} px"
    u.shot("1-unmeasured", full=False)

    # Automatic, before anything is measured: the metrics are not known yet.
    page.locator("#tab-patch").click()
    ask.locator(".segmented button").nth(1).click()
    expect(ask).to_contain_text(say("The metrics, and what this version gives now", "Les mètriques, i el que dona ara aquesta versió"))
    ask.locator(".segmented button").nth(0).click()

    # A round by hand: it measures first, and then shows what would be sent.
    llm.queue.append(made["some"])
    u.ask(say("Lower the reconstruction error", "Abaixa l'error de reconstrucció"))
    expect(preview).to_be_visible(timeout=60_000)
    said = preview.locator("p").first
    expect(said).to_contain_text(say("some examples of the exploration half of validation with their values", "alguns exemples de la meitat d'exploració de la validació amb els seus valors"))
    expect(said).to_contain_text(say("Nothing of the test set is included", "No hi va res de la prova"))
    u.shot("2-preview")
    preview.locator(".btn.primary").click()
    expect(page.locator(".changes tbody tr[data-op]")).to_have_count(9)
    sent = llm.asked[-1]
    # What was said to go: the card, the figures on all of validation, examples with their values and by group.
    for text in ("Inputs: inlet temperature", "Validation with the starting weights", "Some exploration examples", "x=(", "label=", "By group, exploration half"):
        assert text in sent, f"“{text}” was not sent"
    bar.locator(".btn.primary").click()
    expect(panel.locator(".summary.metrics")).to_contain_text(squared)
    expect(panel.locator(".summary.metrics")).to_contain_text(say("better", "millor"))
    u.shot("3-evaluated")
    bar.locator(".save button").click()
    expect(page.locator(".versions li")).to_have_count(2)
    expect(panel.locator(".measure")).to_contain_text(say("Measure again", "Torna a mesurar"), timeout=60_000)

    # The automatic iteration, from the saved version: the target starts a little better than what it gives.
    page.locator("#tab-patch").click()
    ask.locator(".segmented button").nth(1).click()
    target = ask.locator(".criterion input").first
    suggested = float(target.input_value().replace(",", "."))
    expect(ask.locator(".criterion > span.small").first).to_contain_text(say("now 0.0", "ara 0,0"))
    now = float(re.search(r"(0[.,]\d+)", ask.locator(".criterion > span.small").first.inner_text())[1].replace(",", "."))
    assert 0.9 * now < suggested < now, (suggested, now)
    llm.queue += [made["bad"], made["good"]]
    ask.locator(":scope > .actions button").click()
    expect(preview).to_be_visible()
    expect(preview).to_contain_text(say("every figure each one gave on validation", "totes les xifres que ha donat cadascuna"))
    u.shot("4-authorise")
    preview.locator(".btn.primary").click()
    run = page.locator("section.run")
    expect(run.locator(".run-head h3")).to_have_text(say("Iteration finished", "Iteració acabada"), timeout=60_000)
    expect(run).to_contain_text(say("The best is round 2", "La millor és la ronda 2"))
    expect(run.locator(".stats").first).to_contain_text(say(", met", ", es compleix"))
    expect(run).to_contain_text(say("whose figures the LLM has seen", "l'LLM n'ha vist les xifres"))
    assert "lower is better: worse" in llm.asked[-1], "the second request says what the first patch did"
    expect(panel.locator(".summary.metrics")).to_contain_text(say("better", "millor"))
    u.shot("5-finished")

    # A slow evaluation of the user's: cancel, ask again, and reload half way.
    u.open(SLOW)
    page.locator("#tab-patch").click()
    ask.locator(".segmented button").nth(0).click()
    u.ask("x")
    measuring = ask.locator(".measure")
    expect(measuring.locator("progress")).to_be_visible()
    u.shot("6-measuring")
    measuring.locator("button").click()
    expect(page.locator("#ask-error")).to_contain_text(say("nothing was asked of the LLM", "no s'ha demanat res a l'LLM"))
    u.ask("x")
    expect(measuring.locator("progress")).to_be_visible()
    asked = len(llm.asked)
    page.reload()
    u.open(SLOW)
    expect(panel.locator(".measure progress")).to_be_visible()  # Followed without pressing anything.
    u.shot("7-reloaded")
    expect(panel.locator(".summary.metrics")).to_contain_text("Reconstruction error", timeout=60_000)
    assert len(llm.asked) == asked
    page.locator("#tab-patch").click()
    u.ask("x")
    expect(preview).to_contain_text("DESCRIBED")
    expect(preview.locator("p").first).to_contain_text("describe")
    u.shot("8-described")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--width", type=int, action="append")
    parser.add_argument("--lang", choices=("en", "ca"), action="append")
    args = parser.parse_args()
    from playwright.sync_api import expect, sync_playwright
    assert (ROOT / "frontend" / "dist" / "index.html").is_file(), "Build the interface first: npm run build"
    SHOTS.mkdir(exist_ok=True)
    expect.set_options(timeout=15_000)
    for width, lang in [(w, x) for w in args.width or (1400, 400) for x in args.lang or ("en", "ca")]:
        temporary = Path(tempfile.mkdtemp(prefix="weightspace-iterate-"))
        llm = None
        try:
            make(temporary / "data")
            made = patches(temporary / "data")
            llm = FakeLLM(free_port())
            port = free_port()
            # The same server under an address that counts as outside the computer, so that the request is shown before it goes.
            providers = [{"id": "cloud", "label": "Made up", "kind": "openai", "base_url": f"http://0.0.0.0:{llm.server_port}/v1"}]
            (temporary / "llm.json").write_text(json.dumps(providers), "utf-8")
            env = {k: v for k, v in os.environ.items() if k.lower() not in ("http_proxy", "https_proxy", "all_proxy")}
            env["WEIGHTSPACE_DATA"] = str(temporary / "data")
            application = [sys.executable, "-c", APP, str(temporary / "llm.json"), str(port)]
            base = f"http://localhost:{port}"
            with serving(application, f"{base}/api/version", temporary / "app.log", cwd=ROOT / "backend", env=env), sync_playwright() as p:
                browser = p.chromium.launch(channel="chrome")
                page = browser.new_page(viewport={"width": width, "height": 900 if width > 640 else 850}, locale="en-US")
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.on("console", lambda m: m.type == "error" and errors.append(f"{m.text} {m.location.get('url', '')}"))
                try:
                    path_of_the_user(Page(page, expect, width, lang), base, llm, made)
                except BaseException:
                    page.screenshot(path=str(SHOTS / f"iterate-failed-{width}-{lang}.png"), full_page=True)
                    print("Console:", errors, file=sys.stderr)
                    print((temporary / "app.log").read_text("utf-8")[-4000:], file=sys.stderr)
                    raise
                assert not errors, errors
                browser.close()
            print(f"Checks at {width} px in {lang} passed.")
        finally:
            if llm:
                llm.shutdown()
                llm.server_close()
            shutil.rmtree(temporary, ignore_errors=True)


if __name__ == "__main__":
    main()
