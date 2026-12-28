"""The trial with a real LLM on the broken models: does it get the lost points back, and does it find the damage?
Two arms, each one automatic round of the app: "full" sends every weight and allows no queries; "tools" sends figures
of the network and lets the LLM query and try before proposing.

    python backend/scripts/llm_trial.py --estimate          # sizes and input prices; nothing is sent
    python backend/scripts/llm_trial.py --count             # exact input tokens (free, but sends the requests)
    python backend/scripts/llm_trial.py --max-usd 20        # spends money, never more than that
    python backend/scripts/llm_trial.py --max-usd 20 --protocol mine    # with the protocol in data/protocols/mine

It reads the key from `.secrets`, writes to data/trial/results and can be run again: finished rounds are kept, for each
model, effort and protocol. A protocol that is edited counts as another one, and one that allows no queries, or always
needs them, only runs the arm it can. The cap counts everything spent in that folder.
The test half that is reported as "test" never reaches the LLM. In "full", as in the app, the LLM sees all of
validation, so there "confirm" is not unseen; in "tools" it is.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weightspace.adapters import load_model  # noqa: E402
from weightspace.library import DEFAULT, Library, stamp  # noqa: E402
from weightspace.llm import CONTEXT, DEFAULTS, LLM, MAX_CHANGES, MAX_TOKENS, Failure, load_providers, price_of  # noqa: E402
from weightspace.problem import Problem  # noqa: E402
from weightspace.results import summary  # noqa: E402
from weightspace.rounds import Run  # noqa: E402
from weightspace.store import Workspace, drain, resolve  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("full", "tools")
TOOLS = {"queries": 20, "trials": 5, "threshold": 50_000}
SPLITS = {"test": ("test", None), "confirm": ("val", "confirm")}


# Claude Haiku 5.5 has a higher price for prompts over 100,000 tokens (checked on 2026-12-26). The requests with every
# weight are over it, so the cap counts the higher one for all: what is reported is then at most what is billed.
LONG_PRICES = {"claude-haiku-5-5": {"input": 0.5, "output": 2.5}}


def price(model: str) -> dict[str, float] | None:
    return LONG_PRICES.get(model) or price_of(model)


# ---- measures

def zone_mask(state: dict, zone: dict) -> torch.Tensor:
    mask = torch.zeros(state[zone["param"]].shape, dtype=torch.bool)
    rows = slice(*zone["rows"])
    if zone["cols"] is None:
        mask[rows] = True
    else:
        mask[rows, slice(*zone["cols"])] = True
    return mask


def zone_hits(base: dict, new: dict, zone: dict) -> dict[str, Any]:
    """How much of what changed is in the damaged zone, and how much of the zone changed."""
    inside = zone_mask(base, zone)
    changed = sum(int((new[k] != base[k]).sum()) for k in base)
    hit = int(((new[zone["param"]] != base[zone["param"]]) & inside).sum())
    return {"changed": changed, "precision": hit / changed if changed else None, "recall": hit / int(inside.sum())}


def random_control(base: dict, new: dict, seed: int) -> dict:
    """The same changes, on as many weights of the same parameters, chosen at random."""
    g = torch.Generator().manual_seed(seed)
    out = {k: v.clone() for k, v in base.items()}
    for name, old in base.items():
        delta = (new[name] - old)[new[name] != old]
        if len(delta):
            flat = out[name].reshape(-1)
            flat[torch.randperm(flat.numel(), generator=g)[:len(delta)]] += delta
    return out


def measure(w: Workspace, state: dict) -> dict[str, int | None]:
    out = {}
    for label, (split, part) in SPLITS.items():
        try:
            out[label] = summary(drain(w.adapter.evaluate(state, split, **({"part": part} if part else {}))))["examples"]["ok"]
        except Problem:  # Values that are not finite.
            out[label] = None
    return out


# ---- one round

def provider_of(llm: LLM) -> dict:
    return llm.get("claude")


def protocol_of(library: Library | None, id: str) -> Any:
    try:
        return (library or Library(ROOT / "data" / "protocols")).load(id)
    except Problem as e:
        raise SystemExit(e.en) from None


def label(protocol: Any) -> str:
    """Tells an edited protocol from what it was. The default one has no mark, like the results from before protocols."""
    return DEFAULT if protocol.id == DEFAULT else f"{protocol.id} {stamp(protocol)['sha256'][:8]}"


def arms_of(protocol: Any) -> tuple[str, ...]:
    return {"no": ("full",), "always": ("tools",)}.get(protocol.tools, ARMS)


def make_run(out: Path, results: Path, llm: LLM, protocol: Any, name: str, arm: str, model: str, effort: str | None,
             context: int, usd: float | None) -> tuple[Workspace, Run]:
    w = Workspace(out / "models" / f"{name}.pt", results / "versions")

    def record(spec, text, reply, summary="", error=None, results_=(), steps=()):
        results.joinpath("proposals").mkdir(parents=True, exist_ok=True)
        r = {"model_name": name, "arm": arm, "model": model, "protocol": stamp(protocol), "sent": text, "reply": reply, "summary": summary,
             "error": error, "results": list(results_), "steps": list(steps)}
        (results / "proposals" / f"{uuid.uuid4().hex}.json").write_text(json.dumps(r, ensure_ascii=False), "utf-8")
        return {"summary": summary, "error": error}

    # As in the app: only statements are counted, and the protocol may allow fewer.
    counted = protocol.reads == "statements" and not (protocol.code and "reply" in protocol.hooks)
    most = min(MAX_CHANGES, protocol.limits.statements or MAX_CHANGES) if counted else None
    spec = {"mode": "weights", "protocol": protocol, "name": name, "base": "original", "provider": provider_of(llm), "model": model,
            "effort": effort, "goal": "", "max_tokens": None, "max_changes": most, "context": context,
            "tools": TOOLS if arm == "tools" else None, "criteria": [{"metric": "accuracy", "target": 100}],
            "limits": {"rounds": 1, "seconds": None, "usd": usd, "stalled": None, "invalid": None, "errors": 2, "wait": 1800},
            "price": price(model), "chain": [], "start": None, "excluded": [], "history": []}
    return w, Run(w, llm, spec, lambda e, best: uuid.uuid4().hex, record)


def one(out: Path, results: Path, llm: LLM, protocol: Any, name: str, arm: str, attempt: int, model: str, effort: str | None,
        context: int, usd: float, answers: dict) -> dict | None:
    """Runs and measures one round. None if what is left does not pay for a whole one."""
    try:
        w, run = make_run(out, results, llm, protocol, name, arm, model, effort, context, usd)
    except Problem as e:
        if e.en.startswith("The cost limit"):
            return None
        raise SystemExit(e.en) from None
    body = run.first[1]
    if body["max_tokens"] < MAX_TOKENS:  # A reply cut for lack of money would not be a fair measure.
        return None
    sent = {"body": body}
    fit = run.fit

    def remember(user):
        sent["body"] = fit(user) or sent["body"]
        return fit(user)

    run.fit = remember
    error, risk, aborted, started = None, 0.0, False, time.monotonic()

    def worst() -> float:
        return run.input_cost(sent["body"]) + sent["body"]["max_tokens"] * run.spec["price"]["output"] / 1e6

    def row() -> dict:
        r = {"name": name, "arm": arm, "attempt": attempt, "model": model, "effort": effort, "protocol": label(protocol), "error": error,
             "aborted": aborted, "seconds": round(time.monotonic() - started), "tokens": dict(run.tokens),
             "cost": run.cost or 0.0, "risk": run.risk + risk, "steps": len(run.steps),
             "bad_steps": sum(s["result"].startswith("Error:") for s in run.steps)}
        if aborted:
            return r
        fault = answers["models"][name]
        base = w.state("original")
        entry = run.rounds[0] if run.rounds else None
        new = resolve(base, entry["ops"], entry["changes"]) if entry and (entry["ops"] or entry["changes"]) else base
        healthy = load_model(out / "healthy.pt").state
        well = measure(w, healthy)
        r.update(error=error or (entry and entry["error"]), fault=fault["fault"], healthy=well,
                 broken=measure(w, base), correct=measure(w, new), zone=zone_hits(base, new, fault["zone"]),
                 control=measure(w, random_control(base, new, seed=attempt)))
        r["recovered"] = {k: None if r["correct"][k] is None else
                          round((r["correct"][k] - r["broken"][k]) / max(1, well[k] - r["broken"][k]), 3) for k in SPLITS}
        return r

    try:
        run.loop()
    except Failure as e:  # The API, not the LLM: the round is not a result and will be run again.
        aborted, error, risk = True, e.en, worst() if e.charged else 0.0
        save(results, row())
        raise SystemExit(f"{e.en} Run the script again to go on; finished rounds are kept.") from None
    except BaseException:  # Stopped by hand: what may have been paid for still counts.
        aborted, risk = True, worst()
        save(results, row())
        raise
    return row()


# ---- the whole trial

def load(results: Path) -> list[dict]:
    path = results / "results.jsonl"
    return [json.loads(x) for x in path.read_text("utf-8").splitlines()] if path.exists() else []


def save(results: Path, r: dict) -> None:
    results.mkdir(parents=True, exist_ok=True)
    with (results / "results.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(r) + "\n")


def spent(results: Path) -> float:
    """Dollars paid, plus the most that replies whose cost is unknown can have cost."""
    return sum(r["cost"] + r["risk"] for r in load(results))


def run(out: Path, results: Path, llm: LLM, model: str, attempts: int, max_usd: float, only: list[str] | None = None,
        effort: str | None = None, say=lambda text: None, library: Library | None = None, protocol: str = DEFAULT) -> list[dict]:
    chosen = protocol_of(library, protocol)
    answers = json.loads((out / "answers.json").read_text("utf-8"))
    status = llm.status(provider_of(llm))
    if status["error"]:
        raise SystemExit(status["error"])
    context = next((m["context"] for m in status["models"] if m["id"] == model and m["context"]), CONTEXT)
    if not price(model):
        raise SystemExit(f"The price of {model} is not known, so the cost cannot be capped.")
    done = {(r["name"], r["arm"], r["attempt"], r["model"], r["effort"], r.get("protocol", DEFAULT)) for r in load(results) if not r["aborted"]}
    for attempt in range(1, attempts + 1):  # One whole pass before the next, so that a low cap still compares.
        for name in only or sorted(answers["models"]):
            for arm in arms_of(chosen):
                if (name, arm, attempt, model, effort, label(chosen)) in done:
                    continue
                left = max_usd - spent(results)
                r = left > 0 and one(out, results, llm, chosen, name, arm, attempt, model, effort, context, left, answers)
                if not r:
                    say(f"Stopped: {spent(results):.2f} $ of {max_usd:.2f} $ spent; what is left does not pay for a round.")
                    return [x for x in load(results) if not x["aborted"]]
                save(results, r)
                say(f"{name} {arm} #{attempt}: recovered {r['recovered']}, {r['cost']:.3f} $"
                    + (f", {r['error']}" if r["error"] else ""))
    return [x for x in load(results) if not x["aborted"]]


def requests(out: Path, llm: LLM, model: str, library: Library | None, protocol: str, effort: str | None = None):
    """The first request of each model and arm, built without sending anything."""
    import tempfile

    chosen = protocol_of(library, protocol)
    for name in sorted(json.loads((out / "answers.json").read_text("utf-8"))["models"]):
        for arm in arms_of(chosen):
            with tempfile.TemporaryDirectory() as tmp:
                _, r = make_run(out, Path(tmp), llm, chosen, name, arm, model, effort, 100_000_000, None)
            yield name, arm, r


def estimate(out: Path, llm: LLM, model: str, library: Library | None = None, protocol: str = DEFAULT) -> list[dict]:
    """The size of each first request and the price of its input, on the high side (2 characters per token)."""
    return [{"name": name, "arm": arm, "chars": len(str(r.first[1])), "input_usd": r.input_cost(r.first[1])}
            for name, arm, r in requests(out, llm, model, library, protocol)]


def count(out: Path, llm: LLM, model: str, library: Library | None = None, protocol: str = DEFAULT) -> list[dict]:
    """The exact input tokens of each first request, from the API's free counter."""
    found = []
    for name, arm, r in requests(out, llm, model, library, protocol):
        body = {k: r.first[1][k] for k in ("model", "system", "messages")}
        n = llm._call(provider_of(llm), "POST", "/messages/count_tokens", 120, json=body)["input_tokens"]
        found.append({"name": name, "arm": arm, "tokens": n, "input_usd": n * price(model)["input"] / 1e6})
    return found


def table(rows: list[dict]) -> str:
    head = ("| LLM | protocol | model | fault | arm | # | recovered (test) | recovered (confirm) | control (test) | zone precision | zone recall "
            "| steps | input | output | $ | error |\n" + "|---" * 16 + "|")
    share = lambda v: "-" if v is None else f"{v:.0%}"
    lines = [head]
    for r in rows:
        lines.append(f"| {' '.join(filter(None, (r['model'], r['effort'])))} | {r.get('protocol', DEFAULT)} | {r['name']} | {r['fault']} | {r['arm']} | {r['attempt']} | {share(r['recovered']['test'])} "
                     f"| {share(r['recovered']['confirm'])} | {r['control']['test']} of {r['broken']['test']} broken "
                     f"| {share(r['zone']['precision'])} | {share(r['zone']['recall'])} | {r['steps']} "
                     f"| {r['tokens']['input']} | {r['tokens']['output']} | {r['cost']:.3f} | {r['error'] or ''} |")
    return "\n".join(lines)


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    what = args.add_mutually_exclusive_group(required=True)
    what.add_argument("--estimate", action="store_true", help="sizes of the requests; nothing is sent")
    what.add_argument("--count", action="store_true", help="exact input tokens; free, but the requests are sent")
    what.add_argument("--max-usd", type=float, help="run the trial, spending at most this")
    args.add_argument("--model", default="claude-sonnet-5-6")
    args.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"))
    args.add_argument("--protocol", default=DEFAULT, help="a folder of data/protocols; its code, if any, is run")
    args.add_argument("--attempts", type=int, default=3)
    args.add_argument("--only", nargs="*", help="such as broken-1")
    args.add_argument("--out", type=Path, default=ROOT / "data" / "trial")
    a = args.parse_args()
    if not (a.out / "answers.json").exists():
        import broken_models

        print("Training and breaking the models…")
        broken_models.build(a.out)
    llm = LLM(load_providers(ROOT / "llm.json") or DEFAULTS, secrets=ROOT / ".secrets")
    if a.estimate or a.count:
        for r in (estimate if a.estimate else count)(a.out, llm, a.model, protocol=a.protocol):
            size = f"{r['chars']} characters" if a.estimate else f"{r['tokens']} tokens"
            print(f"{r['name']} {r['arm']}: {size}, input {r['input_usd']:.3f} $" + (" at most" if a.estimate else ""))
        return
    results = a.out / "results"
    rows = run(a.out, results, llm, a.model, a.attempts, a.max_usd, a.only, a.effort, say=print, protocol=a.protocol)
    (results / "results.md").write_text(table(rows) + "\n", "utf-8")
    print(f"\n{table(rows)}\n\nSpent: {spent(results):.2f} $. Written to {results}.")


if __name__ == "__main__":
    main()
