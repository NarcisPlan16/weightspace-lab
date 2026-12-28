"""What an LLM is told of a model opened from a file of weights, in English and in few words: the task, how the starting weights
do and what a patch changes. Per-example detail is only ever of the exploration examples."""
from __future__ import annotations

from typing import Any

from .i18n import speak
from .problem import Problem
from .results import compare

NAMED = 100  # Inputs and internal memories that are told by name.
SHOWN = 12  # Examples told one by one.
MOVED = 5  # Of those whose error changed the most, in each direction.
GROUPS = 20  # With more groups than this, their figures are not told.
DATA = 200  # Examples that a protocol in Python gets.
LARGE = 30  # With more layers than this, they are told by blocks.
LINES = 60  # Of that outline.

Result = dict[str, Any]


def described(x: dict[str, Any]) -> str:
    """A layer of `structure()` in a line."""
    line = f"{x['id']}: {x['type']}"
    if x["inputs"] is not None:
        line += f" {x['inputs']} -> {x['outputs']}"
    if x["activation"]:
        line += f", activation {x['activation']}"
    if x["source"] == "assumed":
        line += " (assumed)"
    return line + "; " + ", ".join(f"{p['role']} {p['shape']}" for p in x["params"])


def layer_lines(found: dict[str, Any]) -> list[str]:
    """The layers of `structure()`, one by line. Many are told by blocks, and repeated ones only once."""
    layers = {x["id"]: x for x in found["layers"]}
    if len(layers) <= LARGE:
        return [f"- {described(x)}" for x in layers.values()]

    def walk(nodes: list[dict[str, Any]], depth: int) -> list[str]:
        out = []
        for n in nodes:
            pad = "  " * depth + "- "
            if n["kind"] == "layer":
                out.append(pad + described(layers[n["layer"]]))
            elif n["kind"] == "repeat":
                out += [f"{pad}{n['id']}: ×{len(n['children'])} alike, the first one:", *walk(n["children"][:1], depth + 1)]
            else:
                out += [f"{pad}{n['id']}:", *walk(n["children"], depth + 1)]
        return out

    out = walk(found["tree"], 0)
    return out if len(out) <= LINES else [*out[:LINES], f"… {len(out) - LINES} more lines are not listed."]


def _moved(before: float, after: float, metric: dict[str, Any]) -> str:
    """Whether it went the good way, and by how much."""
    if f"{before:.5g}" == f"{after:.5g}":
        return "unchanged"
    better = (after > before) == (metric["better"] == "max")
    size = (f" by {abs(after - before):.3g} points" if metric["unit"] == "%" else
            f" by {abs(after - before) / abs(before) * 100:.3g} %" if before else "")
    return ("improved" if better else "worse") + size


class Telling:
    """The `llm_*` methods of `generic.Generic`. `telling` says that a model describes itself this way, which the tools and the
    context go by: the 2D MLP and its texts stay as they have always been."""

    telling = True

    def llm_task(self) -> str:
        card = self.card
        out = [f"Network: {card.name}.", f"Task: {'not known' if card.task == 'other' else card.task}."]
        if card.description:
            out.append(f"Description: {card.description}")
        if card.inputs:
            out.append(f"Inputs: {', '.join(card.inputs[:NAMED])}{', …' if len(card.inputs) > NAMED else ''}")
        found = self.structure()
        order = ("Layers, one after another from input to output" if card.network.kind == "layers" else
                 "Layers, in the order of the file (how they connect is not known: one may not feed the next)")
        out += [f"{order}. A parameter is named layer.role:", *layer_lines(found)]
        notes = [n for n in self.notes if n is not self.damaged and not n.get("private")]
        if notes:
            out += ["What is assumed and what to keep in mind:", *(f"- {n['en']}" for n in notes)]
        if self.locked:
            names = [n for n in self.state if n in self.locked]
            out.append(f"Internal memories, which cannot be changed: {', '.join(names[:NAMED])}{', …' if len(names) > NAMED else ''}.")
        kinds = {x["type"].lower() for x in found["layers"]}
        layout = [text for kind, text in (
            ("linear", "In a linear layer weight[i, j] connects input j to output i."),
            ("convolution", "In a convolution weight[i, j, ...] is output i and input j, at a position of the kernel."),
            ("embedding", "In an embedding weight[i] is entry i.")) if kind in kinds]
        return "\n".join([*out, *([" ".join(layout)] if layout else []), *self._llm_measure()])

    def _llm_measure(self) -> list[str]:
        if not self.can.measure:
            return ["Nothing is measured: the application cannot run this network. There are no metrics, examples or results for any "
                    "weights, and nothing will measure your proposal, whatever else is said about results or an evaluation. Do not "
                    "claim that it improves anything."]
        found = self._usable()
        spec, threshold = found["spec"], (found["spec"].get("options") or {}).get("threshold")
        if self._endpoint(found):
            out = ["Measured on validation data by a server of the user, which computes the network in its own way: it may not be "
                   "as described here."]
        else:
            how = "code of the user (evaluation.py)" if found["kind"] == "python" else f"the built-in {spec['task']} evaluation"
            assumed = any(x["source"] == "assumed" for x in self.layers())
            out = [f"Measured on validation data by {how}. The network is computed as described here"
                   f"{'; what is marked as assumed may be wrong' if assumed else ''}."]
            if found["kind"] != "python" and spec["task"] == "reconstruction":
                out.append("The output is compared with the input, or with the target that the data gives. The error of an example is "
                           "the mean of its squared differences.")
            if found["kind"] != "python" and spec["task"] == "classification":
                out.append(f"A single output is class 1 from {0.5 if threshold is None else threshold} up (of its sigmoid, if it is "
                           "not between 0 and 1); of several outputs, the highest is the class.")
                threshold = None
        if spec.get("description"):
            out.append(f"About the evaluation: {spec['description']}")
        if threshold is not None:
            alarm = found["kind"] == "builtin" and spec.get("task") == "reconstruction"
            out.append(f"Threshold: {threshold}." if not alarm else
                       f"An example whose error is above {threshold} raises an alarm (its output is then 1)." +
                       (" FDR is the percentage of faulty examples that raise it, FAR that of normal ones."
                        if spec["options"].get("labels") else ""))
        with speak("en"):
            metrics = [f"- {m['id']}: {m['label']}{' (' + m['unit'] + ')' if m['unit'] else ''}, "
                       f"{'higher' if m['better'] == 'max' else 'lower'} is better" for m in self.metrics()]
        return [*out, *(["Metrics:", *metrics] if metrics else [])]

    # What may be told of each example.

    def _detail(self, result: Result | None) -> Result:
        """The result itself if all its examples may be seen, or an empty one."""
        return result if result and result.get("split") == "val" and (result.get("part") == "explore" or not self.can.halves) else {}

    def _seen(self, detail: Result, ids: list[int] | None = None) -> dict[int, dict[str, Any]]:
        """By its id, what is known of each exploration example here: its place among them, its line, inputs and target."""
        if not detail or not self.can.inspect:
            return {}
        try:
            return {x["id"]: x for x in self._look("shown", ids)}
        except Problem:
            return {}

    @staticmethod
    def _line(i: int, x: dict[str, Any] | None, seen: dict[int, dict[str, Any]]) -> str:
        """The number is the one that the tool `activations` takes, where the network can be looked into."""
        known = seen.get(i)
        said = [f"{k} {x[k]:.4g}" if isinstance(x[k], float) else f"{k} {x[k]}" for k in ("output", "error") if x and k in x]
        return (f"- example {known['point'] if known else i}" + (f" {known['line']}" if known and known["line"] else "")
                + (f" -> {', '.join(said)}" if said else "") + (" (wrong)" if x and x.get("ok") is False else ""))

    def _examples_of(self, detail: Result) -> list[dict[str, Any]]:
        """The examples of a result, the wrong ones first and then those furthest off."""
        return sorted(detail.get("examples") or [], key=lambda x: (x.get("ok") is not False, -(x.get("error") or 0)))

    @staticmethod
    def _by_group(examples: list[dict[str, Any]]) -> list[str]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for x in examples:
            if "group" in x:
                groups.setdefault(str(x["group"]), []).append(x)
        if not 1 < len(groups) <= GROUPS:
            return []

        def line(name: str, xs: list[dict[str, Any]]) -> str:
            out = f"- {name}: {len(xs)} examples"
            if all("ok" in x for x in xs):
                out += f", {sum(x['ok'] for x in xs)} correct"
            if all("error" in x for x in xs):
                out += f", mean error {sum(x['error'] for x in xs) / len(xs):.4g}"
            return out

        return ["By group:", *(line(k, v) for k, v in sorted(groups.items()))]

    def llm_examples(self, result: Result, detail: Result | None = None) -> str:
        """`detail` is the result on the exploration examples, when `result` is of all validation."""
        if not result or result.get("split") != "val":
            return ""
        detail = self._detail(detail or result)
        half = " (exploration half)" if result.get("part") == "explore" else ""
        figures = ", ".join(f"{k} {v:.5g}" for k, v in result["metrics"].items())
        out = [f"Validation{half} with the starting weights: {figures}."]
        if marks := [x["ok"] for x in result.get("examples") or [] if "ok" in x]:
            out.append(f"{sum(marks)} correct out of {len(marks)} examples.")
        told, failed = self._narrated(detail)
        if told is not None:  # It was given the exploration half only, and the figures above are of all validation.
            apart = self.can.halves and result.get("part") != "explore"
            return "\n".join([*out, *(["About the exploration half:"] if apart else []), told])
        if failed:
            out.append("(The description written by the evaluation failed: this is the standard one.)")
        worst = self._examples_of(detail)[:SHOWN]
        seen = self._seen(detail, [x["id"] for x in worst] if worst else None)
        lines = ([self._line(x["id"], x, seen) for x in worst] if worst else
                 [self._line(i, None, seen) for i in list(seen)[:SHOWN]])
        if lines:
            which = "exploration examples" if self.can.halves else "examples"
            ordered = any(x.get("ok") is False or "error" in x for x in worst)
            out += [f"Some {which}{', the worst first' if ordered else ''}:", *lines]
        groups = self._by_group(detail.get("examples") or [])
        if groups and self.can.halves:
            groups[0] = "By group, exploration half:"
        return "\n".join([*out, *groups])

    # For protocols in Python.

    def llm_data(self, detail: Result) -> list[dict[str, Any]]:
        """The exploration examples as data, for a protocol in Python: the worst first."""
        detail = self._detail(detail)
        found = self._examples_of(detail)[:DATA]
        seen = self._seen(detail, [x["id"] for x in found] if found else None)
        if not found:
            found = [{"id": i} for i in list(seen)[:DATA]]
        elif seen:  # An evaluation.py may number its examples as it likes: those that are of no example here are left out.
            found = [x for x in found if x["id"] in seen]
        return [{**{k: v for k in ("x", "target") if (v := seen.get(x["id"], {}).get(k)) is not None},
                 **{k: x[k] for k in ("output", "error", "ok") if k in x},
                 "id": seen[x["id"]]["point"] if x["id"] in seen else x["id"]} for x in found]  # The number that the texts and tools use.

    # What a patch changes.

    def _figures(self, base: Result, result: Result, full: bool) -> list[str]:
        """Every metric before and after. `full` also says which way is better."""
        with speak("en"):
            known = {m["id"]: m for m in self.metrics()}

        def one(k: str, after: float) -> str:
            before, m = base.get("metrics", {}).get(k), known.get(k)
            if before is None:
                return f"{k} {after:.5g}"
            text = f"{k} {before:.5g} -> {after:.5g}"
            if not m:
                return text
            way = f"{'higher' if m['better'] == 'max' else 'lower'} is better: " if full else ""
            return f"{text} ({way}{_moved(before, after, m)})"

        return [one(k, v) for k, v in result["metrics"].items()]

    @staticmethod
    def _changed(base: Result, result: Result) -> tuple[list[int], list[int]] | None:
        """The examples fixed and broken, or None if the results cannot tell."""
        a, b = base.get("examples") or [], result.get("examples") or []
        if not a or base.get("part") != result.get("part") or {x["id"] for x in a} != {x["id"] for x in b}:
            return None
        if not all("ok" in x for x in (*a, *b)):
            return None
        fixed, broken, _ = compare(base, result)
        return fixed, broken

    def llm_line(self, base: Result, result: Result) -> str:
        if not result:
            return "not measured"
        changed = self._changed(base, result)
        return (", ".join(self._figures(base, result, False))
                + (f"; examples: {len(changed[0])} fixed, {len(changed[1])} broken" if changed else ""))

    def llm_effect(self, base: Result, result: Result, detail: tuple[Result, Result] | None = None) -> str:
        """`detail` is both on the exploration examples, when the results are of all validation."""
        if not result or result.get("split") != "val":
            return "Nothing was measured: the effect of this patch is not known."
        half = " (exploration half)" if result.get("part") == "explore" else ""
        out = [f"Result{half}, with the starting weights -> with the patch:", *(f"- {x}" for x in self._figures(base, result, True))]
        if changed := self._changed(base, result):
            out.append(f"Examples: {len(changed[0])} fixed, {len(changed[1])} broken.")
        before, after = (self._detail(x) for x in detail or (base, result))
        lines = self._examples_changed(before, after)
        if lines and self.can.halves and result.get("part") != "explore":  # The figures and counts above are of all validation.
            lines.insert(0, "Of the exploration half:")
        return "\n".join([*out, *lines])

    def _examples_changed(self, base: Result, result: Result) -> list[str]:
        """Which exploration examples are fixed and broken or, without marks, whose error changed the most."""
        now = {x["id"]: x for x in result.get("examples") or []}
        if changed := self._changed(base, result):
            shown = [("Fixed", changed[0][:SHOWN // 2]), ("Broken", changed[1][:SHOWN // 2])]
            seen = self._seen(result, [i for _, ids in shown for i in ids])
            return [line for title, ids in shown if ids for line in (f"{title}:", *(self._line(i, now[i], seen) for i in ids))]
        was = {x["id"]: x.get("error") for x in base.get("examples") or []}
        moved = sorted((x["error"] - was[i], i) for i, x in now.items() if "error" in x and was.get(i) is not None)
        down, up = [i for d, i in moved if d < 0][:MOVED], [i for d, i in reversed(moved) if d > 0][:MOVED]
        seen = self._seen(result, [*down, *up])

        def line(i: int) -> str:
            return f"- example {seen[i]['point'] if i in seen else i}: {was[i]:.4g} -> {now[i]['error']:.4g}"

        return [text for title, ids in (("Error down the most", down), ("Error up the most", up)) if ids
                for text in (f"{title}:", *map(line, ids))]
