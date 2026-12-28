"""Protocols written as a text with fields, such as {{weights digits=4}}. Fields are replaced once, by name; nothing is run."""
from __future__ import annotations

import json
import re
from typing import Any

from .context import FIELDS, Context, options_of
from .edits import MAX_ABS, MAX_LIST, MAX_STATEMENTS, Limits
from .llm import clean, parse
from .problem import Problem, near
from .protocol import Answer, Ask, Proposal, Protocol, Request, loads

FILE = "protocol.md"
KEYS = ("name", "description", "reply", "tools", "schema", "max_statements", "max_list", "max_value")

SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["summary", "edits"],
    "properties": {
        "summary": {"type": "string"},
        "edits": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["statement", "reason"],
            "properties": {"statement": {"type": "string"}, "reason": {"type": "string"}}}}},
}

TOOL_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["action", "tool", "args", "summary", "edits"],
    "properties": {"action": {"type": "string", "enum": ["look", "try", "propose"]}, "tool": {"type": "string"},
                   "args": {"type": "string"}, "summary": {"type": "string"}, "edits": SCHEMA["properties"]["edits"]},
}

TOOL_REPLY = """Before proposing you can look at the network and try statements. This is a conversation: reply each time with one
JSON {"action": "look" | "try" | "propose", "tool": text, "args": text, "summary": text, "edits": [{"statement": text, "reason": text}]}.
- "look": "tool" is the name of a tool and "args" its arguments as a JSON object written in a string. Leave "edits" empty.
- "try": the statements in "edits" are applied to the starting weights and measured, without keeping them.
- "propose": your final answer. "edits" is the whole patch and "summary" explains it. It ends the conversation.
- You only see the exploration half of validation. The other half confirms your proposal and you never see it, so do not
  fit single points: prefer changes that should work on points you have not seen.
- You have QUERIES queries and TRIALS trials. A query that fails also counts.
Tools for "look":
TOOLS
"try" reports: DESCRIPTION"""

HALVES = """- You only see the exploration half of validation. The other half confirms your proposal and you never see it, so do not
  fit single points: prefer changes that should work on points you have not seen."""

# What the text of the tools says of measuring, for a model that cannot be measured.
UNMEASURED = (
    ("applied to the starting weights and measured, without keeping them.",
     "applied to the starting weights, without keeping them, to show what they change."),
    (HALVES,
     "- Nothing is measured: nothing tells whether a change is better, neither in a trial nor after your proposal."))

STATEMENTS_FORMAT = 'Reply only with a JSON: {"summary": text, "edits": [{"statement": text, "reason": text}]}.'

MATRICES = {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["param", "values", "reason"],
    "properties": {"param": {"type": "string"}, "reason": {"type": "string"},
                   "values": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}}}}
MATRICES_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["summary", "matrices"],
                   "properties": {"summary": {"type": "string"}, "matrices": MATRICES}}
MATRICES_TOOL_SCHEMA = {**TOOL_SCHEMA, "required": [*TOOL_SCHEMA["required"], "matrices"],
                        "properties": {**TOOL_SCHEMA["properties"], "matrices": MATRICES}}
SHAPE = """Each matrix replaces a whole parameter: "param" is its name and "values" its rows, with the final values as numbers
(not as integers with a scale) and the same shape as now. A bias is a single row."""
# Only for models with parameters of more than two dimensions, after the format of the reply.
RANGES = ("A parameter of more than two dimensions takes one range for each, in the order of its shape, not just two: "
          "{name}[{index}] *= 0.5")
NESTED = "A parameter of more than two dimensions has its values in lists nested once for each dimension, in the order of its shape."
MATRICES_FORMAT = 'Reply only with a JSON: {"summary": text, "matrices": [{"param": text, "values": [[number, ...], ...], "reason": text}]}.\n' + SHAPE
MATRICES_TOOL_REPLY = TOOL_REPLY.replace('"edits": [{"statement": text, "reason": text}]}.', '"edits": [{"statement": text, "reason": text}],\n'
                                         '"matrices": [{"param": text, "values": [[number, ...], ...], "reason": text}]}.').replace(
    'your final answer. "edits" is the whole patch and "summary" explains it.',
    'your final answer. "matrices" is the whole patch and "summary" explains it. Leave "edits" empty.').replace(
    '- You only see', '- A statement for "try" is like capa2.weight[6:9, :] *= 0.5, with =, *=, += or -=, and ranges from 0 without the end.\n- You only see') + "\n" + SHAPE


def nested(depth: int) -> dict[str, Any]:
    return {"type": "array", "items": {"type": "number"} if depth == 1 else nested(depth - 1)}


def deeper(schema: dict[str, Any], dims: list[int]) -> dict[str, Any]:
    """The schema of a reply with matrices, when some parameter has more than two dimensions."""
    out = json.loads(json.dumps(schema))
    out["properties"]["matrices"]["items"]["properties"]["values"] = {"anyOf": [nested(d) for d in sorted({2, *dims})]}
    return out


def wrong(line: int, en: str, ca: str) -> Problem:
    return Problem(f"{FILE}, line {line}: {en}", f"{FILE}, línia {line}: {ca}", 422)


class Template(Protocol):
    """`reads` is how the reply is read: statements or matrices."""

    def __init__(self, id: str, text: str):
        self.id, self.files = id, {FILE: text}
        lines = text.removeprefix("\ufeff").replace("\r\n", "\n").split("\n")
        head, start = {}, 0
        if lines[0].strip() == "---":
            try:
                end = next(i for i, x in enumerate(lines[1:], 1) if x.strip() == "---")
            except StopIteration:
                raise wrong(1, "the heading has no closing “---”.", "falta el «---» que tanca la capçalera.") from None
            for n, x in enumerate(lines[1:end], 2):
                key, sep, value = x.partition(":")
                key = key.strip()
                if not x.strip():
                    continue
                if not sep or key not in KEYS:
                    en, ca = near(key, KEYS)
                    raise wrong(n, f"there is no option “{key}”.{en}", f"no hi ha cap opció «{key}».{ca}")
                head[key] = (n, value.strip().strip("\"'"))
            start = end + 1
        pick = lambda key, options, default: self._pick(head, key, options, default)
        self.name = head.get("name", (0, ""))[1][:80] or id
        self.description = head.get("description", (0, ""))[1][:300]
        self.reads = pick("reply", ("statements", "matrices"), "statements")
        self.tools = pick("tools", ("no", "optional", "always"), "")
        self.asks_tools = bool(self.tools)
        self.tools = self.tools or "optional"
        self.schema = pick("schema", ("yes", "no"), "yes") == "yes"
        self.limits = Limits(*(self._number(head, k, d, whole) for k, d, whole in (
            ("max_statements", MAX_STATEMENTS, True), ("max_list", MAX_LIST, True), ("max_value", MAX_ABS, False))))
        self.system, self.user = self._sections(lines, start)

    @staticmethod
    def _pick(head: dict[str, tuple[int, str]], key: str, options: tuple[str, ...], default: str) -> str:
        n, value = head.get(key, (0, default))
        if n and value not in options:
            raise wrong(n, f"“{key}” must be one of: {', '.join(options)}.", f"«{key}» ha de ser un d'aquests: {', '.join(options)}.")
        return value

    @staticmethod
    def _number(head: dict[str, tuple[int, str]], key: str, default: float, whole: bool) -> Any:
        n, value = head.get(key, (0, ""))
        if not n:
            return default
        if value == "none":
            return None
        if not re.fullmatch(r"\d{1,9}" if whole else r"\d{1,9}(\.\d+)?", value) or not float(value):
            raise wrong(n, f"“{key}” must be a number greater than 0, or none.", f"«{key}» ha de ser un número més gran que 0, o none.")
        return int(value) if whole else float(value)

    def _sections(self, lines: list[str], start: int) -> tuple[list[str], list[str]]:
        """The blocks of each section, which are separated by blank lines. Checks every field."""
        at: dict[str, int] = {}
        for n in range(start, len(lines)):
            title = lines[n].strip().lower()
            if title == "# system" and "# user" in at:
                raise wrong(n + 1, "“# System” goes before “# User”.", "«# System» va abans de «# User».")
            if title in ("# system", "# user") and title not in at:
                at[title] = n
        if "# user" not in at:
            raise wrong(len(lines), "the “# User” section is missing.", "falta la secció «# User».")
        first = min(at.values())
        for n in range(start, first):
            if lines[n].strip():
                raise wrong(n + 1, "this text is before “# System” and “# User”, so it would not be sent.",
                            "aquest text és abans de «# System» i «# User», i no s'enviaria.")
        for n in range(first, len(lines)):
            rest = re.sub(r"\{\{\s*(\w+)((?:\s+\w+=[^\s{}]+)*)\s*\}\}", lambda m: self._check(m, n + 1), lines[n])
            if "{{" in rest:
                raise wrong(n + 1, "a field is written {{name}} or {{name option=value}}.", "un camp s'escriu {{nom}} o {{nom opció=valor}}.")
        blocks = lambda a, b: [x.strip("\n") for x in re.split(r"\n(?:[ \t]*\n)+", "\n".join(lines[a:b]).rstrip()) if x.strip()]
        user = at["# user"]
        return (blocks(at["# system"] + 1, user) if "# system" in at else []), blocks(user + 1, len(lines))

    def _check(self, m: re.Match, line: int) -> str:
        field, given = m[1], dict(x.split("=", 1) for x in m[2].split())
        if field not in (*FIELDS, "reply_format"):
            en, ca = near(field, (*FIELDS, "reply_format"))
            raise wrong(line, f"there is no field “{field}”.{en}", f"no hi ha cap camp «{field}».{ca}")
        known = {} if field == "reply_format" else options_of(field)
        for k, v in given.items():
            if k not in known:
                raise wrong(line, f"“{field}” has no option “{k}”." + (f" It has: {', '.join(known)}." if known else ""),
                            f"«{field}» no té cap opció «{k}»." + (f" Té: {', '.join(known)}." if known else ""))
            if isinstance(known[k].default, int) and not re.fullmatch(r"\d{1,6}", v):
                raise wrong(line, f"“{k}” must be an integer.", f"«{k}» ha de ser un enter.")
        return ""

    def reply_format(self, ctx: Context) -> str:
        matrices = self.reads == "matrices"
        note = ""
        if large := [(k, t.dim()) for k, t in ctx.weights.items() if t.dim() > 2]:
            name, dims = large[0]
            note = "\n" + (NESTED if matrices else RANGES.format(name=name, index=", ".join(["0", ":", *["0"] * (dims - 2)])))
        return self._format(ctx, matrices) + note

    def _format(self, ctx: Context, matrices: bool) -> str:
        if not ctx.tools_on:
            return MATRICES_FORMAT if matrices else STATEMENTS_FORMAT
        tools = ctx.tools.available()
        looks = "\n".join(f"- {t['name']}: {t['description']} Arguments: {json.dumps(t['args'])}" for t in tools if t["name"] != "try")
        trial = next((t["description"] for t in tools if t["name"] == "try"), "")
        text = MATRICES_TOOL_REPLY if matrices else TOOL_REPLY
        for old, new in () if ctx.w.adapter.can.measure else UNMEASURED:
            text = text.replace(old, new)
        if ctx.telling:
            if ctx.w.adapter.can.measure and not ctx.w.adapter.can.halves:
                text = text.replace(HALVES, "- All of validation is what you see: nothing else confirms your proposal, so do not "
                                            "fit single examples.")
            text = text.replace("single points", "single examples").replace("on points you", "on examples you")
        return (text.replace("QUERIES", str(ctx.left["queries"]))
                .replace("TRIALS", str(ctx.left["trials"])).replace("TOOLS", looks).replace("DESCRIPTION", trial))

    def _fill(self, ctx: Context, blocks: list[str]) -> str:
        def value(m: re.Match) -> str:
            if m[1] == "reply_format":
                return self.reply_format(ctx)
            known = options_of(m[1])
            return ctx.field(m[1], **{k: int(v) if isinstance(known[k].default, int) else v
                                      for k, v in (x.split("=", 1) for x in m[2].split())})

        out = []
        for block in blocks:
            text = re.sub(r"\{\{\s*(\w+)((?:\s+\w+=[^\s{}]+)*)\s*\}\}", value, block)
            if text.strip():  # A block whose fields are all empty is not sent.
                out.append(text)
        return "\n\n".join(out)

    def request(self, ctx: Context) -> Request:
        matrices = self.reads == "matrices"
        schema = ((MATRICES_TOOL_SCHEMA if matrices else TOOL_SCHEMA) if ctx.tools_on else MATRICES_SCHEMA if matrices else SCHEMA)
        if matrices and (dims := [t.dim() for t in ctx.weights.values() if t.dim() > 2]):
            schema = deeper(schema, dims)
        return Request(self._fill(ctx, self.system), [{"role": "user", "content": self._fill(ctx, self.user)}], schema if self.schema else None)

    def reply(self, ctx: Context, answer: Answer) -> Ask | Proposal:
        if not ctx.tools_on or ctx.last:
            return self._read(ctx, answer.text)
        try:
            data = json.loads(answer.text)
            action = data["action"]
        except (ValueError, KeyError, TypeError):
            data, action = {}, None
        if action == "propose":
            return self._read(ctx, answer.text)
        if action == "try":
            edits = data.get("edits")
            result = ctx.trial([e.get("statement") for e in edits if isinstance(e, dict)] if isinstance(edits, list) else [])
        elif action == "look":
            try:
                args = json.loads(data.get("args") or "{}")
            except (ValueError, TypeError):
                args = None
            result = ctx.query(str(data.get("tool", "")), args)
        else:
            result = ctx.refuse("Error: your reply was not a JSON in the requested format.", str(data.get("args", "")))
        text = f"{result}\n\nLeft: {ctx.left['queries']} queries, {ctx.left['trials']} trials."
        if ctx.spent():
            text += "\nYou have no queries or trials left. Reply with action \"propose\"."
        return Ask(text)

    def _read(self, ctx: Context, text: str) -> Proposal:
        if self.reads == "statements":
            out = parse(text, ctx.max_statements)
            return Proposal(out["summary"], out["edits"])
        try:
            data = loads(text)
            found = data["matrices"]
            weights = {x["param"]: x["values"] for x in found}
            if len(weights) < len(found):
                raise ValueError
        except (ValueError, KeyError, TypeError, RecursionError):
            raise Problem("Invalid proposal: the LLM did not reply in the requested format. Nothing was added to the patch.",
                          "Proposta no vàlida: l'LLM no ha respost amb el format demanat. No s'ha afegit res a la millora.", 502) from None
        if not weights:
            raise Problem("The LLM proposed no change. Try writing a more specific goal.",
                          "L'LLM no ha proposat cap canvi. Prova d'escriure un objectiu més concret.", 502)
        return Proposal(clean(data.get("summary", ""), 600), [], weights, {x["param"]: str(x.get("reason", "")) for x in found})


__all__ = ["Template", "FILE"]
