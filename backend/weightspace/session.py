"""One round as a conversation: the LLM queries and tries, within a budget, until it proposes."""
from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from .llm import Reply, clean
from .tools import Tools

KEPT = 4000  # Characters of each answer that are shown and saved.

Messages = list[dict[str, str]]


def converse(tools: Tools, first: str, budget: dict[str, int], ask: Callable[[Messages, bool], Reply],
             on_step: Callable[[dict[str, Any]], None]) -> Reply:
    """Asks until the LLM proposes and returns that reply, to be read as any other proposal.
    `ask(messages, last)` sends the conversation so far; `last` says that only a proposal is left."""
    messages: Messages = [{"role": "user", "content": first}]
    left = {"queries": budget["queries"], "trials": budget["trials"]}
    n, most = 0, left["queries"] + left["trials"]
    while True:
        last = not any(left.values()) or n >= most
        reply = ask(messages, last)
        if reply.error or last:
            return reply
        try:
            data = json.loads(reply.text)
            action = data["action"]
        except (ValueError, KeyError, TypeError):
            data, action = {}, None
        if action == "propose":
            return reply
        n += 1
        step = _step(tools, data, action, left)
        on_step({"n": n, **step, "reply": clean(reply.text, KEPT), "left": dict(left)})
        answer = f"{step['result']}\n\nLeft: {left['queries']} queries, {left['trials']} trials."
        if not any(left.values()) or n >= most:
            answer += "\nYou have no queries or trials left. Reply with action \"propose\"."
        messages += [{"role": "assistant", "content": reply.text}, {"role": "user", "content": answer}]


def _step(tools: Tools, data: dict[str, Any], action: Any, left: dict[str, int]) -> dict[str, Any]:
    """Runs what the LLM asked and charges it to the budget."""
    if action == "try":
        name = "try"
        edits = data.get("edits")
        args: Any = {"statements": [e.get("statement") for e in edits if isinstance(e, dict)] if isinstance(edits, list) else []}
    elif action == "look":
        name = str(data.get("tool", ""))
        try:
            args = json.loads(data.get("args") or "{}")
        except (ValueError, TypeError):
            args = None
    else:
        name, args = "", None
    kind = "trials" if name == "try" else "queries"
    if not left[kind]:
        result = f"Error: you have no {kind} left."
    else:
        left[kind] -= 1
        if action not in ("look", "try"):
            result = "Error: your reply was not a JSON in the requested format."
        elif not isinstance(args, dict):
            result = "Error: \"args\" must be a JSON object written in a string."
        else:
            result = tools.run(name, args)
    asked = clean(json.dumps(args, ensure_ascii=False) if args is not None else str(data.get("args", "")), KEPT)
    return {"tool": clean(name, 60), "args": asked, "result": clean(result, 8000)}
