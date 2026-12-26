"""LLM editors: Claude (Anthropic API) and any server compatible with the OpenAI API."""
from __future__ import annotations

import ipaddress
import json
import os
import re
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from .activations import FUNCTIONS, MAX_CHARS, NAMED
from .architecture import CEILING, Layers, Size, num
from .compact import estimate_tokens
from .i18n import LANGUAGES, both, lang, speak, tr
from .problem import Problem

ANTHROPIC_VERSION = "2026-10-21"
MAX_CHANGES = 64  # Statements per proposal. Default; it can be changed on each request.
MAX_PARAMS = 4000  # Changes weight by weight that a request can carry.
CONTEXT = 200_000  # Tokens. Used when the provider does not say what the model's context is.
MAX_TOKENS = 64000  # Default with Claude; it can be changed on each request. Includes reasoning.
IDLE = 300  # Seconds without receiving anything before the connection is considered lost.
EFFORTS = ("low", "medium", "high", "xhigh", "max")
# The OpenAI-compatible API does not say which levels each model accepts: the three common ones are offered.
OPENAI_EFFORTS = EFFORTS[:3]

# Dollars per million tokens, checked on 2026-12-25 at platform.claude.com/docs/en/about-claude/pricing.
# They only fill in the form: the user can correct them.
PRICES = {
    "claude-fable-5-2": (8, 40),
    "claude-opus-5-6": (4, 20), "claude-opus-5-5": (4, 20), "claude-opus-5": (5, 25),
    "claude-sonnet-5-6": (2, 10), "claude-sonnet-5-5": (2, 10),
    "claude-haiku-5-5": (0.1, 0.5),
}

# What the Anthropic API charges for the prompt cache, as a multiple of the input price (same page as the prices).
CACHE_WRITE = 1.25
CACHE_READ = {"claude-fable-5-2": 0.025, "claude-opus-5-6": 0.05, "claude-opus-5-5": 0.05,
              "claude-sonnet-5-6": 0.05, "claude-sonnet-5-5": 0.05}  # 0.1 for any other.

DEFAULTS = [
    {"id": "claude", "label": "Claude (Anthropic API)", "kind": "claude",
     "base_url": "https://api.anthropic.com/v1", "key_env": "ANTHROPIC_API_KEY"},
    {"id": "ollama", "label": "Ollama", "kind": "openai", "base_url": "http://localhost:11434/v1"},
]

SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["summary", "edits"],
    "properties": {
        "summary": {"type": "string"},
        "edits": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["statement", "reason"],
            "properties": {"statement": {"type": "string"}, "reason": {"type": "string"}}}}},
}

SYSTEM = """You are the weight editor of WeightSpace Lab. You propose a patch for a neural network: a list of statements that change its weights.
Reply only with a JSON: {"summary": text, "edits": [{"statement": text, "reason": text}]}.
A statement is a parameter name, a range in brackets, one of =, *=, += or -=, and a number or a list of numbers:
  capa2.weight[6:9, :] = 0
  capa2.weight[:, 3] *= 0.5
  capa2.bias[0:3] = [0.5, 2, -1]
  capa1.weight[0, 1] += 0.25
- A matrix takes two ranges, [rows, columns], and a bias takes one. Ranges start at 0 and leave out the end.
- = sets the new value, *= multiplies the current one, += and -= add to it or subtract from it.
- A list fits only part of one row, one column or a bias, with one value per weight and at most 64.
- Every resulting value must be between -100 and 100.
- Statements are applied in order. At most MAX_CHANGES statements. Prefer a few well-justified ones.
- The current weights are written as integers with one scale per matrix: value = integer × scale.
- reason explains in one short sentence what the statement is meant to do.
- summary and reason are read by the user: write them in LANGUAGE.
- If you get the result of an earlier patch, learn from what it fixed and what it broke. Always return the whole patch
  on top of the starting weights: whatever is not in it goes back to its starting value.
- Do not claim that the proposal works: the evaluation will measure that."""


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

ARCH_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["summary", "layers"],
    "properties": {
        "summary": {"type": "string"},
        "layers": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["units", "activation", "reason"],
            "properties": {"units": {"type": "integer"}, "activation": {"type": "string"}, "reason": {"type": "string"}}}}},
}

ARCH_SYSTEM = """You are the architecture designer of WeightSpace Lab. You propose the hidden layers of an MLP for a task.
Reply only with a JSON: {"summary": text, "layers": [{"units": integer, "activation": text, "reason": text}]}.
- layers are the hidden layers, from input to output. An empty list is a network without hidden layers.
- The task fixes the input and the output. Do not include them.
- Maximum size: LIMITS, counting weights and biases.
- activation is a name from this list: NAMES.
  It can also be a formula with x, numbers, + - * / **, parentheses and FUNCTIONS (min and max take two arguments).
  For example: x * sigmoid(1.5 * x). At most CHARS characters. It is computed value by value and must be differentiable.
- reason explains in one short sentence why the layer is like that or why it changed.
- summary sums up the idea in one or two sentences.
- summary and reason are read by the user: write them in LANGUAGE.
- The network is trained from scratch with a fixed recipe, the same as the one it is compared with. You cannot change it.
- If you get results of other architectures, learn from them. Do not propose an architecture that was already tried.
- Do not claim that the proposal is better: the evaluation will measure that."""


@dataclass(frozen=True)
class Task:
    """What the LLM is asked: the instructions and the shape of the reply."""
    system: str
    schema: dict[str, Any]
    name: str


def weights_task(max_changes: int) -> Task:
    """The instructions are in English; the user's language only decides how the LLM explains itself."""
    return Task(SYSTEM.replace("MAX_CHANGES", str(max_changes)).replace("LANGUAGE", LANGUAGES[lang()]), SCHEMA, "patch")


def tools_task(max_changes: int, tools: list[dict[str, Any]], queries: int, trials: int) -> Task:
    """The instructions of a round in which the LLM can query and try before proposing."""
    first, rest = SYSTEM.split("\n", 1)
    rest = rest.split("\n", 1)[1]  # Without the line that asks for a single JSON.
    looks = "\n".join(f"- {t['name']}: {t['description']} Arguments: {json.dumps(t['args'])}" for t in tools if t["name"] != "try")
    trial = next((t["description"] for t in tools if t["name"] == "try"), "")
    reply = (TOOL_REPLY.replace("QUERIES", str(queries)).replace("TRIALS", str(trials))
             .replace("TOOLS", looks).replace("DESCRIPTION", trial))
    system = "\n".join([first, reply, rest]).replace("MAX_CHANGES", str(max_changes)).replace("LANGUAGE", LANGUAGES[lang()])
    return Task(system, TOOL_SCHEMA, "step")


def architecture_task(size: Size, max_edits: int | None) -> Task:
    language = LANGUAGES[lang()]
    with speak("en"):
        limits = [f"{num(n)} {text}" for n, text in ((size.layers, "hidden layers"), (size.units, "units per layer"),
                                                     (min(size.params or CEILING, CEILING), "parameters")) if n is not None]
    system = (ARCH_SYSTEM.replace("LIMITS", ", ".join(limits)).replace("NAMES", ", ".join(NAMED))
              .replace("FUNCTIONS", ", ".join(FUNCTIONS)).replace("CHARS", str(MAX_CHARS)).replace("LANGUAGE", language))
    if max_edits is not None:
        system += (f"\n- Make at most {max_edits} edits to the starting architecture. Adding or removing a layer, changing its width "
                   "or changing its activation each count as one edit.")
    return Task(system, ARCH_SCHEMA, "architecture")


class Failure(Problem):
    """API error. `retry`: worth repeating. `charged`: the reply had started and may be billed."""

    def __init__(self, en: str, ca: str, status: int, retry: bool = False, charged: bool = False):
        super().__init__(en, ca, status)
        self.retry, self.charged = retry, charged


def load_providers(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text("utf-8")) if path.exists() else DEFAULTS


def read_secrets(path: Path | None) -> dict[str, str]:
    """Reads NAME=value lines. Ignores empty ones, comments and surrounding quotes."""
    out = {}
    if path and path.is_file():
        for line in path.read_text("utf-8-sig").splitlines():
            name, eq, value = line.strip().partition("=")
            if eq and not name.startswith("#"):
                out[name.strip()] = value.strip().strip("\"'")
    return out


def price_of(model: str) -> dict[str, float] | None:
    name = re.sub(r"-20\d{6}$", "", model)
    return dict(zip(("input", "output"), PRICES[name])) if name in PRICES else None


def efforts_of(model: dict[str, Any]) -> list[str]:
    """The effort levels that the Anthropic API declares for a model."""
    caps = (model.get("capabilities") or {}).get("effort") or {}
    return [e for e in EFFORTS if (caps.get(e) or {}).get("supported")]


def is_local(url: str) -> bool:
    host = urlsplit(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class LLM:
    def __init__(self, providers: list[dict[str, Any]], transport: httpx.BaseTransport | None = None,
                 secrets: Path | None = None):
        self.providers = {p["id"]: p for p in providers}
        self.transport = transport
        self.secrets = secrets

    def get(self, pid: str) -> dict[str, Any]:
        if pid not in self.providers:
            raise Problem("This LLM provider is not configured.", "Aquest proveïdor d'LLM no està configurat.", 404)
        return self.providers[pid]

    def _headers(self, p: dict[str, Any]) -> dict[str, str]:
        h = {}
        name = p.get("key_env") or ""
        # Read again on every request: changing a key does not require a restart.
        key = os.environ.get(name, "").strip() or read_secrets(self.secrets).get(name, "")
        if p.get("key_env") and not key:
            raise Failure(f"The key is missing. Write {p['key_env']}=your-key in the .secrets file.",
                          f"Falta la clau. Escriu {p['key_env']}=la-teva-clau al fitxer .secrets.", 503)
        if key:
            h["Authorization"] = f"Bearer {key}"
        if p["kind"] == "claude":
            h["anthropic-version"] = ANTHROPIC_VERSION
        return h

    @contextmanager
    def _open(self, p: dict[str, Any], method: str, path: str, timeout: float | None, **kw) -> Iterator[httpx.Response]:
        """Opens the response without reading it and translates errors, including those raised while reading."""
        headers = self._headers(p)
        try:
            # A local server must never go through an environment proxy.
            with (httpx.Client(transport=self.transport, timeout=httpx.Timeout(timeout, connect=30),
                               trust_env=not is_local(p["base_url"])) as c,
                  c.stream(method, p["base_url"].rstrip("/") + path, headers=headers, **kw) as r):
                self._check(p, r)
                yield r
        except httpx.ConnectError:
            raise Failure(f"Could not connect to {p['label']} at {p['base_url']}. Check that it is running.",
                          f"No s'ha pogut connectar amb {p['label']} a {p['base_url']}. Comprova que estigui en marxa.", 503, True)
        except httpx.TimeoutException:
            raise late(p)
        except httpx.HTTPError:
            raise cut(p)

    def _check(self, p: dict[str, Any], r: httpx.Response) -> None:
        if r.status_code >= 400:
            r.read()
        if r.status_code in (401, 403):
            raise Failure(f"{p['label']} rejected the key. Check {p.get('key_env') or 'the configuration'}.",
                          f"{p['label']} ha rebutjat la clau. Revisa {p.get('key_env') or 'la configuració'}.", 502)
        if r.status_code == 429:
            raise Failure(f"{p['label']} has reached its rate limit. Wait a moment and try again.",
                          f"{p['label']} ha arribat al límit de peticions. Espera una mica i torna-ho a provar.", 502, True)
        if r.status_code >= 400:
            try:
                err = r.json()["error"]
                detail = str(err["message"] if isinstance(err, dict) else err)[:300]
            except Exception:
                detail = tr("no details", "sense detalls")
            raise Failure(f"{p['label']} replied with error {r.status_code}: {detail}",
                          f"{p['label']} ha respost amb l'error {r.status_code}: {detail}", 502,
                          r.status_code == 408 or r.status_code >= 500)

    def _call(self, p: dict[str, Any], method: str, path: str, timeout: float | None, **kw) -> dict[str, Any]:
        with self._open(p, method, path, timeout, **kw) as r:
            r.read()
            try:
                return r.json()
            except ValueError:
                raise Failure(f"{p['label']} returned a reply that is not JSON.",
                              f"{p['label']} ha tornat una resposta que no és JSON.", 502, charged=True)

    def _stream(self, p: dict[str, Any], body: dict[str, Any], wait: float | None, check: Callable[[], None]) -> dict[str, Any]:
        """Reads Claude's reply as it arrives. A long reply in one piece could be cut off."""
        end = None if wait is None else time.monotonic() + wait
        texts: dict[int, str] = {}
        usage: dict[str, Any] = {}
        stop = None
        with self._open(p, "POST", "/messages", IDLE if wait is None else min(IDLE, wait), json=body) as r:
            for line in r.iter_lines():
                check()
                if end is not None and time.monotonic() > end:
                    raise late(p)
                if not line.startswith("data:"):
                    continue
                e = json.loads(line[5:])
                kind = e.get("type")
                if kind == "message_start":
                    usage.update(e["message"].get("usage") or {})
                elif kind == "content_block_start" and e["content_block"].get("type") == "text":
                    texts[e["index"]] = e["content_block"].get("text", "")
                elif kind == "content_block_delta" and e["delta"].get("type") == "text_delta":
                    texts[e["index"]] += e["delta"]["text"]
                elif kind == "message_delta":
                    stop = e["delta"].get("stop_reason") or stop
                    usage.update({k: v for k, v in (e.get("usage") or {}).items() if v is not None})
                elif kind == "error":
                    detail = str((e.get("error") or {}).get("message") or tr("no details", "sense detalls"))[:300]
                    raise Failure(f"{p['label']} interrupted the reply: {detail}",
                                  f"{p['label']} ha interromput la resposta: {detail}", 502, True, True)
                elif kind == "message_stop":
                    return {"text": texts[max(texts)] if texts else "", "stop_reason": stop, "usage": usage}
        raise cut(p)

    def status(self, p: dict[str, Any]) -> dict[str, Any]:
        out = {"id": p["id"], "label": p["label"], "local": is_local(p["base_url"]),
               "host": urlsplit(p["base_url"]).netloc, "models": [], "error": None}
        try:
            query = "?limit=100" if p["kind"] == "claude" else ""
            data = self._call(p, "GET", "/models" + query, 6).get("data") or []
            out["models"] = [{"id": m["id"], "name": m.get("display_name") or m["id"],
                              "price": price_of(m["id"]) if p["kind"] == "claude" else None,
                              "max_tokens": (m.get("max_tokens") or None) if p["kind"] == "claude" else None,
                              "context": (m.get("max_input_tokens") or None) if p["kind"] == "claude" else None,
                              "efforts": efforts_of(m) if p["kind"] == "claude" else list(OPENAI_EFFORTS)}
                             for m in data]
            if not data:
                out["error"] = tr(f"{p['label']} has no model available.", f"{p['label']} no té cap model disponible.")
        except Problem as e:
            out["error"] = e.message
        return out

    def body(self, p: dict[str, Any], model: str, user: str | list[dict[str, str]], max_tokens: int | None = None,
             effort: str | None = None, max_changes: int = MAX_CHANGES, task: Task | None = None) -> dict[str, Any]:
        """What is not chosen is not sent. Only Claude requires a token maximum."""
        task = task or weights_task(max_changes)
        talk = not isinstance(user, str)
        messages = list(user) if talk else [{"role": "user", "content": user}]
        if p["kind"] == "claude":
            # In a conversation every step sends the previous ones again, so they are cached.
            return {"model": model, "max_tokens": max_tokens or MAX_TOKENS, "stream": True, "system": task.system,
                    **({"cache_control": {"type": "ephemeral"}} if talk else {}), "messages": messages,
                    "output_config": {"format": {"type": "json_schema", "schema": task.schema},
                                      **({"effort": effort} if effort else {})}}
        # OpenAI renamed the field; other compatible servers use the old name.
        cap = "max_completion_tokens" if urlsplit(p["base_url"]).hostname == "api.openai.com" else "max_tokens"
        return {"model": model, **({"reasoning_effort": effort} if effort else {}), **({cap: max_tokens} if max_tokens else {}),
                "messages": [{"role": "system", "content": task.system}, *messages],
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": task.name, "strict": True, "schema": task.schema}}}

    def ask(self, p: dict[str, Any], body: dict[str, Any], wait: float | None = None,
            check: Callable[[], None] = lambda: None) -> Reply:
        """Sends the request. `check` is called while Claude's reply arrives and may raise to abandon it. API errors are raised as Problem; a truncated reply goes to Reply.error."""
        if p["kind"] == "claude":
            r = self._stream(p, body, wait, check)
            u = r.get("usage") or {}
            tokens = [sum(u.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")),
                      u.get("output_tokens") or 0]
            text, error = r["text"], None
            if r.get("stop_reason") != "end_turn":
                error = Unfinished(r.get("stop_reason"))
        else:
            r = self._call(p, "POST", "/chat/completions", wait, json=body)
            u = r.get("usage") or {}
            tokens, error = [u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0], None
            try:
                text = r["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError):
                text = ""
        usage = {"input": tokens[0], "output": tokens[1]} if any(tokens) else None
        if usage and p["kind"] == "claude":
            written, read = u.get("cache_creation_input_tokens") or 0, u.get("cache_read_input_tokens") or 0
            if written or read:
                # Input tokens as they are billed, to estimate the cost.
                rate = CACHE_READ.get(re.sub(r"-20\d{6}$", "", body["model"]), 0.1)
                usage["billed"] = (u.get("input_tokens") or 0) + written * CACHE_WRITE + read * rate
        return Reply(text, usage, error)


def late(p: dict[str, Any]) -> Failure:
    return Failure(f"{p['label']} did not reply in time. Try again, give it more time or choose another model.",
                   f"{p['label']} no ha respost a temps. Torna-ho a provar, dona-li més temps o tria un altre model.", 504, True, True)


def cut(p: dict[str, Any]) -> Failure:
    return Failure(f"The connection to {p['label']} was cut. Try again.",
                   f"S'ha tallat la connexió amb {p['label']}. Torna-ho a provar.", 503, True, True)


class Unfinished(Problem):
    """Claude stopped before finishing. The advice depends on whether weights or an architecture were asked for."""

    def __init__(self, reason: str | None, architecture: bool = False):
        full = reason == "max_tokens"
        if architecture:
            hint = (" Try a lower effort or more max tokens.", " Prova un effort més baix o més tokens màxims.")
            nothing = ("", "")
        else:
            hint = (" Try a lower effort, more max tokens or fewer changes per proposal.",
                    " Prova un effort més baix, més tokens màxims o menys canvis per proposta.")
            nothing = ("Nothing was added to the patch. ", "No s'ha afegit res a la millora. ")
        super().__init__(f"Claude did not finish the proposal (reason: {reason}). {nothing[0]}".strip() + (hint[0] if full else ""),
                         f"Claude no ha acabat la proposta (motiu: {reason}). {nothing[1]}".strip() + (hint[1] if full else ""), 502)
        self.reason = reason


@dataclass
class Reply:
    text: str
    usage: dict[str, int] | None
    error: Problem | None

    def proposal(self, max_changes: int = MAX_CHANGES) -> dict[str, Any]:
        if self.error:
            raise self.error
        return parse(self.text, max_changes)

    def architecture(self) -> dict[str, Any]:
        if self.error:
            raise Unfinished(self.error.reason, architecture=True) if isinstance(self.error, Unfinished) else self.error
        return parse_architecture(self.text)


def check_fits(task: Task, text: str, context: int) -> None:
    """Rejects a request that the model cannot read whole."""
    need = estimate_tokens(task.system + text)
    if need > context:
        raise Problem(*both(lambda: tr(
            f"The request is about {num(need)} tokens and the model's context is {num(context)}. "
            "Choose a model with a larger context or a smaller network.",
            f"La petició fa uns {num(need)} tokens i el context del model és de {num(context)}. "
            "Tria un model amb més context o una xarxa més petita.")), 422)


def clean(value: Any, most: int) -> str:
    """LLM text that can always be saved and sent: half a character cannot be written in UTF-8."""
    return str(value).encode("utf-8", "replace").decode()[:most]


def name(value: Any) -> Any:
    return clean(value, 10_000) if isinstance(value, str) else value


def parse(text: str, max_changes: int = MAX_CHANGES) -> dict[str, Any]:
    def bad(en: str, ca: str) -> Problem:
        return Problem(f"Invalid proposal: {en}. Nothing was added to the patch.",
                       f"Proposta no vàlida: {ca}. No s'ha afegit res a la millora.", 502)

    try:
        data = json.loads(text)
    except ValueError:
        raise bad("the LLM did not reply in the requested format", "l'LLM no ha respost amb el format demanat")
    edits = data.get("edits") if isinstance(data, dict) else None
    if not isinstance(edits, list) or not all(isinstance(e, dict) for e in edits):
        raise bad("there is no list of changes", "no hi ha cap llista de canvis")
    if not edits:
        raise Problem("The LLM proposed no change. Try writing a more specific goal.",
                      "L'LLM no ha proposat cap canvi. Prova d'escriure un objectiu més concret.", 502)
    if len(edits) > max_changes:
        raise bad(f"it has {len(edits)} statements and the maximum is {max_changes}",
                  f"té {len(edits)} sentències i el màxim és {max_changes}")
    return {"summary": clean(data.get("summary", ""), 600),
            "edits": [{"statement": name(e.get("statement")), "reason": clean(e.get("reason", ""), 300)} for e in edits]}


def parse_architecture(text: str) -> dict[str, Any]:
    """Only checks the shape. `architecture.check` decides whether the architecture is valid."""
    try:
        data = json.loads(text)
        layers: Layers = data["layers"]
        if not isinstance(layers, list) or not all(isinstance(x, dict) for x in layers):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        raise Problem("Invalid proposal: the LLM did not reply in the requested format.",
                      "Proposta no vàlida: l'LLM no ha respost amb el format demanat.", 502) from None
    return {"summary": clean(data.get("summary", ""), 600),
            "layers": [{"units": x.get("units"), "activation": name(x.get("activation")), "reason": clean(x.get("reason", ""), 300)}
                       for x in layers]}
