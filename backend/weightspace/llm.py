"""LLM editors: Claude (API d'Anthropic) i qualsevol servidor compatible amb l'API d'OpenAI."""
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
from .problem import Problem

ANTHROPIC_VERSION = "2026-10-21"
MAX_CHANGES = 64  # Per defecte; es pot canviar a cada petició.
MAX_PARAMS = 4000
MAX_TOKENS = 64000  # Per defecte amb Claude; es pot canviar a cada petició. Inclou el raonament.
IDLE = 300  # Segons sense rebre res abans de donar la connexió per perduda.
EFFORTS = ("low", "medium", "high", "xhigh", "max")
# L'API compatible amb OpenAI no diu quins nivells admet cada model: s'ofereixen els tres comuns.
OPENAI_EFFORTS = EFFORTS[:3]

# Dòlars per milió de tokens, consultats el 25-12-2026 a platform.claude.com/docs/en/about-claude/pricing.
# Només omplen el formulari: l'usuari els pot corregir.
PRICES = {
    "claude-fable-5-2": (8, 40),
    "claude-opus-5-6": (4, 20), "claude-opus-5-5": (4, 20), "claude-opus-5": (5, 25),
    "claude-sonnet-5-6": (2, 10), "claude-sonnet-5-5": (2, 10),
    "claude-haiku-5-5": (0.1, 0.5),
}

DEFAULTS = [
    {"id": "claude", "label": "Claude (API d'Anthropic)", "kind": "claude",
     "base_url": "https://api.anthropic.com/v1", "key_env": "ANTHROPIC_API_KEY"},
    {"id": "ollama", "label": "Ollama", "kind": "openai", "base_url": "http://localhost:11434/v1"},
]

SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["summary", "changes"],
    "properties": {
        "summary": {"type": "string"},
        "changes": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["param", "index", "value", "reason"],
            "properties": {"param": {"type": "string"},
                           "index": {"type": "array", "items": {"type": "integer"}},
                           "value": {"type": "number"}, "reason": {"type": "string"}}}}},
}

SYSTEM = """Ets l'editor de pesos de WeightSpace Lab. Proposes una millora per a una xarxa neuronal: una llista de canvis de pesos.
Respon només amb un JSON: {"summary": text, "changes": [{"param": nom, "index": posició, "value": número, "reason": text}]}.
- index té dos enters per a un weight i un enter per a un bias, començant per 0.
- value és el valor nou, no la diferència. Ha d'estar entre -100 i 100.
- Com a màxim MAX_CHANGES canvis, sense repetir cap posició. Prefereix pocs canvis ben justificats.
- reason explica en una frase curta, en català, què ha de fer el canvi.
- Si reps el resultat d'una millora anterior, aprèn de què ha arreglat i què ha espatllat. Torna sempre la millora
  completa sobre els pesos de partida: el que no hi surti torna al valor de partida.
- No afirmis que la proposta funciona: això ho mesurarà l'avaluació."""


ARCH_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["summary", "layers"],
    "properties": {
        "summary": {"type": "string"},
        "layers": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["units", "activation", "reason"],
            "properties": {"units": {"type": "integer"}, "activation": {"type": "string"}, "reason": {"type": "string"}}}}},
}

ARCH_SYSTEM = """Ets el dissenyador d'arquitectures de WeightSpace Lab. Proposes les capes ocultes d'un MLP per a una tasca.
Respon només amb un JSON: {"summary": text, "layers": [{"units": enter, "activation": text, "reason": text}]}.
- layers són les capes ocultes, de l'entrada a la sortida. Una llista buida és una xarxa sense capes ocultes.
- L'entrada i la sortida les fixa la tasca. No les hi posis.
- Mida màxima: LIMITS, comptant pesos i biaixos.
- activation és un nom d'aquesta llista: NAMES.
  També pot ser una fórmula amb x, nombres, + - * / **, parèntesis i FUNCTIONS (min i max, amb dos arguments).
  Per exemple: x * sigmoid(1.5 * x). Com a màxim CHARS caràcters. Es calcula valor a valor i s'ha de poder derivar.
- reason explica en una frase curta, en català, per què la capa és així o per què ha canviat.
- summary resumeix la idea en una o dues frases, en català.
- La xarxa s'entrena des de zero amb una recepta fixa, igual que la de comparació. No la pots canviar.
- Si reps resultats d'altres arquitectures, aprèn-ne. No tornis a proposar cap arquitectura ja provada.
- No afirmis que la proposta és millor: això ho mesurarà l'avaluació."""


@dataclass(frozen=True)
class Task:
    """Què se li demana a l'LLM: les instruccions i la forma de la resposta."""
    system: str
    schema: dict[str, Any]
    name: str


def weights_task(max_changes: int) -> Task:
    return Task(SYSTEM.replace("MAX_CHANGES", str(max_changes)), SCHEMA, "millora")


def architecture_task(size: Size, max_edits: int | None) -> Task:
    limits = [f"{num(n)} {text}" for n, text in ((size.layers, "capes ocultes"), (size.units, "neurones per capa"),
                                                 (min(size.params or CEILING, CEILING), "paràmetres")) if n is not None]
    system = (ARCH_SYSTEM.replace("LIMITS", ", ".join(limits)).replace("NAMES", ", ".join(NAMED))
              .replace("FUNCTIONS", ", ".join(FUNCTIONS)).replace("CHARS", str(MAX_CHARS)))
    if max_edits is not None:
        system += (f"\n- Fes com a màxim {max_edits} canvis respecte de l'arquitectura de partida. Compta com a canvi afegir o treure "
                   "una capa, canviar-ne l'amplada o canviar-ne l'activació.")
    return Task(system, ARCH_SCHEMA, "arquitectura")


class Failure(Problem):
    """Error de l'API. `retry`: val la pena repetir. `charged`: la resposta havia començat i es pot cobrar."""

    def __init__(self, message: str, status: int, retry: bool = False, charged: bool = False):
        super().__init__(message, status)
        self.retry, self.charged = retry, charged


def load_providers(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text("utf-8")) if path.exists() else DEFAULTS


def read_secrets(path: Path | None) -> dict[str, str]:
    """Llegeix línies NOM=valor. Ignora les buides, els comentaris i les cometes del voltant."""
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
    """Els nivells d'effort que l'API d'Anthropic declara per a un model."""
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
            raise Problem("Aquest proveïdor d'LLM no està configurat.", 404)
        return self.providers[pid]

    def _headers(self, p: dict[str, Any]) -> dict[str, str]:
        h = {}
        name = p.get("key_env") or ""
        # Es torna a llegir a cada petició: canviar una clau no demana reiniciar.
        key = os.environ.get(name, "").strip() or read_secrets(self.secrets).get(name, "")
        if p.get("key_env") and not key:
            raise Failure(f"Falta la clau. Escriu {p['key_env']}=la-teva-clau al fitxer .secrets.", 503)
        if key:
            h["Authorization"] = f"Bearer {key}"
        if p["kind"] == "claude":
            h["anthropic-version"] = ANTHROPIC_VERSION
        return h

    @contextmanager
    def _open(self, p: dict[str, Any], method: str, path: str, timeout: float | None, **kw) -> Iterator[httpx.Response]:
        """Obre la resposta sense llegir-la i tradueix els errors, també els que surten mentre es llegeix."""
        headers = self._headers(p)
        try:
            # Un servidor local no ha de passar mai per un proxy de l'entorn.
            with (httpx.Client(transport=self.transport, timeout=httpx.Timeout(timeout, connect=30),
                               trust_env=not is_local(p["base_url"])) as c,
                  c.stream(method, p["base_url"].rstrip("/") + path, headers=headers, **kw) as r):
                self._check(p, r)
                yield r
        except httpx.ConnectError:
            raise Failure(f"No s'ha pogut connectar amb {p['label']} a {p['base_url']}. Comprova que estigui en marxa.", 503, True)
        except httpx.TimeoutException:
            raise late(p)
        except httpx.HTTPError:
            raise Failure(f"S'ha tallat la connexió amb {p['label']}. Torna-ho a provar.", 503, True, True)

    def _check(self, p: dict[str, Any], r: httpx.Response) -> None:
        if r.status_code >= 400:
            r.read()
        if r.status_code in (401, 403):
            raise Failure(f"{p['label']} ha rebutjat la clau. Revisa {p.get('key_env') or 'la configuració'}.", 502)
        if r.status_code == 429:
            raise Failure(f"{p['label']} ha arribat al límit de peticions. Espera una mica i torna-ho a provar.", 502, True)
        if r.status_code >= 400:
            try:
                err = r.json()["error"]
                detail = str(err["message"] if isinstance(err, dict) else err)[:300]
            except Exception:
                detail = "sense detalls"
            raise Failure(f"{p['label']} ha respost amb l'error {r.status_code}: {detail}", 502,
                          r.status_code == 408 or r.status_code >= 500)

    def _call(self, p: dict[str, Any], method: str, path: str, timeout: float | None, **kw) -> dict[str, Any]:
        with self._open(p, method, path, timeout, **kw) as r:
            r.read()
            try:
                return r.json()
            except ValueError:
                raise Failure(f"{p['label']} ha tornat una resposta que no és JSON.", 502, charged=True)

    def _stream(self, p: dict[str, Any], body: dict[str, Any], wait: float | None, check: Callable[[], None]) -> dict[str, Any]:
        """Llegeix la resposta de Claude a mesura que arriba. Una resposta llarga d'un sol cop podria tallar-se."""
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
                    detail = str((e.get("error") or {}).get("message") or "sense detalls")[:300]
                    raise Failure(f"{p['label']} ha interromput la resposta: {detail}", 502, True, True)
                elif kind == "message_stop":
                    return {"text": texts[max(texts)] if texts else "", "stop_reason": stop, "usage": usage}
        raise Failure(f"S'ha tallat la connexió amb {p['label']}. Torna-ho a provar.", 503, True, True)

    def status(self, p: dict[str, Any]) -> dict[str, Any]:
        out = {"id": p["id"], "label": p["label"], "local": is_local(p["base_url"]),
               "host": urlsplit(p["base_url"]).netloc, "models": [], "error": None}
        try:
            query = "?limit=100" if p["kind"] == "claude" else ""
            data = self._call(p, "GET", "/models" + query, 6).get("data") or []
            out["models"] = [{"id": m["id"], "name": m.get("display_name") or m["id"],
                              "price": price_of(m["id"]) if p["kind"] == "claude" else None,
                              "max_tokens": (m.get("max_tokens") or None) if p["kind"] == "claude" else None,
                              "efforts": efforts_of(m) if p["kind"] == "claude" else list(OPENAI_EFFORTS)}
                             for m in data]
            if not data:
                out["error"] = f"{p['label']} no té cap model disponible."
        except Problem as e:
            out["error"] = e.message
        return out

    def body(self, p: dict[str, Any], model: str, user: str, max_tokens: int | None = None,
             effort: str | None = None, max_changes: int = MAX_CHANGES, task: Task | None = None) -> dict[str, Any]:
        """El que no es tria no s'envia. Només Claude exigeix un màxim de tokens."""
        task = task or weights_task(max_changes)
        if p["kind"] == "claude":
            return {"model": model, "max_tokens": max_tokens or MAX_TOKENS, "stream": True, "system": task.system,
                    "messages": [{"role": "user", "content": user}],
                    "output_config": {"format": {"type": "json_schema", "schema": task.schema},
                                      **({"effort": effort} if effort else {})}}
        # OpenAI ha canviat el nom del camp; els altres servidors compatibles fan servir el d'abans.
        cap = "max_completion_tokens" if urlsplit(p["base_url"]).hostname == "api.openai.com" else "max_tokens"
        return {"model": model, **({"reasoning_effort": effort} if effort else {}), **({cap: max_tokens} if max_tokens else {}),
                "messages": [{"role": "system", "content": task.system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": task.name, "strict": True, "schema": task.schema}}}

    def ask(self, p: dict[str, Any], body: dict[str, Any], wait: float | None = None,
            check: Callable[[], None] = lambda: None) -> Reply:
        """Envia la petició. `check` es crida mentre arriba la resposta de Claude i pot llançar per abandonar-la. Els errors de l'API surten com a Problem; una resposta tallada, a Reply.error."""
        if p["kind"] == "claude":
            r = self._stream(p, body, wait, check)
            u = r.get("usage") or {}
            tokens = [sum(u.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")),
                      u.get("output_tokens") or 0]
            text, error = r["text"], None
            if r.get("stop_reason") != "end_turn":
                hint = " Prova un effort més baix, més tokens màxims o menys canvis per proposta." if r.get("stop_reason") == "max_tokens" else ""
                error = f"Claude no ha acabat la proposta (motiu: {r.get('stop_reason')}). No s'ha afegit res a la millora.{hint}"
        else:
            r = self._call(p, "POST", "/chat/completions", wait, json=body)
            u = r.get("usage") or {}
            tokens, error = [u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0], None
            try:
                text = r["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError):
                text = ""
        return Reply(text, {"input": tokens[0], "output": tokens[1]} if any(tokens) else None, error)


def late(p: dict[str, Any]) -> Failure:
    return Failure(f"{p['label']} no ha respost a temps. Torna-ho a provar, dona-li més temps o tria un altre model.", 504, True, True)


@dataclass
class Reply:
    text: str
    usage: dict[str, int] | None
    error: str | None

    def proposal(self, max_changes: int = MAX_CHANGES) -> dict[str, Any]:
        if self.error:
            raise Problem(self.error, 502)
        return parse(self.text, max_changes)

    def architecture(self) -> dict[str, Any]:
        if self.error:
            raise Problem(self.error.replace("No s'ha afegit res a la millora. ", "").replace(" o menys canvis per proposta", ""), 502)
        return parse_architecture(self.text)


def clean(value: Any, most: int) -> str:
    """Text de l'LLM que sempre es pot desar i enviar: un caràcter a mitges no es pot escriure en UTF-8."""
    return str(value).encode("utf-8", "replace").decode()[:most]


def name(value: Any) -> Any:
    return clean(value, 10_000) if isinstance(value, str) else value


def parse(text: str, max_changes: int = MAX_CHANGES) -> dict[str, Any]:
    bad = "Proposta no vàlida: {}. No s'ha afegit res a la millora."
    try:
        data = json.loads(text)
    except ValueError:
        raise Problem(bad.format("l'LLM no ha respost amb el format demanat"), 502)
    changes = data.get("changes") if isinstance(data, dict) else None
    if not isinstance(changes, list) or not all(isinstance(c, dict) for c in changes):
        raise Problem(bad.format("no hi ha cap llista de canvis"), 502)
    if not changes:
        raise Problem("L'LLM no ha proposat cap canvi. Prova d'escriure un objectiu més concret.", 502)
    if len(changes) > max_changes:
        raise Problem(bad.format(f"té {len(changes)} canvis i el màxim és {max_changes}"), 502)
    return {"summary": clean(data.get("summary", ""), 600),
            "changes": [{"param": name(c.get("param")), "index": c.get("index"), "after": c.get("value"),
                         "reason": clean(c.get("reason", ""), 300)} for c in changes]}


def parse_architecture(text: str) -> dict[str, Any]:
    """Només en mira la forma. Si l'arquitectura és vàlida, ho decideix `architecture.check`."""
    try:
        data = json.loads(text)
        layers: Layers = data["layers"]
        if not isinstance(layers, list) or not all(isinstance(x, dict) for x in layers):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        raise Problem("Proposta no vàlida: l'LLM no ha respost amb el format demanat.", 502) from None
    return {"summary": clean(data.get("summary", ""), 600),
            "layers": [{"units": x.get("units"), "activation": name(x.get("activation")), "reason": clean(x.get("reason", ""), 300)}
                       for x in layers]}
