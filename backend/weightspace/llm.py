"""LLM editors: Claude (API d'Anthropic) i qualsevol servidor compatible amb l'API d'OpenAI."""
from __future__ import annotations

import ipaddress
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from .store import Problem

ANTHROPIC_VERSION = "2026-10-21"
MAX_CHANGES = 64
MAX_PARAMS = 4000
MAX_TOKENS = 16000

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

SYSTEM = f"""Ets l'editor de pesos de WeightSpace Lab. Proposes un pegat petit per a una xarxa neuronal.
Respon només amb un JSON: {{"summary": text, "changes": [{{"param": nom, "index": posició, "value": número, "reason": text}}]}}.
- index té dos enters per a un weight i un enter per a un bias, començant per 0.
- value és el valor nou, no la diferència. Ha d'estar entre -100 i 100.
- Com a màxim {MAX_CHANGES} canvis, sense repetir cap posició. Prefereix pocs canvis ben justificats.
- reason explica en una frase curta, en català, què ha de fer el canvi.
- Si reps el resultat d'un pegat anterior, aprèn de què ha arreglat i què ha espatllat. Torna sempre el pegat
  complet sobre els pesos de partida: el que no hi surti torna al valor de partida.
- No afirmis que el pegat millora el model: això ho mesurarà l'avaluació."""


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
            raise Problem(f"Falta la clau. Escriu {p['key_env']}=la-teva-clau al fitxer .secrets.", 503)
        if key:
            h["Authorization"] = f"Bearer {key}"
        if p["kind"] == "claude":
            h["anthropic-version"] = ANTHROPIC_VERSION
        return h

    def _call(self, p: dict[str, Any], method: str, path: str, timeout: float, **kw) -> dict[str, Any]:
        headers = self._headers(p)
        try:
            # Un servidor local no ha de passar mai per un proxy de l'entorn.
            with httpx.Client(transport=self.transport, timeout=timeout,
                              trust_env=not is_local(p["base_url"])) as c:
                r = c.request(method, p["base_url"].rstrip("/") + path, headers=headers, **kw)
        except httpx.TimeoutException:
            raise Problem(f"{p['label']} no ha respost a temps. Torna-ho a provar o tria un altre model.", 504)
        except httpx.HTTPError:
            raise Problem(f"No s'ha pogut connectar amb {p['label']} a {p['base_url']}. Comprova que estigui en marxa.", 503)
        if r.status_code in (401, 403):
            raise Problem(f"{p['label']} ha rebutjat la clau. Revisa {p.get('key_env') or 'la configuració'}.", 502)
        if r.status_code == 429:
            raise Problem(f"{p['label']} ha arribat al límit de peticions. Espera una mica i torna-ho a provar.", 502)
        if r.status_code >= 400:
            try:
                err = r.json()["error"]
                detail = str(err["message"] if isinstance(err, dict) else err)[:300]
            except Exception:
                detail = "sense detalls"
            raise Problem(f"{p['label']} ha respost amb l'error {r.status_code}: {detail}", 502)
        try:
            return r.json()
        except ValueError:
            raise Problem(f"{p['label']} ha tornat una resposta que no és JSON.", 502)

    def status(self, p: dict[str, Any]) -> dict[str, Any]:
        out = {"id": p["id"], "label": p["label"], "local": is_local(p["base_url"]),
               "host": urlsplit(p["base_url"]).netloc, "models": [], "error": None}
        try:
            query = "?limit=100" if p["kind"] == "claude" else ""
            data = self._call(p, "GET", "/models" + query, 6).get("data") or []
            out["models"] = [{"id": m["id"], "name": m.get("display_name") or m["id"],
                              "price": price_of(m["id"]) if p["kind"] == "claude" else None} for m in data]
            if not data:
                out["error"] = f"{p['label']} no té cap model disponible."
        except Problem as e:
            out["error"] = e.message
        return out

    def body(self, p: dict[str, Any], model: str, user: str, max_tokens: int = MAX_TOKENS) -> dict[str, Any]:
        if p["kind"] == "claude":
            return {"model": model, "max_tokens": max_tokens, "system": SYSTEM,
                    "messages": [{"role": "user", "content": user}],
                    "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}}}
        return {"model": model,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "pegat", "strict": True, "schema": SCHEMA}}}

    def ask(self, p: dict[str, Any], body: dict[str, Any], timeout: float = 300) -> Reply:
        """Envia la petició. Els errors de l'API surten com a Problem; una resposta tallada, a Reply.error."""
        if p["kind"] == "claude":
            r = self._call(p, "POST", "/messages", timeout, json=body)
            u = r.get("usage") or {}
            tokens = [sum(u.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")),
                      u.get("output_tokens") or 0]
            texts = [b.get("text", "") for b in r.get("content", []) if b.get("type") == "text"]
            text, error = texts[-1] if texts else "", None
            if r.get("stop_reason") != "end_turn":
                error = f"Claude no ha acabat la proposta (motiu: {r.get('stop_reason')}). No s'ha afegit res al pegat."
        else:
            r = self._call(p, "POST", "/chat/completions", timeout, json=body)
            u = r.get("usage") or {}
            tokens, error = [u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0], None
            try:
                text = r["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError):
                text = ""
        return Reply(text, {"input": tokens[0], "output": tokens[1]} if any(tokens) else None, error)

    def propose(self, p: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
        return self.ask(p, body).proposal()


@dataclass
class Reply:
    text: str
    usage: dict[str, int] | None
    error: str | None

    def proposal(self) -> dict[str, Any]:
        if self.error:
            raise Problem(self.error, 502)
        return parse(self.text)


def parse(text: str) -> dict[str, Any]:
    bad = "Proposta no vàlida: {}. No s'ha afegit res al pegat."
    try:
        data = json.loads(text)
    except ValueError:
        raise Problem(bad.format("l'LLM no ha respost amb el format demanat"), 502)
    changes = data.get("changes") if isinstance(data, dict) else None
    if not isinstance(changes, list) or not all(isinstance(c, dict) for c in changes):
        raise Problem(bad.format("no hi ha cap llista de canvis"), 502)
    if not changes:
        raise Problem("L'LLM no ha proposat cap canvi. Prova d'escriure un objectiu més concret.", 502)
    if len(changes) > MAX_CHANGES:
        raise Problem(bad.format(f"té {len(changes)} canvis i el màxim és {MAX_CHANGES}"), 502)
    return {"summary": str(data.get("summary", ""))[:600],
            "changes": [{"param": c.get("param"), "index": c.get("index"), "after": c.get("value"),
                         "reason": str(c.get("reason", ""))[:300]} for c in changes]}
