import json

import httpx
import pytest

from test_app import CHANGE, FakeLLM, api, fake, make, wait  # noqa: F401
from test_rounds import M

from weightspace.llm import DEFAULTS, LLM

REPLY = {"summary": "s", "changes": [{"param": "capa1.weight", "index": [0, 1], "value": 1.5, "reason": "r"}]}


def preview(c, provider, **kw):
    return c.post(f"{M}/preview", json={"provider": provider, "model": "m", "base": "original", "goal": "g", **kw})


@pytest.mark.parametrize("provider,sent", [
    ("claude", lambda b: b["output_config"]["effort"]),
    ("ollama", lambda b: b["reasoning_effort"]),
])
def test_l_effort_escollit_s_envia_i_queda_al_registre(api, fake, provider, sent):
    fake.reply = REPLY
    pre = preview(api, provider, effort="low").json()
    assert sent(pre["request"]) == "low"
    job = wait(api, api.post(f"/api/previews/{pre['id']}/send"))
    assert sent(json.loads(fake.requests[-1].content)) == "low"
    assert job["result"]["effort"] == "low"


@pytest.mark.parametrize("provider", ["claude", "ollama"])
def test_per_defecte_no_s_envia_cap_effort(api, provider):
    body = preview(api, provider).json()["request"]
    assert "reasoning_effort" not in body and "effort" not in body.get("output_config", {})


def test_un_nivell_desconegut_es_rebutja(api):
    assert preview(api, "claude", effort="enorme").status_code == 422


def test_la_iteracio_automatica_fa_servir_l_effort(api):
    r = preview(api, "claude", goal="", effort="max", auto={"criteria": [{"metric": "accuracy", "target": 100}], "limits": {"rounds": 1}})
    assert r.status_code == 200, r.text
    assert r.json()["request"]["output_config"]["effort"] == "max"


def test_els_nivells_de_cada_model():
    caps = {"effort": {"supported": True, "low": {"supported": True}, "medium": {"supported": True},
                       "high": {"supported": True}, "xhigh": {"supported": False}, "max": {"supported": True}}}

    def serve(r):
        return httpx.Response(200, json={"data": [{"id": "a", "max_tokens": 32000, "capabilities": caps}, {"id": "b", "capabilities": None}]})

    llm = LLM(DEFAULTS, httpx.MockTransport(serve))
    claude = llm.status({**DEFAULTS[0], "key_env": ""})
    assert [m["efforts"] for m in claude["models"]] == [["low", "medium", "high", "max"], []]
    assert [m["max_tokens"] for m in claude["models"]] == [32000, None]
    ollama = llm.status(DEFAULTS[1])
    assert ollama["models"][0]["efforts"] == ["low", "medium", "high"]


def test_resposta_tallada_suggereix_baixar_l_effort(api, fake):
    fake.reply, fake.stop = REPLY, "max_tokens"
    pre = preview(api, "claude", effort="max").json()
    job = wait(api, api.post(f"/api/previews/{pre['id']}/send"))
    assert job["status"] == "failed" and "effort més baix" in job["error"]
