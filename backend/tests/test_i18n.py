"""English by default, Catalan on request, and English for whatever the LLM reads."""
import re
from pathlib import Path

import pytest

from test_app import FakeLLM, api, evaluate, fake, make, propose, wait  # noqa: F401
from weightspace import i18n

CA = {"Accept-Language": "ca"}


@pytest.fixture(autouse=True)
def english(monkeypatch):
    monkeypatch.setattr(i18n, "DEFAULT", "en")


@pytest.mark.parametrize("header,code", [("", None), ("*", None), ("ca", "ca"), ("ca-ES,ca;q=0.9,en;q=0.8", "ca"),
                                         ("en-GB", "en"), ("es-ES,ca;q=0.5", "en")])
def test_requested_language(header, code):
    assert i18n.requested(header) == code


def test_messages_and_labels_follow_the_request(api):
    assert api.get("/api/models/nope").json()["error"] == "Model “nope” was not found."
    assert api.get("/api/models/nope", headers=CA).json()["error"] == "No s'ha trobat el model «nope»."
    en, ca = api.get("/api/models/mlp-2d").json(), api.get("/api/models/mlp-2d", headers=CA).json()
    assert [x["name"] for x in en["structure"]["layers"]] == ["Layer 1", "Layer 2", "Output"]
    assert [x["name"] for x in ca["structure"]["layers"]] == ["Capa 1", "Capa 2", "Sortida"]
    assert en["metrics"][0]["label"] == "Validation accuracy" and ca["metrics"][0]["label"] == "Precisió de validació"


def test_a_job_speaks_the_language_of_whoever_started_it(api, fake):
    fake.reply = "not json"
    for headers, words in (({}, "requested format"), (CA, "format demanat")):
        api.headers.update({"Accept-Language": headers.get("Accept-Language", "en")})
        assert words in propose(api)[1]["error"]


@pytest.mark.parametrize("code,language", [("en", "English"), ("ca", "Catalan")])
def test_the_llm_reads_english_and_explains_in_the_chosen_language(api, code, language):
    api.headers["Accept-Language"] = code
    request = propose(api)[0]["request"]
    assert f"write them in {language}" in request["system"]
    text = request["messages"][0]["content"].split("User's goal:")[0]
    assert not re.search("[àèéíòóúç]", request["system"] + text)


def test_example_env_file_is_in_english():
    assert "Copy this file" in (Path(__file__).parents[2] / ".secrets.example").read_text("utf-8")
