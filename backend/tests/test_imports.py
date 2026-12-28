"""Importing a model: what is taken from the files that arrive, and what is never let in."""
import errno
import io
import os
import threading
import time
import zipfile
from collections import namedtuple
from dataclasses import dataclass

import pytest
import torch
from safetensors.torch import save_file

from test_app import fake, make  # noqa: F401
from weightspace import card as cards
from weightspace import imports
from weightspace.problem import Problem

STATE = {"0.weight": torch.ones(3, 2), "0.bias": torch.zeros(3)}
CARD = 'name = "Digits"\ntask = "other"\n[network]\nkind = "layers"\n[[network.layers]]\ntype = "linear"\nparams = "0"\n'


def pt(state=STATE):
    out = io.BytesIO()
    torch.save(state, out)
    return out.getvalue()


def zipped(files, compression=zipfile.ZIP_DEFLATED):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression) as z:
        for name, raw in files.items():
            z.writestr(name, raw)
    return out.getvalue()


@pytest.fixture
def api(make):
    return make()


def start(c, **files):
    iid = c.post("/api/imports").json()["id"]
    for name, raw in files.items():
        assert c.put(f"/api/imports/{iid}/files/{name.replace('__', '.')}", content=raw).status_code == 200
    return iid


def inspect(c, iid):
    return c.post(f"/api/imports/{iid}/inspect")


def save(c, iid, name="net", card=None):
    return c.post(f"/api/imports/{iid}", json={"name": name, "card": card})


def test_a_file_and_its_card(api, tmp_path):
    iid = start(api, model__pt=pt(), model__toml=CARD)
    r = api.put(f"/api/imports/{iid}/files/model.toml", content=CARD)
    assert r.json() == {"files": [{"name": "model.pt", "bytes": len(pt())}, {"name": "model.toml", "bytes": len(CARD)}]}
    seen = inspect(api, iid).json()
    assert seen["name"] == seen["free_name"] == "Digits" and not seen["exists"] and seen["card"]["name"] == "Digits"
    assert seen["bytes"] == len(pt()) + len(CARD) and seen["structure"]["layers"][0]["outputs"] == 3
    assert not (tmp_path / "models").exists()
    assert save(api, iid, "digits", seen["card"]).json() == {"name": "digits"}
    assert (tmp_path / "models/digits/model.toml").read_text() == CARD  # As it came, comments and all.
    assert (tmp_path / "models/digits/model.pt").read_bytes() == pt()
    assert api.get("/api/models").json() == ["digits"] and not list((tmp_path / "imports").iterdir())
    assert inspect(api, iid).status_code == 404


def test_without_a_card_it_is_named_after_the_file(api, tmp_path):
    save_file(STATE, tmp_path / "w.safetensors")
    iid = start(api, **{"my net (final)__safetensors": (tmp_path / "w.safetensors").read_bytes()})
    seen = inspect(api, iid).json()
    assert seen["name"] == "my net -final" and seen["card"]["name"] == seen["name"]
    seen["card"]["task"] = "regression"
    assert save(api, iid, seen["name"], seen["card"]).status_code == 200
    assert api.get("/api/models/my net -final").json()["card"]["task"] == "regression"


def test_names(api, tmp_path):
    (tmp_path / "versions/old").mkdir(parents=True)
    (tmp_path / "versions/old/v1.json").write_text("{}")
    assert save(api, start(api, net__pt=pt())).status_code == 200
    iid = start(api, net__pt=pt())
    seen = inspect(api, iid).json()
    assert seen["exists"] and seen["name"] == "net" and seen["free_name"] == "net 2"
    for name, status in (("net", 409), ("NET", 409), ("old", 409), ("../x", 422), ("a/b", 422), ("con", 422), (".x", 422), ("", 422)):
        assert save(api, iid, name).status_code == status, name
    assert save(api, iid, "net 2").status_code == 200
    assert sorted(p.name for p in (tmp_path / "models").iterdir()) == ["net", "net 2"]


def test_a_card_that_does_not_fit_saves_nothing(api, tmp_path):
    iid = start(api, net__pt=pt())
    card = inspect(api, iid).json()["card"]
    card["network"]["layers"][0]["params"] = "9"
    assert save(api, iid, "net", card).status_code == 422
    assert not list((tmp_path / "models").glob("*")) and inspect(api, iid).status_code == 200


@pytest.mark.parametrize("name", ["..%2Fx.pt", "%2Ftmp%2Fx.pt", "a%5Cb.pt", "a%2Fb.pt", ".x.pt", "c:x.pt", "con.pt", "x.pt.", "x.exe",
                                  "x" * 201 + ".pt", "a%00.pt"])
def test_only_plain_file_names(api, tmp_path, name):
    iid = start(api)
    r = api.put(f"/api/imports/{iid}/files/{name}", content=b"x")
    assert r.status_code == 422, r.text
    assert not list((tmp_path / "imports" / iid).iterdir()) and not list(tmp_path.rglob("x.pt"))


SPEC = 'name = "FDD"\ntask = "regression"\ndata = "data.npz"\n'
CODE = "def build():\n    raise SystemExit('no code may run')\n"


@pytest.fixture
def allowing(tmp_path):
    """The application passes `allow_code` on by itself only once it takes it: here the library is called."""
    lib = imports.Imports(tmp_path)  # Which clears the sessions there are: it comes before the first one.
    return lambda iid, name="net", card=None, allow=True: lib.save(iid, name, card, threading.Lock(), allow)


def test_loose_code_needs_to_be_allowed(api, tmp_path, allowing):
    iid = start(api, net__pt=pt(), network__py=CODE)
    seen = inspect(api, iid).json()
    assert seen["code"] == {"network.py": CODE} and seen["evaluation"] is None
    r = save(api, iid)
    assert r.status_code == 409 and "codi" in r.json()["error"] and not (tmp_path / "models").exists()
    assert allowing(iid) == "net"
    assert sorted(p.name for p in (tmp_path / "models/net").iterdir()) == ["model.toml", "net.pt", "network.py"]


@pytest.mark.parametrize("folder", ["", "my model/"])
def test_a_package_with_code_and_evaluation(api, tmp_path, allowing, folder):
    package = zipped({f"{folder}model.toml": CARD, f"{folder}weights.pt": pt(), f"{folder}network.py": CODE,
                      f"{folder}evaluation/evaluation.toml": SPEC, f"{folder}evaluation/helper.py": "A = 1\n",
                      f"{folder}evaluation/data.npz": b"data", f"{folder}__pycache__/a.pyc": b"x"})
    iid = start(api, m__zip=package)
    seen = inspect(api, iid).json()
    assert seen["code"] == {"network.py": CODE, "evaluation/helper.py": "A = 1\n"} and seen["evaluation"] == {"name": "FDD", "data": True}
    with pytest.raises(Problem):
        allowing(iid, allow=False)
    assert not (tmp_path / "evaluations").exists()
    allowing(iid, "one", seen["card"])
    assert sorted(p.name for p in (tmp_path / "models/one").iterdir()) == ["model.toml", "network.py", "weights.pt"]
    assert 'evaluation = "fdd"' in (tmp_path / "models/one/model.toml").read_text()
    assert sorted(p.name for p in (tmp_path / "evaluations/fdd").iterdir()) == ["data.npz", "evaluation.toml", "helper.py"]
    # The same one again is reused, and one that measures otherwise is another.
    allowing(start(api, m__zip=package), "two")
    assert [p.name for p in (tmp_path / "evaluations").iterdir()] == ["fdd"]
    other = zipped({"model.toml": CARD, "weights.pt": pt(), "evaluation/evaluation.toml": SPEC, "evaluation/data.npz": b"other"})
    allowing(start(api, m__zip=other), "three")
    assert 'evaluation = "fdd-2"' in (tmp_path / "models/three/model.toml").read_text()
    assert 'name = "FDD 2"' in (tmp_path / "evaluations/fdd-2/evaluation.toml").read_text()


def test_a_package_without_its_data(api, tmp_path, allowing):
    packed = {"model.toml": CARD, "weights.pt": pt(), "evaluation/evaluation.toml": SPEC}
    iid = start(api, m__zip=zipped(packed))
    seen = inspect(api, iid).json()
    assert seen["evaluation"] == {"name": "FDD", "data": False} and "no porta les dades" in seen["notes"][-1]["text"]
    allowing(iid, "one")
    allowing(start(api, m__zip=zipped(packed | {"evaluation/data.npz": b"data"})), "two")  # One with data is not the one without.
    allowing(start(api, m__zip=zipped(packed)), "three")
    assert sorted(p.name for p in (tmp_path / "evaluations").iterdir()) == ["fdd", "fdd-2"]
    assert 'evaluation = "fdd"' in (tmp_path / "models/three/model.toml").read_text()


def test_nothing_is_added_when_the_model_is_not_saved(api, tmp_path, allowing, monkeypatch):
    iid = start(api, m__zip=zipped({"model.toml": CARD, "weights.pt": pt(), "evaluation/evaluation.toml": SPEC}))

    def fail(*_):
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setattr(imports.os, "rename", lambda a, b: fail() if "models" in str(b) else os.replace(a, b))
    with pytest.raises(Problem) as e:
        allowing(iid)
    assert e.value.status == 507 and not list((tmp_path / "evaluations").iterdir())
    assert inspect(api, iid).status_code == 200


def test_a_bad_evaluation_is_explained(api):
    iid = start(api, m__zip=zipped({"model.toml": CARD, "weights.pt": pt(), "evaluation/evaluation.toml": 'name = "a"\ntsk = 1\n'}))
    r = inspect(api, iid)
    assert r.status_code == 422 and "evaluation/evaluation.toml, línia 2" in r.json()["error"]


def test_the_interpreter_stays_behind(api, tmp_path, allowing, monkeypatch):
    """With the key of the card that `card.py` gets apart from this."""
    @dataclass(kw_only=True)
    class Network(cards.Network):
        python: str = ""

    monkeypatch.setattr(cards, "Network", Network)
    original = cards.read

    def read(text):
        out = original(text.replace('python = "C:/python.exe"\n', ""))
        if "python.exe" in text:
            out.network.python = "C:/python.exe"
        return out

    monkeypatch.setattr(cards, "read", read)
    with_python = CARD.replace('kind = "layers"\n', 'kind = "layers"\npython = "C:/python.exe"\n')
    iid = start(api, net__pt=pt(), model__toml=with_python)
    seen = inspect(api, iid).json()
    assert seen["card"]["network"]["python"] == "" and "intèrpret" in seen["notes"][-1]["text"]
    allowing(iid)
    assert "python.exe" not in (tmp_path / "models/net/model.toml").read_text()


def test_names_that_differ_in_capitals(api):
    iid = start(api, net__pt=pt(), a__py="x", A__py="x")
    r = inspect(api, iid)
    assert r.status_code == 422 and "majúscules" in r.json()["error"]


def test_a_link_in_a_zip(api):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("model.toml", CARD)
        z.writestr("weights.pt", pt())
        link = zipfile.ZipInfo("network.py")
        link.external_attr = 0o120777 << 16
        z.writestr(link, "/etc/passwd")
    assert inspect(api, start(api, m__zip=out.getvalue())).status_code == 422


@pytest.mark.parametrize("folder", ["", "my model/"])
def test_a_package(api, tmp_path, folder):
    iid = start(api, digits__zip=zipped({f"{folder}model.toml": CARD, f"{folder}weights.pt": pt(), "__MACOSX/x": "x",
                                         f"{folder}.DS_Store": "x"}))
    seen = inspect(api, iid)
    assert seen.status_code == 200 and seen.json()["name"] == "digits" and seen.json()["files"] == ["digits.zip"]
    assert save(api, iid, "digits").status_code == 200
    assert sorted(p.name for p in (tmp_path / "models/digits").iterdir()) == ["model.toml", "weights.pt"]


ZIPS = {
    "climbs": {"../model.toml": CARD, "weights.pt": pt()},
    "climbs inside": {"a/../../model.toml": CARD, "weights.pt": pt()},
    "backslashes": {"..\\model.toml": CARD, "weights.pt": pt()},
    "absolute": {"/tmp/model.toml": CARD, "weights.pt": pt()},
    "drive": {"C:/model.toml": CARD, "weights.pt": pt()},
    "something else": {"model.toml": CARD, "weights.pt": pt(), "readme.txt": "x"},
    "two weights": {"model.toml": CARD, "weights.pt": pt(), "other.pt": pt()},
    "two folders": {"a/model.toml": CARD, "b/weights.pt": pt()},
    "deep": {"a/b/model.toml": CARD, "a/b/weights.pt": pt()},
    "no card": {"weights.pt": pt()},
    "no weights": {"model.toml": CARD},
    "a huge card": {"model.toml": "#" * 2_000_000, "weights.pt": pt()},
    "code elsewhere": {"model.toml": CARD, "weights.pt": pt(), "src/network.py": "x"},
    "evaluations": {"model.toml": CARD, "weights.pt": pt(), "evaluations/a.toml": "x"},
    "an evaluation without its description": {"model.toml": CARD, "weights.pt": pt(), "evaluation/a.py": "x"},
    "deep in the evaluation": {"model.toml": CARD, "weights.pt": pt(), "evaluation/a/b.py": "x"},
    "weights as evaluation": {"model.toml": CARD, "evaluation/data.pt": pt(), "evaluation/evaluation.toml": "x"},
    "a huge script": {"model.toml": CARD, "weights.pt": pt(), "network.py": "#" * 2_000_000},
    "not a zip": b"PK\x03\x04 nothing",
}


@pytest.mark.parametrize("case", ZIPS)
def test_packages_that_are_not_let_in(api, tmp_path, case):
    content = ZIPS[case]
    iid = start(api, m__zip=content if isinstance(content, bytes) else zipped(content))
    r = inspect(api, iid)
    assert r.status_code == 422, r.text
    assert save(api, iid).status_code == 422 and not (tmp_path / "models").exists()
    assert [p.name for p in (tmp_path / "imports" / iid).iterdir()] == ["m.zip"] and not list(tmp_path.rglob("model.toml"))


def disk(monkeypatch, free):
    monkeypatch.setattr(imports.shutil, "disk_usage", lambda _: namedtuple("Usage", "total used free")(0, 0, free))


def test_a_bomb_does_not_fill_the_disk(api, tmp_path, monkeypatch):
    bomb = zipped({"model.toml": CARD, "weights.pt": bytes(50_000_000)})
    assert len(bomb) < 100_000
    iid = start(api, m__zip=bomb)
    disk(monkeypatch, imports.RESERVE + 10_000_000)
    r = inspect(api, iid)
    assert r.status_code == 507 and not list(tmp_path.rglob("weights.pt"))


def test_a_size_that_lies(api, tmp_path):
    raw = bytearray(zipped({"model.toml": CARD, "weights.pt": bytes(1000)}))
    at = raw.rindex(b"PK\x01\x02") + 24  # The size the directory declares for the weights.
    raw[at:at + 4] = (10).to_bytes(4, "little")
    r = inspect(api, start(api, m__zip=bytes(raw)))
    assert r.status_code == 422


def test_there_must_be_room_for_an_upload(api, tmp_path, monkeypatch):
    iid = start(api)
    disk(monkeypatch, imports.RESERVE + 100)
    r = api.put(f"/api/imports/{iid}/files/net.pt", content=bytes(1000))
    assert r.status_code == 507 and not list((tmp_path / "imports" / iid).iterdir())


@pytest.mark.parametrize("files, why", [({}, "Cap fitxer"), ({"a__pt": pt(), "b__pt": pt()}, "d'un en un"),
                                        ({"a__pt": pt(), "b__toml": CARD}, "d'un en un"), ({"model__toml": CARD}, "d'un en un"),
                                        ({"a__zip": zipped({}), "b__pt": pt()}, "sol")])
def test_one_model_at_a_time(api, files, why):
    r = inspect(api, start(api, **files))
    assert r.status_code == 422 and (why in r.json()["error"] or not files)


def test_a_file_that_is_not_weights(api):
    r = inspect(api, start(api, net__pt=b"nothing"))
    assert r.status_code == 422 and "malmès" in r.json()["error"]


def test_what_is_left_behind_is_deleted(api, make, tmp_path):
    old = start(api, net__pt=pt())
    os.utime(tmp_path / "imports" / old, (time.time() - 2 * imports.KEPT,) * 2)
    new = start(api, net__pt=pt())
    assert not (tmp_path / "imports" / old).exists()
    (tmp_path / "models/.import-x").mkdir(parents=True)
    make()
    assert not (tmp_path / "imports" / new).exists() and not (tmp_path / "models/.import-x").exists()


def test_cancelling(api, tmp_path):
    iid = start(api, net__pt=pt())
    assert api.delete(f"/api/imports/{iid}").status_code == 200
    assert not (tmp_path / "imports" / iid).exists() and api.delete(f"/api/imports/{iid}").status_code == 404
    for bad in ("..", "x", "0" * 32):
        assert api.post(f"/api/imports/{bad}/inspect").status_code in (404, 405)  # 405 for ".." with the frontend built.
