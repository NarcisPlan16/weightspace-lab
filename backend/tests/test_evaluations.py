"""The library of evaluations: what an evaluation.toml says, the folders, their packages and their requests."""
import io
import os
import sys
import threading
import types
import zipfile

import pytest
import torch
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import weightspace
from weightspace import card, evaluations, package, weights
from weightspace.evaluations import Evaluations, from_dict, read, write
from weightspace.imports import Imports
from weightspace.problem import Problem
from weightspace.routes_evaluations import router

SPEC = {"name": "FDD", "task": "reconstruction", "data": "data.npz"}
CODE = "def evaluate(net, data, ctx):\n    raise SystemExit('no code may run')\n"


@pytest.fixture(autouse=True)
def datasets(monkeypatch):
    """A stand-in for `datasets.py`, which is written apart."""
    class Data:
        def __init__(self, arrays):
            self.sizes, self.notes, self.x = {"val": len(arrays["x"]), "test": 0}, [{"level": "warning", "en": "No test.", "ca": "Sense test."}], arrays["x"]

        def take(self, split, part=None):
            return types.SimpleNamespace(x=self.x, y=None)

    def load(path, targets=()):
        if path.read_bytes() == b"bad":
            raise Problem("Bad data.", "Dades dolentes.", 422)
        return {"x": torch.zeros(4, 3)}

    fake = types.ModuleType("weightspace.datasets")
    fake.load, fake.Dataset = load, Data
    monkeypatch.setitem(sys.modules, "weightspace.datasets", fake)
    monkeypatch.setattr(weightspace, "datasets", fake, raising=False)


@pytest.fixture
def lib(tmp_path):
    return Evaluations(tmp_path / "evaluations")


def put(tmp_path, name, content=b"data"):
    path = tmp_path / "in" / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return path


def make(lib, tmp_path, *extra, **spec):
    return lib.create(SPEC | spec, [put(tmp_path, "data.npz"), *extra])


def test_every_default_and_written_back(tmp_path):
    spec = read('name = " F  D "\ntask = "regression"\ndata = "a.csv"\n', False)
    assert spec == {"format": 1, "name": "F D", "description": "", "task": "regression", "data": "a.csv", "targets": [],
                    "seconds": 600, "batch": 1024, "options": {}, "endpoint": None}
    assert write(spec) == 'format = 1\nname = "F D"\ntask = "regression"\ndata = "a.csv"\n'
    full = from_dict(spec | {"description": 'a "b"\n', "targets": ["y"], "seconds": 1.5, "batch": 8,
                             "options": {"threshold": 1e-7, "labels": True, "a b": [1, {"c": "d"}]}}, False)
    assert read(write(full), False) == full
    far = from_dict({"name": "s", "endpoint": {"url": "http://localhost:9000/", "key_env": ""}, "data": "", "options": {}}, False)
    assert far["endpoint"] == {"url": "http://localhost:9000", "key_env": ""} and read(write(far), False) == far
    assert from_dict({"name": "c"}, True)["data"] == ""  # evaluation.py loads it.


@pytest.mark.parametrize("text, line, why", [
    ('name = "a"\ntsk = 1', 2, "tsk"), ('name = "a"\ntask = "regresion"', 2, "regression"), ('task = "regression"', 1, "name"),
    ('name = "a"', 1, "task"), ('name = "a"\ntask = "regression"', 1, "data"),
    ('name = "a"\ntask = "regression"\ndata = "a/b.npz"', 3, "data"), ('name = "a"\ndata = "a.txt"', 2, "data"),
    ('name = "a"\ndata = "a.npz"\ntargets = ["x"]', 3, "targets"), ('name = "a"\nseconds = 0', 2, "seconds"),
    ('name = "a"\nbatch = 1.5', 2, "batch"), ('name = "a"\nformat = 2', 2, "format"),
    ('name = "a"\ntask = "regression"\ndata = "a.npz"\n[options]\nthreshold = "x"', 5, "threshold"),
    ('name = "a"\n[options]\nw = 1979-05-27', 3, "options.w"), ('name = "a"\n[options]\nw = inf', 3, "options.w"),
    ('name = "a"\n[endpoint]\nurl = "ftp://x"', 3, "url"), ('name = "a"\n[endpoint]\nurl = "http://u:p@x"', 3, "url"),
    ('name = "a"\n[endpoint]\nurl = "http://x:99999"', 3, "url"),
    ('name = "a"\n[endpoint]\nurl = "http://x"\nkey_env = "sk-12"', 4, "key_env"),
    ('name = "a"\ntask = "regression"\n[endpoint]\nurl = "http://x"', 2, "task"), ('name = "a', 1, "TOML")])
def test_errors_by_line(text, line, why):
    with pytest.raises(Problem) as e:
        read(text, False)
    assert f"línia {line}:" in e.value.message and why in e.value.message


def test_create_list_and_folders(lib, tmp_path):
    one = make(lib, tmp_path)
    assert one == {"id": "fdd", "name": "FDD", "description": "", "task": "reconstruction", "kind": "builtin", "data": "data.npz",
                   "bytes": one["bytes"], "path": str(tmp_path / "evaluations/fdd"), "spec": lib.spec("fdd")[0], "error": None}
    assert lib.list() == [one] and lib.spec("fdd")[1] == tmp_path / "evaluations/fdd"
    with pytest.raises(Problem) as e:
        make(lib, tmp_path, name="fdd")
    assert e.value.status == 409
    assert make(lib, tmp_path, name="F.D.D")["id"] == "f-d-d" and make(lib, tmp_path, name="F D D")["id"] == "f-d-d-2"
    assert make(lib, tmp_path, name="CON")["id"] == "con-1" and make(lib, tmp_path, name="ç€")["id"] == "c"
    assert not list((tmp_path / "evaluations").glob(".*"))


def test_what_cannot_be_read_is_listed(lib, tmp_path):
    lib.create(SPEC | {"data": str(tmp_path / "nothing.npz")}, [])
    assert "nothing.npz" in lib.list()[0]["error"]
    with pytest.raises(Problem):
        lib.fingerprint("fdd")
    (tmp_path / "evaluations/fdd/evaluation.toml").write_bytes(b"\xff")
    assert lib.list()[0] | {"error": None, "bytes": 0, "path": ""} == {
        "id": "fdd", "name": "fdd", "description": "", "task": "", "kind": "builtin", "data": None, "bytes": 0, "path": "",
        "spec": {}, "error": None}
    assert lib.duplicate("fdd")["id"] == "fdd-2"
    lib.delete("fdd")
    assert lib.ids() == ["fdd-2"]
    with pytest.raises(Problem) as e:
        lib.spec("fdd")
    assert e.value.status == 404


def test_create_needs_its_files(lib, tmp_path):
    for spec, files in ((SPEC, []), (SPEC, [put(tmp_path, "data.npz"), put(tmp_path, "a.exe")]),
                        (SPEC, [put(tmp_path, "data.npz"), put(tmp_path, "a.py"), put(tmp_path, "A.py")])):
        with pytest.raises(Problem):
            lib.create(spec, files)
    assert lib.ids() == []


def test_fingerprint_is_of_what_decides_the_figures(lib, tmp_path):
    make(lib, tmp_path)
    first = lib.fingerprint("fdd")
    lib.update("fdd", SPEC | {"name": "Other", "seconds": 5, "batch": 2, "description": "d"})
    assert lib.fingerprint("fdd") == first
    lib.update("fdd", SPEC | {"options": {"threshold": 1}})
    changed = lib.fingerprint("fdd")
    assert changed != first
    (tmp_path / "evaluations/fdd/data.npz").write_bytes(b"other data")
    assert lib.fingerprint("fdd") not in (first, changed)
    far = lib.create({"name": "s", "endpoint": {"url": "http://localhost:1"}}, [])["id"]
    before = lib.fingerprint(far)
    lib.update(far, {"name": "t", "endpoint": {"url": "http://localhost:1", "key_env": "K"}})
    assert lib.fingerprint(far) == before


def test_code_counts_and_comments_stay(lib, tmp_path):
    make(lib, tmp_path, put(tmp_path, "evaluation.py", CODE))
    assert lib.list()[0]["kind"] == "python"
    first = lib.fingerprint("fdd")
    path = tmp_path / "evaluations/fdd"
    (path / "evaluation.py").write_bytes(CODE.replace("\n", "\r\n").encode())
    assert lib.fingerprint("fdd") == first
    (path / "evaluation.py").write_text("x = 1\n")
    assert lib.fingerprint("fdd") != first
    text = "# mine\n" + (path / "evaluation.toml").read_text()
    (path / "evaluation.toml").write_text(text)
    lib.update("fdd", lib.spec("fdd")[0])
    assert (path / "evaluation.toml").read_text() == text


def test_a_failed_update_loses_nothing(lib, tmp_path, monkeypatch):
    make(lib, tmp_path)
    before = (tmp_path / "evaluations/fdd/evaluation.toml").read_bytes()

    def fail(*_):
        raise OSError("open elsewhere")

    monkeypatch.setattr(evaluations.os, "replace", fail)
    with pytest.raises(Problem) as e:
        lib.update("fdd", SPEC | {"name": "Other"})
    assert e.value.status == 409 and (tmp_path / "evaluations/fdd/evaluation.toml").read_bytes() == before
    assert not list((tmp_path / "evaluations/fdd").glob("*.tmp"))


def test_two_at_once(lib, tmp_path):
    out = []
    files = [put(tmp_path, "data.npz")]
    threads = [threading.Thread(target=lambda n=n: out.append(lib.create(SPEC | {"name": "A" * n}, files))) for n in range(1, 9)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len({x["id"] for x in out}) == 8 == len(lib.ids())


def test_no_room(lib, tmp_path, monkeypatch):
    monkeypatch.setattr(package, "RESERVE", 2**62)
    with pytest.raises(Problem) as e:
        make(lib, tmp_path)
    assert e.value.status == 507 and not list((tmp_path / "evaluations").iterdir())


def names(path):
    with zipfile.ZipFile(path) as z:
        return sorted(z.namelist())


def test_pack_and_unpack(lib, tmp_path):
    make(lib, tmp_path, put(tmp_path, "evaluation.py", CODE))
    lib.pack("fdd", tmp_path / "a.zip", False)
    assert names(tmp_path / "a.zip") == ["evaluation.py", "evaluation.toml"]
    lib.pack("fdd", tmp_path / "b.zip", True)
    (tmp_path / "out").mkdir()
    lib.unpack(tmp_path / "b.zip", tmp_path / "out")
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["data.npz", "evaluation.py", "evaluation.toml"]
    far = put(tmp_path, "far.csv")
    lib.create({"name": "far", "task": "regression", "data": str(far)}, [])
    lib.pack("far", tmp_path / "c.zip", True)
    with zipfile.ZipFile(tmp_path / "c.zip") as z:
        assert sorted(z.namelist()) == ["evaluation.toml", "far.csv"] and b'data = "far.csv"' in z.read("evaluation.toml")


@pytest.mark.parametrize("files", [{"evaluation.toml": "", "a.txt": ""}, {"evaluation.toml": "", "../a.py": ""}, {"a.py": ""},
                                   {"a/evaluation.toml": "", "b/a.py": ""}, {"a/b/evaluation.toml": ""}, {"evaluation.toml": "", "con.py": ""}])
def test_zips_that_are_not_an_evaluation(lib, tmp_path, files):
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    (tmp_path / "out").mkdir()
    with pytest.raises(Problem):
        lib.unpack(tmp_path / "a.zip", tmp_path / "out")
    assert not list((tmp_path / "out").iterdir())


def test_a_model_package_takes_its_code_and_evaluation(lib, tmp_path):
    make(lib, tmp_path)
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "network.py").write_text("x = 1\n")
    torch.save({"w": torch.ones(2)}, folder / "w.pt")
    found = weights.read(folder / "w.pt")
    text = card.write(card.from_dict({"name": "n", "task": "other", "network": {"kind": "unknown"}}))
    package.pack(tmp_path / "m.zip", found, found.state, text, ".pt", package.code_of(folder), (lib, "fdd", True))
    assert names(tmp_path / "m.zip") == ["evaluation/data.npz", "evaluation/evaluation.toml", "model.toml", "network.py", "weights.pt"]


@pytest.fixture
def api(tmp_path):
    lib = Evaluations(tmp_path / "evaluations")
    imports = Imports(tmp_path, lib)
    app = FastAPI()
    app.add_exception_handler(Problem, lambda _, e: JSONResponse({"error": e.message}, e.status))
    app.include_router(router(lib, imports, threading.Lock(), lambda id: ["net"] if id == "fdd" else []))
    c = TestClient(app)
    c.imports = imports
    return c


def upload(api, files):
    iid = api.imports.create()
    for name, raw in files.items():
        (api.imports.root / iid / name).write_bytes(raw if isinstance(raw, bytes) else raw.encode())
    return iid


def test_a_new_one_from_its_data(api, tmp_path):
    iid = upload(api, {"data.csv": "a,b\n1,2\n"})
    seen = api.post("/api/evaluations/inspect", json={"import": iid}).json()
    assert seen["name"] == "data" and seen["exists"] is None and seen["code"] is None and seen["spec"]["data"] == "data.csv"
    assert seen["summary"] == {"sizes": {"val": 4, "test": 0}, "inputs": [3], "targets": None, "columns": ["a", "b"]}
    assert seen["notes"] == [{"level": "warning", "text": "Sense test."}] and seen["files"] == ["data.csv"]
    spec = seen["spec"] | {"name": "FDD", "task": "regression", "targets": ["b"]}
    r = api.post("/api/evaluations", json={"import": iid, "spec": spec, "allow_code": False})
    assert r.status_code == 200, r.text
    assert r.json()["id"] == "fdd" and not (tmp_path / "imports" / iid).exists()
    assert api.get("/api/evaluations").json() == [r.json()]


def test_code_must_be_allowed(api, tmp_path):
    iid = upload(api, {"evaluation.py": CODE, "data.npz": "bad"})
    seen = api.post("/api/evaluations/inspect", json={"import": iid}).json()
    assert seen["code"] == {"evaluation.py": CODE} and seen["summary"] is None and seen["notes"][0]["text"] == "Dades dolentes."
    body = {"import": iid, "spec": seen["spec"] | {"name": "c"}}
    r = api.post("/api/evaluations", json=body)
    assert r.status_code == 409 and not (tmp_path / "evaluations").exists()
    assert api.post("/api/evaluations", json=body | {"allow_code": True}).json()["kind"] == "python"


def test_a_zip(api, lib, tmp_path):
    make(lib, tmp_path)
    r = api.get("/api/evaluations/fdd/download?data=1")
    assert r.status_code == 200 and 'filename="fdd.zip"' in r.headers["content-disposition"]
    assert not list((tmp_path / "evaluations").glob(".*"))
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        assert sorted(z.namelist()) == ["data.npz", "evaluation.toml"]
    iid = upload(api, {"fdd.zip": r.content})
    seen = api.post("/api/evaluations/inspect", json={"import": iid}).json()
    assert seen["exists"] == "fdd" and seen["files"] == ["data.npz", "evaluation.toml"]
    r = api.post("/api/evaluations", json={"import": iid, "spec": seen["spec"] | {"name": "Two"}})
    assert r.json()["id"] == "two", r.text


def test_without_files(api, tmp_path):
    assert api.post("/api/evaluations/inspect", json={"import": None}).json()["files"] == []
    assert api.post("/api/evaluations", json={"spec": SPEC}).status_code == 422
    r = api.post("/api/evaluations", json={"spec": {"name": "s", "endpoint": {"url": "http://localhost:9"}}})
    assert r.json()["kind"] == "endpoint"
    far = put(tmp_path, "far.npz")
    r = api.post("/api/evaluations", json={"spec": SPEC | {"data": str(far)}})
    assert r.status_code == 200 and r.json()["bytes"] > os.path.getsize(far)


def test_change_copy_and_delete(api, lib, tmp_path):
    make(lib, tmp_path)
    assert api.post("/api/evaluations/fdd/duplicate").json()["name"] == "FDD 2"
    assert api.put("/api/evaluations/fdd-2", json={"spec": SPEC}).status_code == 409
    assert api.put("/api/evaluations/fdd-2", json={"spec": SPEC | {"name": "New"}}).json()["name"] == "New"
    r = api.delete("/api/evaluations/fdd")
    assert r.status_code == 409 and "net" in r.json()["error"]
    assert api.delete("/api/evaluations/fdd-2").status_code == 200 and lib.ids() == ["fdd"]
    assert api.delete("/api/evaluations/nope").status_code == 404


def test_no_path_of_this_computer_leaves_it(lib, tmp_path):
    far = put(tmp_path, "far.csv")
    lib.create({"name": "far", "task": "regression", "data": str(far)}, [])
    for data in (False, True):
        lib.pack("far", tmp_path / "a.zip", data)
        with zipfile.ZipFile(tmp_path / "a.zip") as z:
            text = z.read("evaluation.toml").decode()
        assert 'data = "far.csv"' in text and str(tmp_path) not in text
    lib.pack("far", tmp_path / "a.zip", False)
    for folder in ("here", "elsewhere"):
        (tmp_path / folder).mkdir()
        lib.unpack(tmp_path / "a.zip", tmp_path / folder)
    assert lib.add(tmp_path / "here") == ("far", False)  # On the same computer it is the one there is.
    other = Evaluations(tmp_path / "other")
    assert "Torna a triar les dades" in other.show(other.add(tmp_path / "elsewhere")[0])["error"]


def test_code_counts_every_file_it_may_read(tmp_path):
    root = tmp_path / "evaluations"
    folder = root / "own"
    folder.mkdir(parents=True)
    (folder / "evaluation.toml").write_text('format = 1\nname = "Own"\n', "utf-8")
    (folder / "evaluation.py").write_text("METRICS = []\ndef evaluate(net, data, ctx): ...\n", "utf-8")
    (folder / "x.npy").write_bytes(b"1")
    library = Evaluations(root)
    first = library.fingerprint("own")
    (folder / "cache").mkdir()
    (folder / "cache" / "made.bin").write_bytes(b"what its code keeps for later")
    assert library.fingerprint("own") == first
    (folder / "x.npy").write_bytes(b"22")
    assert library.fingerprint("own") != first
