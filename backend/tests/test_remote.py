import hashlib
import importlib.util
import re
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
import torch
from safetensors.torch import load

from weightspace import remote
from weightspace.problem import Problem
from weightspace.store import drain

spec_ = importlib.util.spec_from_file_location("evaluation_server", Path(__file__).parents[1] / "scripts" / "evaluation_server.py")
server_module = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(server_module)


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(remote, "TICK", 0.01)
    monkeypatch.setattr(remote, "POLL", 0.01)
    monkeypatch.setattr(remote, "POLL_MAX", 0.02)


# --- the real server ---

@pytest.fixture
def real(tmp_path):
    torch.manual_seed(0)
    state = {"enc.weight": torch.randn(2, 4), "enc.bias": torch.randn(2), "dec.weight": torch.randn(4, 2), "dec.bias": torch.randn(4)}
    torch.save(state, tmp_path / "m.pt")
    x = np.random.RandomState(0).randn(50, 4).astype("float32")
    np.savez(tmp_path / "d.npz", x=x, split=np.array(["val"] * 30 + ["test"] * 20))
    server = server_module.Server(("127.0.0.1", 0), str(tmp_path / "d.npz"), "tanh,identity", str(tmp_path / "m.pt"), key="s3cret")
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    (tmp_path / ".secrets").write_text("MY_KEY=s3cret\n", "utf-8")
    sha = hashlib.sha256((tmp_path / "m.pt").read_bytes()).hexdigest()

    def make(sha_=sha, seconds=30):
        spec = {"endpoint": {"url": f"http://127.0.0.1:{server.server_port}", "key_env": "MY_KEY"}, "seconds": seconds}
        return remote.Remote(spec, "m", sha_, state, tmp_path / ".secrets")

    yield make, state, torch.from_numpy(x), server
    server.shutdown()
    server.server_close()


def expected(state, x):
    out = torch.tanh(x @ state["enc.weight"].T + state["enc.bias"]) @ state["dec.weight"].T + state["dec.bias"]
    return (out - x).square().mean().item(), (out - x).abs().mean().item()


def sent_to(server):
    seen = []

    class Spy(server.RequestHandlerClass):
        def body(self, most):
            raw = super().body(most)
            if self.command == "PUT":
                seen.append(load(raw))
            return raw

    server.RequestHandlerClass = Spy
    return seen


@pytest.mark.parametrize("known", [False, True])
def test_whole_path(real, known):
    make, state, x, server = real
    seen = sent_to(server)
    r = make() if known else make("0" * 64)
    info = r.info()
    assert info["sizes"] == {"val": 30, "test": 20} and info["halves"] is False and info["version"] == "1" and info["loss"] is False
    assert [m["id"] for m in info["metrics"]] == ["mse", "mae"]
    new = dict(state)
    new["enc.bias"] = state["enc.bias"] + 0.5
    result = drain(r.evaluate(new, "val"))
    mse, mae = expected(new, x[:30])
    assert result["metrics"] == {"mse": pytest.approx(mse, rel=1e-5), "mae": pytest.approx(mae, rel=1e-5)}
    assert sorted(seen[0]) == (["enc.bias"] if known else sorted(state))
    assert drain(r.evaluate(state, "test"))["metrics"]["mse"] == pytest.approx(expected(state, x[30:])[0], rel=1e-5)
    assert seen[1] == {} if known else len(seen[1]) == 4
    r.close()


def test_progress_and_cancel(real, monkeypatch):
    make, state, _, server = real
    release = threading.Event()

    def slow(server, state, split, job):
        job["progress"] = 0.4
        while not release.is_set() and not job["cancelled"]:
            time.sleep(0.005)
        return None

    monkeypatch.setattr(server_module, "measure", slow)
    gen = make().evaluate(state, "val")
    end = time.monotonic() + 5
    while next(gen) != 0.4:
        assert time.monotonic() < end
    job = next(iter(server.jobs.values()))
    gen.close()
    assert job["cancelled"] and not server.jobs
    with pytest.raises(Problem) as e:
        drain(make(seconds=0.2).evaluate(state, "val"))
    assert "no ha acabat en 0.2 s" in e.value.ca and "avaluació" in e.value.ca
    assert not server.jobs
    release.set()


def test_server_refuses(real):
    make, state, _, server = real
    with pytest.raises(Problem) as e:
        drain(make().evaluate({**state, "dec.weight": torch.zeros(3, 3)}, "val"))
    assert "dec.weight" in e.value.ca
    url = f"http://127.0.0.1:{server.server_port}"
    auth = {"Authorization": "Bearer s3cret"}
    assert httpx.get(url + "/info", trust_env=False).status_code == 401
    assert httpx.post(url + "/jobs", content=b"{}", headers=auth, trust_env=False).status_code == 415
    assert httpx.post(url + "/jobs", json={"a": "x" * 20000}, headers=auth, trust_env=False).status_code == 413


# --- failures ---

INFO = {"format": 1, "name": "S", "version": "3", "metrics": [{"id": "fdr"}], "splits": ["val"], "parts": True, "models": []}
STATE = {"w": torch.zeros(2)}


def make(handler, url="http://server.test/api", key_env="", secrets=None, forbidden=(), seconds=5):
    spec = {"endpoint": {"url": url, "key_env": key_env}, "seconds": seconds}
    return remote.Remote(spec, "m", "abc", STATE, secrets, httpx.MockTransport(handler), forbidden)


def server(polls=None, info=INFO, log=None):
    """A handler that answers like a good server, except for the polls."""
    polls = iter(polls or [{"status": "done", "result": {"metrics": {"fdr": 1.0}}}])

    def handle(request):
        if log is not None:
            log.append((request.method, request.url.path))
        if request.url.path.endswith("/info"):
            return httpx.Response(200, json=info)
        if request.method == "POST":
            return httpx.Response(200, json={"id": "j1"})
        if request.method == "GET":
            a = next(polls)
            if isinstance(a, Exception):
                raise a
            return a if isinstance(a, httpx.Response) else httpx.Response(200, json=a)
        return httpx.Response(200, json={})

    return handle


def fails(r, match):
    with pytest.raises(Problem) as e:
        drain(r.evaluate(STATE, "val"))
    assert re.search(match, e.value.ca), e.value.ca
    assert e.value.en
    return e.value


def test_lost_polls_are_asked_again():
    lost = [httpx.ConnectError("x"), httpx.Response(503), httpx.ReadTimeout("x"), httpx.RemoteProtocolError("x"), httpx.Response(500)]
    done = {"status": "done", "result": {"metrics": {"fdr": 2}}}
    r = make(server([*lost, {"status": "running", "progress": 0.5}, *lost, done]))
    assert drain(r.evaluate(STATE, "val")) == {"metrics": {"fdr": 2}}
    assert r.info()["sizes"] == {"val": None, "test": 0} and r.info()["halves"]
    log = []
    fails(make(server([httpx.ConnectError("x")] * 6, log=log)), "No s'ha pogut connectar amb http://server.test/api")
    assert log[-1] == ("DELETE", "/api/jobs/j1")


@pytest.mark.parametrize("answer, match", [
    (httpx.Response(401), "demana una clau.*key_env"),
    (httpx.Response(404), "no té /jobs/j1 .error 404"),
    (httpx.Response(302, headers={"Location": "https://other.test/x"}), "redirecció a https://other.test/x"),
    (httpx.Response(200, text="<html>"), "objecte JSON"),
    (httpx.Response(400, json={"error": "bad thing"}), "error 400.*bad thing"),
    ({"status": "failed", "error": "out of memory"}, "no ha pogut fer la feina: out of memory"),
    ({"status": "strange"}, "«status» desconegut: strange"),
    ({"status": "done", "result": {"metrics": {"fdr": "high"}}}, "metrics.fdr ha de ser un número finit"),
    ({"status": "done", "result": {"metrics": {"other": 1}}}, "metrics.other no s'havia declarat"),
    ({"status": "done"}, "ha de ser un objecte"),
])
def test_bad_answers(answer, match):
    fails(make(server([answer])), match)


def test_too_large(monkeypatch):
    monkeypatch.setattr(remote, "LARGE", 2_000_000)
    fails(make(server([httpx.Response(200, content=b" " * 2_000_001)])), "massa gran .més de 2 MB")


@pytest.mark.parametrize("change, match", [
    ({"metrics": []}, "metrics"), ({"splits": ["train"]}, "«splits»"), ({"parts": 1}, "«parts»"), ({"models": "abc"}, "«models»"),
])
def test_wrong_info_is_asked_again(change, match):
    answers = [{**INFO, **change}, INFO]
    r = make(lambda request: httpx.Response(200, json=answers.pop(0)))
    with pytest.raises(Problem) as e:
        r.info()
    assert match in e.value.ca
    assert r.info()["version"] == "3" and r.info() and not answers


def test_bad_job_id():
    def handle(request):
        return httpx.Response(200, json=INFO if request.url.path.endswith("info") else {"id": "../x"})

    fails(make(handle), "«id» vàlid")


def test_late_cancels():
    log = []
    fails(make(server([{"status": "running"}] * 10_000, log=log), seconds=0.1), "no ha acabat en 0.1 s")
    assert log[-1] == ("DELETE", "/api/jobs/j1")


def test_split_the_server_does_not_have():
    with pytest.raises(Problem) as e:
        drain(make(server()).evaluate(STATE, "test"))
    assert "no té exemples de «test»" in e.value.ca


@pytest.mark.parametrize("url", ["ftp://x", "http://u:p4ss@x", "localhost:9000", "http://x:port", "http://[x", "http://x?a=1"])
def test_bad_urls(url):
    e = fails(make(server(), url=url), "adreça del servidor no és vàlida")
    assert "p4ss" not in e.ca


def test_keys(tmp_path, monkeypatch):
    monkeypatch.delenv("K", raising=False)
    secrets = tmp_path / ".secrets"
    secrets.write_text("", "utf-8")
    seen = []

    def echo(request):
        seen.append(request.headers["authorization"])
        return httpx.Response(302, headers={"Location": "http://x/?k=" + request.headers["authorization"][7:]})

    r = make(echo, key_env="K", secrets=secrets)
    fails(r, "Falta la clau.*K=")
    secrets.write_text("K=tökén\n", "utf-8")
    assert "tökén" not in fails(r, "caràcters que no es poden enviar").ca
    secrets.write_text("K=topsecret\n", "utf-8")
    assert "topsecret" not in fails(r, "redirecció").ca and seen == ["Bearer topsecret"]
    secrets.write_text("K=another\n", "utf-8")
    fails(r, "redirecció")
    assert seen[-1] == "Bearer another"
    fails(make(echo, key_env="K", secrets=secrets, forbidden={"K"}), "clau d'un proveïdor d'LLM")
    assert len(seen) == 2
    fails(make(lambda q: httpx.Response(403), key_env="K", secrets=secrets), "rebutjat la clau. Revisa K")


def test_tensors_that_safetensors_would_refuse():
    base = torch.arange(12.0).reshape(3, 4)
    got = load(remote.to_bytes({"a": base, "tied": base, "t": base.T, "half": base[:1], "other": base[1:]}))
    assert torch.equal(got["t"], base.T) and torch.equal(got["tied"], base) and torch.equal(got["other"], base[1:])
    assert load(remote.to_bytes({})) == {}
