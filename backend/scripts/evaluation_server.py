"""An evaluation server for WeightSpace Lab. Copy it and change `measure` (and `METRICS`) to measure your own network.

    python evaluation_server.py --data data.npz --activations tanh,identity --model original.pt

It measures how well a network of linear layers reconstructs the data: `x` in the .npz (and `y`, if the target is not x: with
one value per example it is taken as a label and left out;
`split` with "val"/"test" per row, or `x_val`, `x_test`...). In the evaluation of the app: url = "http://localhost:9000".
To ask for a key, set EVALUATION_SERVER_KEY before starting it, and name the same key in the evaluation (`key_env`).

The protocol (JSON, except for the weights):
    GET    /info                what is measured
    POST   /jobs                a new job            -> {"id"}
    PUT    /jobs/{id}/weights   safetensors bytes: all the tensors, or only those that differ from --model
    GET    /jobs/{id}           {"status": "queued"|"running"|"done"|"failed", "progress", "result", "error"}
    DELETE /jobs/{id}           cancels it
Needs torch, numpy and safetensors."""
import argparse
import hashlib
import hmac
import json
import os
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from safetensors.torch import load, load_file

METRICS = [{"id": "mse", "label": "MSE", "better": "min", "min": 0}, {"id": "mae", "label": "MAE", "better": "min", "min": 0}]
ACTIVATIONS = {"identity": lambda x: x, "tanh": torch.tanh, "relu": torch.relu, "sigmoid": torch.sigmoid}
BATCH = 1024
KEPT_JOBS = 20


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, data_path, activations, model_path, key=""):
        self.key = key
        with open(model_path, "rb") as f:
            self.sha = hashlib.sha256(f.read()).hexdigest()  # The app then sends only what changed.
        if model_path.endswith(".safetensors"):
            self.original = load_file(model_path)
        else:
            self.original = torch.load(model_path, map_location="cpu", weights_only=True)
            self.original = self.original.get("state_dict", self.original)
        # The layers, in the order of the file.
        self.layers = [name[:-len(".weight")] for name, t in self.original.items() if name.endswith(".weight") and t.dim() == 2]
        self.activations = [ACTIVATIONS[a] for a in activations.split(",")]
        if len(self.activations) != len(self.layers):
            raise SystemExit(f"--activations needs one for each of the {len(self.layers)} linear layers: {', '.join(self.layers)}")
        with np.load(data_path, allow_pickle=False) as data:
            self.data = {s: pair for s in ("val", "test") if (pair := read_split(data, s))}
        self.max_body = 2 * sum(t.numel() * t.element_size() for t in self.original.values()) + 1_000_000
        self.jobs, self.lock, self.one_at_a_time = {}, threading.Lock(), threading.Lock()
        super().__init__(address, Handler)


def read_split(data, split):
    """(inputs, targets) of "val" or "test", or None. Without any split information everything is "val"."""
    suffix, rows = "", slice(None)
    if f"x_{split}" in data:
        suffix = f"_{split}"
    elif "split" in data:
        rows = data["split"] == split
    elif split != "val" or "x" not in data:
        return None
    x = torch.from_numpy(data[f"x{suffix}"][rows]).float()
    # One value per example is a label, such as normal or faulty, and not what the network has to give.
    given = f"y{suffix}" in data and data[f"y{suffix}"].ndim > 1
    y = torch.from_numpy(data[f"y{suffix}"][rows]).float() if given else x
    return (x, y) if len(x) else None


def measure(server, state, split, job):
    """The figures of some weights: the means over all the values of all the examples."""
    x, y = server.data[split]
    squared = absolute = 0.0
    for start in range(0, len(x), BATCH):
        if job["cancelled"]:
            return None
        out = x[start:start + BATCH]
        for layer, activation in zip(server.layers, server.activations):
            out = out @ state[f"{layer}.weight"].T
            if f"{layer}.bias" in state:
                out = out + state[f"{layer}.bias"]
            out = activation(out)
        error = (out - y[start:start + BATCH]).double()
        squared += error.square().sum().item()
        absolute += error.abs().sum().item()
        job["progress"] = min(1.0, (start + BATCH) / len(x))
    return {"format": 1, "metrics": {"mse": squared / y.numel(), "mae": absolute / y.numel()}}


def run(server, job, state):
    with server.one_at_a_time:
        if job["cancelled"]:
            return
        job["status"] = "running"
        try:
            with torch.no_grad():
                result = measure(server, state, job["split"], job)
            json.dumps(result, allow_nan=False)  # Weights may give infinities.
            job.update(status="done", result=result)
        except Exception as e:
            job.update(status="failed", error=f"{type(e).__name__}: {e}")


class Handler(BaseHTTPRequestHandler):
    timeout = 60  # A client that stops sending does not keep a thread for ever.

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def fail(self, code, why):
        self.reply(code, {"error": why})

    def body(self, most):
        """The body of the request, or None after answering that it cannot be taken."""
        length = self.headers.get("Content-Length", "")
        if not length.isdigit() or int(length) > most:
            self.fail(413, f"The body must say its length and have at most {most} bytes.")
            return None
        return self.rfile.read(int(length))

    def handle_one(self, method):
        server = self.server
        given = self.headers.get("Authorization", "").encode("latin-1")
        if server.key and not hmac.compare_digest(given, f"Bearer {server.key}".encode()):
            return self.fail(401, "Wrong key.")
        parts = self.path.strip("/").split("/")
        if method == "GET" and parts == ["info"]:
            return self.reply(200, {"format": 1, "name": "Reconstruction", "version": "1", "metrics": METRICS, "splits": list(server.data),
                                    "sizes": {s: len(x) for s, (x, _) in server.data.items()}, "parts": False, "models": [server.sha]})
        if method == "POST" and parts == ["jobs"]:
            return self.create()
        job = server.jobs.get(parts[1]) if len(parts) > 1 and parts[0] == "jobs" else None
        if not job:
            return self.fail(404, "There is no such thing here.")
        if method == "PUT" and parts[2:] == ["weights"]:
            return self.weights(job)
        if method == "GET" and len(parts) == 2:
            return self.reply(200, {k: job[k] for k in ("status", "progress", "result", "error")})
        if method == "DELETE" and len(parts) == 2:
            job["cancelled"] = True
            server.jobs.pop(parts[1], None)
            return self.reply(200, {})
        return self.fail(404, "There is no such thing here.")

    def create(self):
        # Asking for this type keeps web pages from creating jobs through the browser of whoever runs the server.
        if self.headers.get("Content-Type") != "application/json":
            return self.fail(415, "Send application/json.")
        if (raw := self.body(10_000)) is None:
            return
        try:
            asked = json.loads(raw)
            split, weights = asked["split"], asked["weights"]
            ok = split in self.server.data and weights in ("full", "changed") and asked.get("part") is None
        except (ValueError, KeyError, TypeError):
            ok = False
        if not ok:
            return self.fail(400, "Expected “split” (one that there is), “weights” (full or changed) and no “part”.")
        jid = uuid.uuid4().hex
        with self.server.lock:
            while len(self.server.jobs) >= KEPT_JOBS:
                self.server.jobs.pop(next(iter(self.server.jobs)))["cancelled"] = True
            self.server.jobs[jid] = {"status": "queued", "progress": 0.0, "result": None, "error": None,
                                     "split": split, "full": weights == "full", "cancelled": False, "received": False}
        self.reply(200, {"id": jid})

    def weights(self, job):
        if (raw := self.body(self.server.max_body)) is None:
            return
        original = self.server.original
        try:
            sent = load(raw)
        except Exception:
            return self.fail(400, "The weights are not safetensors.")
        for name, t in sent.items():
            if name not in original or t.shape != original[name].shape or t.dtype != original[name].dtype:
                return self.fail(400, f"“{name[:80]}” does not match the model of this server.")
        if job["full"] and len(sent) != len(original):
            return self.fail(400, "Some tensors of the model are missing.")
        with self.server.lock:
            if job["received"]:
                return self.fail(409, "This job already has its weights.")
            job["received"] = True
        threading.Thread(target=run, args=(self.server, job, {**original, **sent}), daemon=True).start()
        self.reply(200, {})

    def do_GET(self):
        self.handle_one("GET")

    def do_POST(self):
        self.handle_one("POST")

    def do_PUT(self):
        self.handle_one("PUT")

    def do_DELETE(self):
        self.handle_one("DELETE")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", required=True, help=".npz with the data")
    parser.add_argument("--activations", required=True, help="one per linear layer, such as tanh,identity")
    parser.add_argument("--model", required=True, help="the original weights (.pt or .safetensors), the same file that the app opens")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 lets other computers in: set a key then")
    parser.add_argument("--port", type=int, default=9000)
    a = parser.parse_args()
    server = Server((a.host, a.port), a.data, a.activations, a.model, os.environ.get("EVALUATION_SERVER_KEY", ""))
    print(f"Measuring {a.data} at http://{a.host}:{a.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
