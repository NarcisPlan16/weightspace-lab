import zipfile

import pytest
import torch
from safetensors.torch import load_file, save_file, save_model
from torch import nn

from weightspace.problem import Problem
from weightspace.weights import OTHER_WEIGHTS, Weights, read, write


class Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10, 4)
        self.head = nn.Linear(4, 10, bias=False)
        self.head.weight = self.embed.weight


class Evil:
    def __reduce__(self):
        return (exec, ("raise SystemExit('ran')",))


def mlp():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))


def saved(tmp_path, value, name="w.pt", **kw):
    path = tmp_path / name
    torch.save(value, path, **kw)
    return path


def same(a, b):
    assert list(a) == list(b)
    for k in a:
        assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and torch.equal(a[k], b[k]), k


def fails(path, en, ca=""):
    with pytest.raises(Problem) as e:
        read(path)
    assert e.value.status == 422
    assert en in e.value.en and ca in e.value.ca, (e.value.en, e.value.ca)
    for text in (e.value.en, e.value.ca):
        assert str(path.parent) not in text


@pytest.mark.parametrize("suffix", [".pt", ".pth", ".safetensors"])
def test_reads_and_writes_the_same(tmp_path, suffix):
    state = mlp().state_dict()
    path = tmp_path / f"w{suffix}"
    if suffix == ".safetensors":
        save_file(dict(state), path)
    else:
        torch.save(state, path)
    w = read(path)
    assert set(w.state) == set(state) and not (w.buffers or w.shared or w.inside or w.skipped)
    assert all(torch.equal(w.state[k], v) for k, v in state.items())
    changed = {**w.state, "0.bias": w.state["0.bias"] + 1}
    write(tmp_path / f"out{suffix}", w, changed)
    same(read(tmp_path / f"out{suffix}").state, changed)
    assert sorted(x.name for x in tmp_path.iterdir()) == sorted([f"out{suffix}", f"w{suffix}"])


def test_safetensors_keeps_the_order_once_written_and_numbers_by_value(tmp_path):
    state = nn.Sequential(*[nn.Linear(2, 2) for _ in range(11)]).state_dict()
    save_file(dict(state), tmp_path / "w.safetensors")
    w = read(tmp_path / "w.safetensors")
    assert list(w.state) == list(state) and not w.ordered
    order = {"z.weight": torch.ones(2, 3), "a.weight": torch.ones(1, 2)}
    write(tmp_path / "o.safetensors", Weights(order), order)
    back = read(tmp_path / "o.safetensors")
    assert list(back.state) == ["z.weight", "a.weight"] and back.ordered


@pytest.mark.parametrize("wrap,inside", [
    (lambda s: {"state_dict": s, "epoch": 3}, "state_dict"),
    (lambda s: {"epoch": 3, "model_state_dict": s, "optimizer_state_dict": {"state": {}, "param_groups": []}},
     "model_state_dict"),
    (lambda s: {"model": {"state_dict": s, "step": torch.tensor(5)}}, "model.state_dict"),
    (lambda s: {"generator": s, "loss": torch.tensor(0.5)}, "generator"),
    (lambda s: {"run": {"net": s}}, "run.net"),
])
def test_finds_the_weights_of_a_checkpoint(tmp_path, wrap, inside):
    w = read(saved(tmp_path, wrap(mlp().state_dict())))
    assert w.inside == inside and list(w.state) == list(mlp().state_dict()) and bool(w.skipped) == (inside != "run.net")


def test_checkpoint_with_an_optimizer(tmp_path):
    model = mlp()
    optimizer = torch.optim.Adam(model.parameters())
    model(torch.ones(1, 4)).sum().backward()
    optimizer.step()
    w = read(saved(tmp_path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": 1}))
    assert w.inside == "model" and set(w.skipped) == {"optimizer", "epoch"} and len(w.state) == 4


def test_prefers_the_best_known_key_and_says_the_others(tmp_path):
    w = read(saved(tmp_path, {"ema": mlp().state_dict(), "model": {"w": torch.ones(2)}}))
    assert w.inside == "model" and w.skipped["ema"] == OTHER_WEIGHTS


@pytest.mark.parametrize("suffix", [".pt", ".safetensors"])
def test_tied_weights_appear_once_and_are_written_tied(tmp_path, suffix):
    model = Tied()
    path = tmp_path / f"w{suffix}"
    if suffix == ".safetensors":
        save_model(model, str(path))
    else:
        torch.save(model.state_dict(), path)
    w = read(path)
    (first, others), = w.shared.items()
    assert {first, *others} == {"embed.weight", "head.weight"} and list(w.state) == [first]
    changed = {first: w.state[first] * 2}
    out = tmp_path / f"out{suffix}"
    write(out, w, changed)
    again = read(out)
    assert again.shared == w.shared and torch.equal(again.state[first], changed[first])
    every = load_file(out) if suffix == ".safetensors" else torch.load(out, weights_only=True)
    assert set(every) == {"embed.weight", "head.weight"} and torch.equal(every["head.weight"], changed[first])
    assert suffix != ".pt" or every["head.weight"].data_ptr() == every["embed.weight"].data_ptr()


def test_a_view_does_not_keep_its_big_storage(tmp_path):
    big = torch.arange(10000.0)
    w = read(saved(tmp_path, {"a": big[:6].view(2, 3), "b": big[:6].view(2, 3).t(), "c": big[6:12]}))
    assert list(w.state) == ["a", "b", "c"] and not w.shared
    for t in w.state.values():
        assert t.is_contiguous() and t.untyped_storage().nbytes() == 24
    assert torch.equal(w.state["b"], big[:6].view(2, 3).t())


def test_keeps_every_dtype_and_what_cannot_be_shown(tmp_path):
    state = {"half": torch.ones(2, 2).half(), "brain": torch.ones(2).bfloat16(), "double": torch.ones(2).double(),
             "int": torch.arange(3), "flag": torch.tensor([True]), "scalar": torch.tensor(2.0),
             "nan": torch.tensor([float("nan"), float("inf")]), "empty": torch.zeros(0, 3),
             "sparse": torch.eye(3).to_sparse(), "quantized": torch.quantize_per_tensor(torch.ones(2), 0.1, 0, torch.qint8),
             "complex": torch.ones(2, dtype=torch.complex64), "meta": torch.zeros(2, device="meta")}
    w = read(saved(tmp_path, {**state, "note": "hello"}))
    assert list(w.state) == ["half", "brain", "double", "int", "flag", "scalar", "nan"]
    assert all(w.state[k].dtype == state[k].dtype and w.state[k].shape == state[k].shape for k in w.state)
    assert w.buffers == {"int", "flag"}
    assert set(w.kept) == {"empty", "sparse", "quantized", "complex", "meta"} and set(w.skipped) == {*w.kept, "note"}
    write(tmp_path / "out.pt", w, w.state)
    assert list(torch.load(tmp_path / "out.pt", weights_only=True)) == list(state)
    with pytest.raises(Problem):
        write(tmp_path / "out.safetensors", w, w.state)
    assert sorted(x.name for x in tmp_path.iterdir()) == ["out.pt", "w.pt"]


def test_memories_are_buffers(tmp_path):
    w = read(saved(tmp_path, nn.BatchNorm1d(3).state_dict()))
    assert w.buffers == {"running_mean", "running_var", "num_batches_tracked"}


def test_an_empty_tensor_goes_back_to_safetensors(tmp_path):
    save_file({"a.weight": torch.ones(2, 2), "none": torch.zeros(0)}, tmp_path / "w.safetensors")
    w = read(tmp_path / "w.safetensors")
    write(tmp_path / "out.safetensors", w, w.state)
    assert set(load_file(tmp_path / "out.safetensors")) == {"a.weight", "none"}


@pytest.mark.parametrize("value", [mlp(), {"state_dict": mlp().state_dict(), "extra": Evil()}, {"w": Evil()}],
                         ids=["model", "with-object", "evil"])
def test_never_runs_the_code_of_a_file(tmp_path, value):
    fails(saved(tmp_path, value), "torch.save(model.state_dict(), \"weights.pt\")", "obrir-lo executaria codi")


def test_old_and_torchscript_formats(tmp_path):
    fails(saved(tmp_path, mlp().state_dict(), _use_new_zipfile_serialization=False), "before 1.6", "anterior")
    path = tmp_path / "ts.pt"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("ts/constants.pkl", b"x")
    fails(path, "TorchScript", "TorchScript")


@pytest.mark.parametrize("name,data,en,ca", [
    ("a.pt", b"", "empty", "buit"),
    ("a.safetensors", b"", "empty", "buit"),
    ("a.pt", b"hello, this is not a model", "damaged", "malmès"),
    ("a.pt", b"PK\x03\x04garbage", "damaged", "malmès"),
    ("a.safetensors", b"\xff" * 64, "damaged", "malmès"),
    # A header that claims far more data than there is.
    ("a.safetensors", (80).to_bytes(8, "little") + b'{"a":{"dtype":"F32","shape":[1000000,1000000],"data_offsets":[0,4000000000000]}}',
     "damaged", "malmès"),
    ("model.safetensors.index.json", b"{}", "several files", "diversos fitxers"),
    ("a.onnx", b"x", ".safetensors", "Només"),
])
def test_bad_files(tmp_path, name, data, en, ca):
    (tmp_path / name).write_bytes(data)
    fails(tmp_path / name, en, ca)


def test_a_cut_file_and_a_missing_one(tmp_path):
    path = saved(tmp_path, mlp().state_dict())
    path.write_bytes(path.read_bytes()[:-100])
    fails(path, "damaged")
    fails(tmp_path / "no.pt", "damaged")


@pytest.mark.parametrize("value,en", [
    ({"epoch": 3}, "no tensors"), ({}, "no tensors"), ([torch.ones(2)], "a list"), (torch.ones(2), "single value"),
    ({"weight_map": {"a": "1.pt"}}, "several files"), ({"a": torch.zeros(0)}, "can be shown"),
])
def test_files_without_weights(tmp_path, value, en):
    fails(saved(tmp_path, value), en)


def test_shapes_that_would_exhaust_memory_are_not_allocated(tmp_path):
    fails(saved(tmp_path, {"w": torch.zeros(1).expand(10**6, 10**6)}), "far larger", "molt més grans")


def test_a_zip_bomb(tmp_path):
    path = tmp_path / "bomb.pt"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("bomb/data.pkl", bytes(10**6))
    fails(path, "damaged")
