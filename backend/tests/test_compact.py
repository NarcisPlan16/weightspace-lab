import pytest
import torch

from weightspace.compact import compact, estimate_tokens


def read(text):
    head, *lines = text.split("\n")
    scale = float(head.split("scale ")[1].split(":")[0])
    return torch.tensor([[int(v) * scale for v in line.split()] for line in lines], dtype=torch.float64)


@pytest.mark.parametrize("top", [1e-6, 0.0037, 0.9995, 1.0, 9.995, 99.9999, 100.0])
def test_round_trip_within_half_a_percent_of_the_maximum(top):
    g = torch.Generator().manual_seed(1)
    t = (torch.rand(20, 30, generator=g) * 2 - 1) * top
    t[0, 0] = top
    assert (read(compact("capa1.weight", t)) - t.double()).abs().max() <= 0.005 * t.abs().max()


def test_headers_and_zero_matrix():
    w = compact("capa2.weight", torch.zeros(3, 2))
    assert w.split("\n") == ["capa2.weight (3 x 2), scale 1e0: one line per row (neuron)", "0 0", "0 0", "0 0"]
    b = compact("capa2.bias", torch.tensor([0.5, -0.25]))
    assert b.split("\n") == ["capa2.bias (2), scale 1e-3: all values in one line", "500 -250"]


def test_estimate_is_on_the_high_side():
    assert estimate_tokens("") == 0 and estimate_tokens("abcd") == 3
