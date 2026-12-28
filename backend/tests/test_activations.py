import pytest
import torch

from weightspace.activations import canonical, resolve
from weightspace.store import Problem

X = torch.linspace(-3, 3, 13)


def test_names():
    assert canonical("LeakyReLU") == canonical("leaky_relu") == "leaky_relu"
    assert canonical(" Tanh ") == "tanh"
    assert torch.equal(resolve("GELU")(X), torch.nn.functional.gelu(X))
    assert torch.equal(resolve("identity")(X), X)


def test_formula():
    assert torch.allclose(resolve("x * sigmoid(1.5 * x)")(X), X * torch.sigmoid(1.5 * X))
    assert torch.allclose(resolve("max(x, -x**2)")(X), torch.maximum(X, -X**2))
    assert torch.allclose(resolve("min(x, 1) / 2")(X), X.clamp(max=1) / 2)
    assert canonical(" x  *  2 ") == "x * 2"


def test_a_formula_is_differentiable():
    x = X.clone().requires_grad_(True)
    resolve("sin(x) + x")(x).sum().backward()
    assert torch.allclose(x.grad, torch.cos(X) + 1)


@pytest.mark.parametrize("bad", [
    "", "3", "softmax", "prelu", "rrelu", "x.shape", "__import__('os')", "x if x else 1", "[x]", "sin(x, x)", "max(x)",
    "y + x", "x" + "+x" * 150, "(" * 190, "x +", "True * x", "sin(x=x)", "x // 2", "x % 2", "'a' * x", "1j * x", "x\0"])
def test_rejects(bad):
    with pytest.raises(Problem) as e:
        resolve(bad)
    assert e.value.status == 422 and e.value.message


def test_a_huge_power_does_not_hang():
    assert not torch.isfinite(resolve("x + 9**9**9")(X)).any()


def test_the_canonical_form_reads_back():
    long = "x" + "+x" * 99
    assert canonical(canonical(long)) == long and torch.allclose(resolve(canonical(long))(X), 100 * X)


@pytest.mark.parametrize("bad", ["x # hola", "(x # c\n + 1)", "x + \\\n 1"])
def test_formulas_with_comments(bad):
    with pytest.raises(Problem):
        canonical(bad)


def test_a_formula_on_two_lines_reads_the_same():
    s = canonical("(x\n + 1)")
    assert s == "(x + 1)" and torch.equal(resolve(s)(torch.ones(1)), torch.full((1,), 2.0))
