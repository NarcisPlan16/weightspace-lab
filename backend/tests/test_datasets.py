import numpy as np
import pytest
import torch

from weightspace.datasets import Dataset, load
from weightspace.problem import Problem


def arrays(n=20, **more):
    return {"x": np.arange(n * 2, dtype=np.float64).reshape(n, 2), **more}


def said(f):
    with pytest.raises(Problem) as e:
        f()
    return e.value.en


def test_split_column_and_suffixes_give_the_same():
    split = np.array(["val"] * 14 + ["test"] * 6)
    y = np.arange(20) % 2
    a = Dataset(arrays(y=y, split=split, extra=np.arange(20), constant=np.array(3)))
    x = arrays()["x"]
    b = Dataset({"x_val": x[:14], "y_val": y[:14], "extra_val": np.arange(14), "x_test": x[14:], "y_test": y[14:], "extra_test": np.arange(14, 20)})
    for split in ("val", "test"):
        one, two = a.take(split), b.take(split)
        assert torch.equal(one.x, two.x) and torch.equal(one.y, two.y) and torch.equal(one["extra"], two["extra"])
        assert one.ids == two.ids == list(range(a.sizes[split]))
    assert a.sizes == {"val": 14, "test": 6} and a.halves and a.take("val").x.dtype == torch.float32
    assert "constant" not in a.take("val").extra and [n["level"] for n in a.notes] == ["info"]


def test_without_split_everything_is_validation_and_it_is_said():
    d = Dataset(arrays())
    assert d.sizes == {"val": 20, "test": 0} and not d.halves
    assert [n["level"] for n in d.notes] == ["warning", "info"] and "millora" in d.notes[0]["ca"]
    assert "no test data" in said(lambda: d.take("test"))


def test_halves_are_fixed_even_and_stratified():
    y = np.array([0] * 30 + [1] * 10 + [0, 1] * 5)
    d = Dataset(arrays(50, y=y, split=np.array(["val"] * 40 + ["test"] * 10)))
    a, b = d.take("val", "explore"), d.take("val", "confirm")
    assert sorted(a.ids + b.ids) == list(range(40)) and len(a.ids) == 20
    assert int(a.y.sum()) == int(b.y.sum()) == 5
    assert d.take("val", "explore").ids == a.ids


def test_no_group_in_both_halves():
    group = np.array(["a"] * 7 + ["b"] * 5 + ["c"] * 4 + ["d"] * 4 + ["t"] * 4)
    d = Dataset(arrays(24, group=group, split=np.array(["val"] * 20 + ["test"] * 4)))
    a, b = d.take("val", "explore"), d.take("val", "confirm")
    assert not set(a.group) & set(b.group) and {len(a.ids), len(b.ids)} <= {9, 11} and d.halves
    assert not Dataset(arrays(4, group=np.array([1, 1, 1, 2]), split=np.array(["val"] * 3 + ["test"]))).halves
    assert any("both" in n["en"] for n in Dataset(arrays(4, group=np.array([1, 2, 3, 1]), split=np.array(["val"] * 3 + ["test"]))).notes)


def test_a_validation_call_has_nothing_of_the_test():
    d = Dataset(arrays(10, y=np.arange(10), split=np.array(["val"] * 6 + ["test"] * 4), extra=np.arange(10)))
    for data in (d.take("val"), d.take("val", "explore"), d.one("val", 5)):
        for t in (data.x, data.y, data["extra"]):
            assert t.untyped_storage().nbytes() == t.numel() * t.element_size() and t.max() < 12
    d.take("val").x.zero_()
    assert d.take("val").x[1, 0] == 2
    assert d.one("test", 0).y.tolist() == [6]
    with pytest.raises(Problem):
        d.one("val", 6)
    with pytest.raises(ValueError):
        d.take("test", "explore")


@pytest.mark.parametrize("given, words", [
    ({"y": np.zeros(3)}, "no “x”"),
    ({"x": np.zeros((3, 2)), "y": np.zeros(2)}, "“y” has 2 rows"),
    ({"x": np.zeros((2, 2)), "split": np.array(["val", "train"])}, "“train” in row 1"),
    ({"x": np.array([[0.0], [np.nan]])}, "not finite in row 1"),
    ({"x_test": np.zeros((2, 2))}, "no validation"),
    ({"x_val": np.zeros((2, 2)), "x_test": np.zeros((2, 3))}, "shape"),
])
def test_wrong_arrays_are_explained(given, words):
    assert words in said(lambda: Dataset(given))


def test_csv(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text("﻿a,b,kind,split,group\n1,2,dog,val,p\n3,4.5,cat,val,q\n5,6,dog,test,r\n", encoding="utf-8")
    d = Dataset(load(path, ["kind"]))
    assert d.classes == ["cat", "dog"] and d.take("val").y.tolist() == [1, 0] and d.take("test").y.tolist() == [1]
    assert d.take("val").x.tolist() == [[1, 2], [3, 4.5]] and d.take("val").group == ["p", "q"]
    path.write_text("a,b\n1,2\n3,oops\n", encoding="utf-8")
    assert "row 3, column “b”" in said(lambda: load(path))
    path.write_text("a,y\n1,2\n3,oops\n", encoding="utf-8")
    assert "“oops” is not a number" in said(lambda: load(path, ["y"]))
    assert "Did you mean" in said(lambda: load(path, ["yy"]))


def test_npz_and_pt_and_no_pickle(tmp_path):
    np.savez(tmp_path / "d.npz", x=np.zeros((2, 2)), split=np.array(["val", "test"]))
    torch.save({"x": torch.zeros(2, 2, dtype=torch.bfloat16)}, tmp_path / "d.pt")
    assert Dataset(load(tmp_path / "d.npz")).sizes == {"val": 1, "test": 1}
    assert Dataset(load(tmp_path / "d.pt")).take("val").x.dtype == torch.float32
    np.savez(tmp_path / "o.npz", x=np.array([{}, {}], dtype=object))
    assert "not accepted" in said(lambda: load(tmp_path / "o.npz"))
    assert "not there" in said(lambda: load(tmp_path / "none.npz"))
