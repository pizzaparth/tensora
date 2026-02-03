"""Behaviour of the Python API that NumPy does not define for us."""

import numpy as np
import pytest

import tensora as ts


def test_numbers_and_lists_get_default_dtypes() -> None:
    assert ts.tensor(1.5).dtype == "float32"
    assert ts.tensor([1, 2]).dtype == "int64"
    assert ts.tensor([True]).dtype == "bool"
    assert ts.tensor([]).dtype == "float32"
    assert ts.tensor(np.zeros(2)).dtype == "float64"
    assert ts.tensor([1, 2], dtype="float64").dtype == "float64"


def test_unsupported_input_is_an_error() -> None:
    with pytest.raises(TypeError, match="unsupported dtype 'int32'"):
        ts.tensor(np.zeros(2, dtype=np.int32))
    with pytest.raises(TypeError, match="unsupported dtype 'float16'"):
        ts.tensor([1.0], dtype="float16")  # type: ignore[arg-type]


def test_views_share_memory() -> None:
    a = ts.arange(12).reshape(3, 4)
    assert a.T.shares_storage(a)
    assert a[1:, ::-1].shares_storage(a)
    assert a[1:, ::-1].strides == (4, -1)
    assert not a.T.reshape(12).shares_storage(a)


def test_numpy_copies_do_not_write_back() -> None:
    a = ts.zeros((2,))
    a.numpy()[0] = 5
    assert a.tolist() == [0, 0]


def test_scalars_take_the_dtype_of_the_tensor() -> None:
    a = ts.tensor([1.0, 2.0])
    assert (2 * a + 1).tolist() == [3, 5]
    assert (1 - a).tolist() == [0, -1]
    assert (2 / a).tolist() == [2, 1]
    assert (2**a).tolist() == [2, 4]
    assert (a > 1).tolist() == [False, True]
    with pytest.raises(TypeError, match=r"cannot use float 0\.5 as int64"):
        ts.tensor([1]) * 0.5


def test_arrays_do_not_mix_with_tensors_by_accident() -> None:
    a, b = ts.ones((2,)), np.ones(2, dtype=np.float32)
    with pytest.raises(TypeError):
        a + b
    with pytest.raises(TypeError):
        b + a
    assert np.asarray(a).tolist() == [1, 1]


def test_error_types_and_messages() -> None:
    a = ts.zeros((2, 3))
    with pytest.raises(ValueError, match=r"add: cannot broadcast shapes \[2, 3\] and \[4\]"):
        a + ts.zeros((4,))
    with pytest.raises(ValueError, match=r"matmul: inner dimensions differ: \[2, 3\] x \[2, 3\]"):
        a @ a
    with pytest.raises(TypeError, match="add: dtypes differ: float32 and int64"):
        a + ts.arange(3)
    with pytest.raises(IndexError, match="index 2 is out of range for axis 0 of size 2"):
        a[2]
    with pytest.raises(IndexError, match="too many indices"):
        a[0, 0, 0]
    with pytest.raises(ValueError, match="negative size"):
        ts.zeros((-1,))
    with pytest.raises(ValueError, match="int64 overflow"):
        ts.tensor([2**62]) * 2


def test_truth_and_iteration() -> None:
    assert ts.tensor(1.0)
    assert not ts.tensor([0])
    with pytest.raises(ValueError, match="expected one element"):
        bool(ts.zeros((2,)))
    assert [row.tolist() for row in ts.arange(4).reshape(2, 2)] == [[0, 1], [2, 3]]
    assert len(ts.zeros((3, 1))) == 3
    with pytest.raises(TypeError, match="no length"):
        len(ts.tensor(1.0))
    with pytest.raises(TypeError, match="no length"):
        list(ts.tensor(1.0))


def test_tensors_are_hashed_by_identity() -> None:
    a, b = ts.zeros((1,)), ts.zeros((1,))
    assert len({a: 1, b: 2}) == 2


def test_creation() -> None:
    assert ts.arange(3).dtype == "int64"
    assert ts.arange(0, 1, 0.25).tolist() == [0, 0.25, 0.5, 0.75]
    assert ts.ones((2,), dtype="bool").tolist() == [True, True]
    assert ts.full((2,), 7).tolist() == [7, 7]
    assert ts.eye(2).tolist() == [[1, 0], [0, 1]]


def test_seeds_make_runs_repeatable() -> None:
    ts.manual_seed(3)
    first = ts.randn((4,)).tolist()
    ts.manual_seed(3)
    assert ts.randn((4,)).tolist() == first

    generator = ts.Generator(1)
    state = generator.get_state()
    first = ts.rand((4,), generator=generator).tolist()
    generator.set_state(state)
    assert ts.rand((4,), generator=generator).tolist() == first


def test_repr() -> None:
    assert repr(ts.tensor([[1, 2], [3, 4]])) == ("tensor([[1, 2],\n        [3, 4]], dtype=int64)")
