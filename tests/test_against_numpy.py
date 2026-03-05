"""Random shapes and values must give the same results as NumPy."""

import operator
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

import tensora as ts

Array = npt.NDArray[Any]

FLOATS = st.floats(-100, 100, width=32)
INTS = st.integers(-1000, 1000)
SHAPES = hnp.array_shapes(min_dims=0, max_dims=4, min_side=0, max_side=4)


def arrays(shape: Any = SHAPES) -> st.SearchStrategy[Array]:
    return st.one_of(
        hnp.arrays(np.float32, shape, elements=FLOATS),
        hnp.arrays(np.float64, shape, elements=FLOATS),
        hnp.arrays(np.int64, shape, elements=INTS),
    )


@st.composite
def pairs(draw: st.DrawFn) -> tuple[Array, Array]:
    """Two arrays of one dtype whose shapes broadcast together."""
    shapes = draw(hnp.mutually_broadcastable_shapes(num_shapes=2, max_dims=4, max_side=4))
    dtype, elements = draw(st.sampled_from([(np.float32, FLOATS), (np.int64, INTS)]))
    a, b = (draw(hnp.arrays(dtype, shape, elements=elements)) for shape in shapes.input_shapes)
    return a, b


def assert_same(actual: ts.Tensor, expected: Any, rtol: float = 0) -> None:
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype.name
    np.testing.assert_allclose(actual.numpy(), expected, rtol=rtol, atol=rtol)


@given(arrays())
def test_round_trip(a: Array) -> None:
    assert_same(ts.tensor(a), a)


@pytest.mark.parametrize(
    "op",
    [
        operator.add,
        operator.sub,
        operator.mul,
        operator.eq,
        operator.ne,
        operator.lt,
        operator.le,
        operator.gt,
        operator.ge,
    ],
)
@given(pair=pairs())
def test_elementwise(op: Callable[[Any, Any], Any], pair: tuple[Array, Array]) -> None:
    a, b = pair
    assert_same(op(ts.tensor(a), ts.tensor(b)), op(a, b))


@given(pairs())
def test_division_and_power(pair: tuple[Array, Array]) -> None:
    a, b = (np.abs(x).astype(np.float64) + 0.5 for x in pair)
    b = b % 5 + 0.5
    assert_same(ts.tensor(a) / ts.tensor(b), a / b)
    assert_same(ts.tensor(a) ** ts.tensor(b), a**b, rtol=1e-12)


@pytest.mark.parametrize("name", ["abs", "exp", "log", "sqrt", "sin", "cos", "tanh"])
@given(a=hnp.arrays(np.float64, SHAPES, elements=st.floats(-20, 20)))
def test_unary(name: str, a: Array) -> None:
    with np.errstate(all="ignore"):
        expected = getattr(np, name)(a)
    assert_same(getattr(ts.tensor(a), name)(), expected, rtol=1e-12)


@given(data=st.data(), a=arrays(), keepdim=st.booleans())
def test_reductions(data: st.DataObject, a: Any, keepdim: bool) -> None:
    subsets = st.lists(st.sampled_from(range(a.ndim)), unique=True) if a.ndim else st.just([])
    axis = data.draw(st.none() | subsets.map(tuple))
    reduced = range(a.ndim) if axis is None else axis
    t = ts.tensor(a)
    assert_same(t.sum(axis, keepdim), a.sum(axis, keepdims=keepdim, dtype=a.dtype), rtol=1e-4)
    if all(a.shape[i] for i in reduced):
        assert_same(t.min(axis, keepdim), a.min(axis, keepdims=keepdim))
        assert_same(t.max(axis, keepdim), a.max(axis, keepdims=keepdim))
        if a.dtype != np.int64:
            assert_same(t.mean(axis, keepdim), a.mean(axis, keepdims=keepdim), rtol=1e-4)


@given(data=st.data(), a=arrays())
def test_indexing(data: st.DataObject, a: Array) -> None:
    key = data.draw(hnp.basic_indices(a.shape, allow_newaxis=True))
    assert_same(ts.tensor(a)[key], a[key])


@given(data=st.data(), a=arrays())
def test_views_of_views(data: st.DataObject, a: Array) -> None:
    axes = data.draw(st.permutations(range(a.ndim)))
    turned, expected = ts.tensor(a).permute(axes), a.transpose(axes)
    assert_same(turned, expected)
    key = data.draw(hnp.basic_indices(expected.shape))
    assert_same(turned[key], expected[key])
    assert_same(turned[key].reshape(-1), expected[key].reshape(-1))
    assert_same(turned[key].sum(), expected[key].sum(dtype=a.dtype), rtol=1e-4)


@given(st.data())
def test_matmul(data: st.DataObject) -> None:
    batches = data.draw(hnp.mutually_broadcastable_shapes(num_shapes=2, max_dims=2, max_side=3))
    n, k, m = (data.draw(st.integers(0, 5)) for _ in range(3))
    left, right = batches.input_shapes
    a = data.draw(hnp.arrays(np.float64, (*left, n, k), elements=FLOATS))
    b = data.draw(hnp.arrays(np.float64, (*right, k, m), elements=FLOATS))
    assert_same(ts.tensor(a) @ ts.tensor(b), a @ b, rtol=1e-10)
    # The same product through transposed views.
    flipped = ts.tensor(b).transpose(-1, -2) @ ts.tensor(a).transpose(-1, -2)
    assert_same(flipped.transpose(-1, -2), a @ b, rtol=1e-10)


@given(pair=pairs())
def test_where(pair: tuple[Array, Array]) -> None:
    a, b = pair
    x, y = ts.tensor(a), ts.tensor(b)
    assert_same(ts.where(x > y, x, y), np.where(a > b, a, b))


@given(data=st.data(), a=arrays(hnp.array_shapes(max_dims=3, max_side=4)))
def test_index_select(data: st.DataObject, a: Array) -> None:
    axis = data.draw(st.integers(-a.ndim, a.ndim - 1))
    size = a.shape[axis]
    picks = data.draw(
        hnp.arrays(np.int64, st.integers(0, 5), elements=st.integers(-size, size - 1))
    )
    assert_same(ts.tensor(a).index_select(axis, ts.tensor(picks)), a.take(picks, axis))


@given(data=st.data(), a=arrays(hnp.array_shapes(max_dims=3, max_side=4)))
def test_concat_and_argmax(data: st.DataObject, a: Any) -> None:
    axis = data.draw(st.integers(-a.ndim, a.ndim - 1))
    cut = data.draw(st.integers(0, a.shape[axis]))
    parts = np.split(a, [cut], axis)
    assert_same(ts.concat([ts.tensor(part) for part in parts], axis), a)
    assert_same(ts.tensor(a).argmax(axis), a.argmax(axis))


@given(st.integers(0, 6), st.integers(0, 2**32 - 1))
def test_linear_algebra(n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    # A dominant diagonal keeps the system well conditioned.
    a = rng.normal(size=(n, n)) + 10 * np.eye(n)
    b, v = rng.normal(size=(n, 3)), rng.normal(size=n)
    assert_same(ts.tensor(a).solve(ts.tensor(b)), np.linalg.solve(a, b), rtol=1e-10)
    assert_same(ts.tensor(a).trace(), np.trace(a), rtol=1e-12)
    assert_same(ts.tensor(v).dot(ts.tensor(v)), v @ v, rtol=1e-12)
    assert_same(ts.tensor(v).norm(), np.linalg.norm(v), rtol=1e-12)
